--
-- torch.optim.lr_scheduler
--
-- Schedulers mutate optimizer.lr.  Call scheduler:step() once per epoch,
-- after optimizer:step().
--
local Scheduler = {}
Scheduler.__index = Scheduler

local function copy_state_value(value)
  if type(value) == "table" then
    local copy = {}
    for key, item in pairs(value) do copy[key] = copy_state_value(item) end
    return copy
  end
  if require("torch").is_tensor(value) then
    return value:clone()
  end
  return value
end

local function groups(optimizer)
  return optimizer.param_groups or
    { { params = optimizer.params, lr = optimizer.lr } }
end

local function sync_root(optimizer)
  local first = groups(optimizer)[1]
  if first and first.lr ~= nil then optimizer.lr = first.lr end
end

local function multiply_lrs(optimizer, factor)
  for _, group in ipairs(groups(optimizer)) do
    group.lr = (group.lr or optimizer.lr) * factor
  end
  sync_root(optimizer)
end

local function class(name)
  local cls = {}
  cls.__index = cls
  cls.__name = name
  cls.__tostring = function(self)
    return self:format()
  end
  setmetatable(cls, {
    __index = Scheduler,
    __call = function(c, ...)
      return c.new(...)
    end,
  })
  return cls
end

function Scheduler.new(optimizer)
  if optimizer == nil or optimizer.lr == nil then
    error("a scheduler expects an optimizer with a learning rate", 3)
  end
  local base_lrs = {}
  for index, group in ipairs(groups(optimizer)) do
    base_lrs[index] = group.lr or optimizer.lr
  end
  local self = setmetatable({
    optimizer = optimizer,
    last_epoch = 0,
    base_lr = optimizer.lr,
    base_lrs = base_lrs,
  }, Scheduler)
  return self
end

function Scheduler:step()
  self.last_epoch = self.last_epoch + 1
  return self
end

function Scheduler:get_last_lr()
  return self.optimizer.lr
end

-- State dictionaries ---------------------------------------------------------
--
-- A scheduler's resume position is everything it stores except the optimizer
-- and function-valued options (LambdaLR/MultiplicativeLR closures): last_epoch,
-- the captured base rates and per-scheduler counters.  Tensors are cloned, so
-- the dict never aliases live state.  The class name is recorded so that a
-- dict is not silently loaded into a different scheduler type.

local function class_name(self)
  return getmetatable(self).__name or "Scheduler"
end

function Scheduler:state_dict()
  local dict = { name = class_name(self) }
  for key, value in pairs(self) do
    local kind = type(value)
    if key ~= "optimizer" and kind ~= "function" then
      dict[key] = copy_state_value(value)
    end
  end
  return dict
end

function Scheduler:load_state_dict(state_dict)
  local name = class_name(self)
  if type(state_dict) ~= "table" then
    error(name .. ":load_state_dict expects a state dictionary table", 2)
  end
  if state_dict.name ~= name then
    error(name .. ":load_state_dict: state dict is for scheduler '" ..
      tostring(state_dict.name) .. "', not '" .. name .. "'", 2)
  end
  local saved_groups = state_dict.param_groups
  local has_base_lrs = state_dict.base_lrs ~= nil
  for key, value in pairs(state_dict) do
    if key ~= "optimizer" and key ~= "name" then
      self[key] = copy_state_value(value)
    end
  end
  -- Restore the rates as saved.  The dict carries the optimizer groups when it
  -- was taken, and the rates each scheduler can redraw from its captured base
  -- rates otherwise (the optimizer was then restored from its own dict, whose
  -- rates the scheduler dict does not own).
  local restored = groups(self.optimizer)
  if type(saved_groups) == "table" then
    for index, saved in ipairs(saved_groups) do
      if type(saved) == "table" and restored[index] and
          type(saved.lr) == "number" then
        restored[index].lr = saved.lr
      end
    end
  elseif has_base_lrs and self.base_lrs then
    for index, group in ipairs(restored) do
      local base = self.base_lrs[index]
      if base ~= nil then
        if self.last_epoch == 0 then
          group.lr = base
        elseif self.T_max ~= nil then
          local epoch = math.min(self.last_epoch, self.T_max)
          group.lr = self.eta_min + (base - self.eta_min) *
            (1 + math.cos(math.pi * epoch / self.T_max)) / 2
        elseif self.T_i ~= nil then
          -- CosineAnnealingWarmRestarts stores its position in T_cur; a step
          -- after the load advances it and the next step() lands on the same
          -- point as the resumed run.
          local epoch = self.T_cur or 0
          group.lr = self.eta_min + (base - self.eta_min) *
            (1 + math.cos(math.pi * epoch / self.T_i)) / 2
        elseif self.cyclic_base_lr ~= nil then
          local period = (self.step_size_up or 1) +
            (self.step_size_down or 0)
          local position = (self.last_epoch - 1) % period
          local scale = position < (self.step_size_up or 1) and
            position / (self.step_size_up or 1) or
            1 - (position - (self.step_size_up or 1)) /
              (self.step_size_down or 1)
          group.lr = self.cyclic_base_lr + (self.max_lr -
            self.cyclic_base_lr) * scale
        end
      end
    end
  end
  sync_root(self.optimizer)
  return self
end

function Scheduler:format()
  local name = getmetatable(self).__name or "Scheduler"
  return string.format("%s(lr=%.6g, epoch=%d)",
    name, self.optimizer.lr, self.last_epoch)
end

-- StepLR ---------------------------------------------------------------------

local StepLR = class("StepLR")

function StepLR.new(optimizer, step_size, gamma)
  local self = setmetatable(Scheduler.new(optimizer), StepLR)
  self.step_size = step_size
  self.gamma = gamma or 0.1
  if type(step_size) ~= "number" or step_size < 1 then
    error("StepLR: step_size must be a positive integer", 3)
  end
  return self
end

function StepLR:step()
  Scheduler.step(self)
  if self.last_epoch % self.step_size == 0 then
    multiply_lrs(self.optimizer, self.gamma)
  end
  return self
end

-- MultiStepLR ----------------------------------------------------------------

local MultiStepLR = class("MultiStepLR")

function MultiStepLR.new(optimizer, milestones, gamma)
  local self = setmetatable(Scheduler.new(optimizer), MultiStepLR)
  self.milestones = milestones or {}
  self.gamma = gamma or 0.1
  return self
end

function MultiStepLR:step()
  Scheduler.step(self)
  for _, milestone in ipairs(self.milestones) do
    if self.last_epoch == milestone then
      multiply_lrs(self.optimizer, self.gamma)
      break
    end
  end
  return self
end

-- ExponentialLR --------------------------------------------------------------

local ExponentialLR = class("ExponentialLR")

function ExponentialLR.new(optimizer, gamma)
  local self = setmetatable(Scheduler.new(optimizer), ExponentialLR)
  self.gamma = gamma or 0.1
  return self
end

function ExponentialLR:step()
  Scheduler.step(self)
  multiply_lrs(self.optimizer, self.gamma)
  return self
end

-- CosineAnnealingLR ----------------------------------------------------------

local CosineAnnealingLR = class("CosineAnnealingLR")

function CosineAnnealingLR.new(optimizer, T_max, eta_min)
  local self = setmetatable(Scheduler.new(optimizer), CosineAnnealingLR)
  self.T_max = T_max
  self.eta_min = eta_min or 0
  if type(T_max) ~= "number" or T_max <= 0 then
    error("CosineAnnealingLR: T_max must be positive", 3)
  end
  return self
end

function CosineAnnealingLR:step()
  Scheduler.step(self)
  local epoch = math.min(self.last_epoch, self.T_max)
  for index, group in ipairs(groups(self.optimizer)) do
    local base = self.base_lrs[index] or self.base_lr
    group.lr = self.eta_min + (base - self.eta_min) *
      (1 + math.cos(math.pi * epoch / self.T_max)) / 2
  end
  sync_root(self.optimizer)
  return self
end

-- ReduceLROnPlateau ----------------------------------------------------------

local ReduceLROnPlateau = class("ReduceLROnPlateau")

function ReduceLROnPlateau.new(optimizer, options)
  options = options or {}
  local self = setmetatable(Scheduler.new(optimizer), ReduceLROnPlateau)
  self.mode = options.mode or "min"
  self.factor = options.factor or 0.1
  self.patience = options.patience or 10
  self.threshold = options.threshold or 1e-4
  self.threshold_mode = options.threshold_mode or "rel"
  self.cooldown = options.cooldown or 0
  self.min_lr = options.min_lr or 0
  self.eps = options.eps or 1e-8
  self.best = nil
  self.num_bad_epochs = 0
  self.cooldown_counter = 0
  if self.mode ~= "min" and self.mode ~= "max" then
    error("ReduceLROnPlateau: mode must be 'min' or 'max'", 3)
  end
  if type(self.factor) ~= "number" or self.factor <= 0 or self.factor >= 1 then
    error("ReduceLROnPlateau: factor must be in (0, 1)", 3)
  end
  if type(self.patience) ~= "number" or self.patience < 0 then
    error("ReduceLROnPlateau: patience must be non-negative", 3)
  end
  return self
end

function ReduceLROnPlateau:_is_better(value)
  if self.best == nil then return true end
  if self.threshold_mode == "abs" then
    if self.mode == "min" then
      return value < self.best - self.threshold
    end
    return value > self.best + self.threshold
  end
  if self.mode == "min" then
    return value < self.best * (1 - self.threshold)
  end
  return value > self.best * (1 + self.threshold)
end

function ReduceLROnPlateau:step(metric)
  if type(metric) ~= "number" or metric ~= metric then
    error("ReduceLROnPlateau:step expects a numeric metric", 3)
  end
  Scheduler.step(self)
  if self.cooldown_counter > 0 then
    self.cooldown_counter = self.cooldown_counter - 1
    self.num_bad_epochs = 0
    return self
  end
  if self:_is_better(metric) then
    self.best = metric
    self.num_bad_epochs = 0
  else
    self.num_bad_epochs = self.num_bad_epochs + 1
  end
  if self.num_bad_epochs > self.patience then
    for _, group in ipairs(groups(self.optimizer)) do
      group.lr = math.max(self.min_lr, (group.lr or self.optimizer.lr) *
        self.factor)
    end
    sync_root(self.optimizer)
    self.num_bad_epochs = 0
    self.cooldown_counter = self.cooldown
  end
  return self
end

-- LambdaLR -------------------------------------------------------------------

local LambdaLR = class("LambdaLR")

function LambdaLR.new(optimizer, lr_lambda)
  if type(lr_lambda) ~= "function" then
    error("LambdaLR: lr_lambda must be a function", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), LambdaLR)
  self.lr_lambda = lr_lambda
  return self
end

function LambdaLR:step()
  Scheduler.step(self)
  local factor = self.lr_lambda(self.last_epoch)
  for index, group in ipairs(groups(self.optimizer)) do
    group.lr = (self.base_lrs[index] or self.base_lr) * factor
  end
  sync_root(self.optimizer)
  return self
end

local function set_lrs(self, values)
  for index, group in ipairs(groups(self.optimizer)) do
    group.lr = values(index)
  end
  sync_root(self.optimizer)
  return self
end

-- ConstantLR ----------------------------------------------------------------

local ConstantLR = class("ConstantLR")

function ConstantLR.new(optimizer, factor, total_iters)
  factor = factor or 1 / 3
  total_iters = total_iters or 5
  if factor <= 0 then
    error("ConstantLR: factor must be positive", 3)
  end
  if total_iters < 0 or total_iters % 1 ~= 0 then
    error("ConstantLR: total_iters must be a non-negative integer", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), ConstantLR)
  self.factor = factor
  self.total_iters = total_iters
  return self
end

function ConstantLR:step()
  Scheduler.step(self)
  local factor = self.last_epoch <= self.total_iters and self.factor or 1
  return set_lrs(self, function(index)
    return (self.base_lrs[index] or self.base_lr) * factor
  end)
end

-- LinearLR ------------------------------------------------------------------

local LinearLR = class("LinearLR")

function LinearLR.new(optimizer, start_factor, end_factor, total_iters)
  start_factor = start_factor or 1 / 3
  end_factor = end_factor or 1
  total_iters = total_iters or 5
  if start_factor <= 0 or end_factor <= 0 then
    error("LinearLR: factors must be positive", 3)
  end
  if total_iters < 0 or total_iters % 1 ~= 0 then
    error("LinearLR: total_iters must be a non-negative integer", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), LinearLR)
  self.start_factor = start_factor
  self.end_factor = end_factor
  self.total_iters = total_iters
  return self
end

function LinearLR:step()
  Scheduler.step(self)
  local progress = self.total_iters == 0 and 1 or
    math.min(self.last_epoch / self.total_iters, 1)
  local factor = self.start_factor +
    (self.end_factor - self.start_factor) * progress
  return set_lrs(self, function(index)
    return (self.base_lrs[index] or self.base_lr) * factor
  end)
end

-- MultiplicativeLR ----------------------------------------------------------

local MultiplicativeLR = class("MultiplicativeLR")

function MultiplicativeLR.new(optimizer, lr_lambda)
  if type(lr_lambda) ~= "function" then
    error("MultiplicativeLR: lr_lambda must be a function", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), MultiplicativeLR)
  self.lr_lambda = lr_lambda
  return self
end

function MultiplicativeLR:step()
  Scheduler.step(self)
  local factor = self.lr_lambda(self.last_epoch)
  for _, group in ipairs(groups(self.optimizer)) do
    group.lr = group.lr * factor
  end
  sync_root(self.optimizer)
  return self
end

-- CosineAnnealingWarmRestarts -----------------------------------------------

local CosineAnnealingWarmRestarts = class("CosineAnnealingWarmRestarts")

function CosineAnnealingWarmRestarts.new(optimizer, T_0, T_mult, eta_min)
  T_0 = T_0 or 10
  T_mult = T_mult or 1
  eta_min = eta_min or 0
  if T_0 < 1 or T_0 % 1 ~= 0 then
    error("CosineAnnealingWarmRestarts: T_0 must be a positive integer", 3)
  end
  if T_mult < 1 or T_mult % 1 ~= 0 then
    error("CosineAnnealingWarmRestarts: T_mult must be a positive integer", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer),
    CosineAnnealingWarmRestarts)
  self.T_0 = T_0
  self.T_i = T_0
  self.T_cur = 0
  self.T_mult = T_mult
  self.eta_min = eta_min
  return self
end

function CosineAnnealingWarmRestarts:step()
  Scheduler.step(self)
  self.T_cur = self.T_cur + 1
  if self.T_cur >= self.T_i then
    self.T_cur = self.T_cur - self.T_i
    self.T_i = self.T_i * self.T_mult
  end
  local progress = self.T_cur / self.T_i
  return set_lrs(self, function(index)
    local base = self.base_lrs[index] or self.base_lr
    return self.eta_min + (base - self.eta_min) *
      (1 + math.cos(math.pi * progress)) / 2
  end)
end

-- CyclicLR ------------------------------------------------------------------

local CyclicLR = class("CyclicLR")

function CyclicLR.new(optimizer, base_lr, max_lr, step_size_up, step_size_down)
  base_lr = base_lr or optimizer.lr
  max_lr = max_lr or base_lr
  step_size_up = step_size_up or 2000
  step_size_down = step_size_down or step_size_up
  if base_lr <= 0 or max_lr < base_lr then
    error("CyclicLR: expected 0 < base_lr <= max_lr", 3)
  end
  if step_size_up < 1 or step_size_down < 1 then
    error("CyclicLR: step sizes must be positive", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), CyclicLR)
  self.cyclic_base_lr = base_lr
  self.max_lr = max_lr
  self.step_size_up = step_size_up
  self.step_size_down = step_size_down
  return self
end

function CyclicLR:step()
  Scheduler.step(self)
  local cycle = self.step_size_up + self.step_size_down
  local position = (self.last_epoch - 1) % cycle
  local scale
  if position < self.step_size_up then
    scale = position / self.step_size_up
  else
    scale = (cycle - position) / self.step_size_down
  end
  local lr = self.cyclic_base_lr + (self.max_lr - self.cyclic_base_lr) * scale
  return set_lrs(self, function() return lr end)
end

-- OneCycleLR ----------------------------------------------------------------

local OneCycleLR = class("OneCycleLR")

function OneCycleLR.new(optimizer, options)
  options = options or {}
  local max_lr = options.max_lr
  local total_steps = options.total_steps
  if type(max_lr) ~= "number" or max_lr <= 0 then
    error("OneCycleLR: max_lr must be positive", 3)
  end
  if type(total_steps) ~= "number" or total_steps < 1 or total_steps % 1 ~= 0 then
    error("OneCycleLR: total_steps must be a positive integer", 3)
  end
  local pct_start = options.pct_start or 0.3
  local div_factor = options.div_factor or 25
  local final_div = options.final_div_factor or 1e4
  local anneal = options.anneal_strategy or "cos"
  if pct_start <= 0 or pct_start >= 1 then
    error("OneCycleLR: pct_start must be in (0, 1)", 3)
  end
  if div_factor <= 0 or final_div <= 0 then
    error("OneCycleLR: div_factor/final_div_factor must be positive", 3)
  end
  if anneal ~= "cos" and anneal ~= "linear" then
    error("OneCycleLR: anneal_strategy must be cos or linear", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), OneCycleLR)
  self.max_lr = max_lr
  self.total_steps = total_steps
  self.initial_lr = max_lr / div_factor
  self.final_lr = self.initial_lr / final_div
  self.pct_start = pct_start
  self.anneal = anneal
  local up = math.floor(total_steps * pct_start)
  if up < 1 then up = 1 end
  if up > total_steps then up = total_steps end
  self.step_size_up = up
  self.step_size_down = total_steps - up
  self:_set(self.initial_lr)
  return self
end

function OneCycleLR:_phase(progress)
  if self.anneal == "linear" then return progress end
  return 0.5 * (1 - math.cos(math.pi * progress))
end

function OneCycleLR:_set(lr)
  return set_lrs(self, function() return lr end)
end

function OneCycleLR:step()
  Scheduler.step(self)
  local position = self.last_epoch
  local lr
  if position <= self.step_size_up then
    local progress = self.step_size_up == 0 and 1 or
      position / self.step_size_up
    lr = self.initial_lr +
      (self.max_lr - self.initial_lr) * self:_phase(progress)
  else
    local down_position = position - self.step_size_up
    local progress = self.step_size_down == 0 and 1 or
      down_position / self.step_size_down
    lr = self.final_lr +
      (self.max_lr - self.final_lr) * self:_phase(1 - progress)
  end
  return self:_set(lr)
end

-- PolynomialLR --------------------------------------------------------------

local PolynomialLR = class("PolynomialLR")

function PolynomialLR.new(optimizer, total_iters, power)
  total_iters = total_iters or 5
  power = power or 1
  if type(total_iters) ~= "number" or total_iters < 1 or total_iters % 1 ~= 0 then
    error("PolynomialLR: total_iters must be a positive integer", 3)
  end
  if type(power) ~= "number" or power <= 0 then
    error("PolynomialLR: power must be positive", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), PolynomialLR)
  self.total_iters = total_iters
  self.power = power
  return self
end

function PolynomialLR:step()
  Scheduler.step(self)
  local progress = math.min(self.last_epoch / self.total_iters, 1)
  local factor = (1 - progress) ^ self.power
  return set_lrs(self, function(index)
    return self.base_lrs[index] * factor
  end)
end

local SequentialLR = class("SequentialLR")

function SequentialLR.new(optimizer, schedulers, milestones)
  if type(schedulers) ~= "table" or #schedulers == 0 then
    error("SequentialLR: schedulers must be a non-empty table", 3)
  end
  if type(milestones) ~= "table" or #milestones ~= #schedulers - 1 then
    error("SequentialLR: milestones must have one fewer entry than schedulers",
      3)
  end
  for i = 2, #milestones do
    if milestones[i] <= milestones[i - 1] then
      error("SequentialLR: milestones must be strictly increasing", 3)
    end
  end
  local self = setmetatable(Scheduler.new(optimizer), SequentialLR)
  self.schedulers = schedulers
  self.milestones = milestones
  self.current = 1
  return self
end

function SequentialLR:step()
  Scheduler.step(self)
  while self.current < #self.schedulers and
      self.last_epoch >= self.milestones[self.current] do
    self.current = self.current + 1
  end
  return self.schedulers[self.current]:step()
end

function SequentialLR:get_last_lr()
  return self.schedulers[self.current]:get_last_lr()
end

local ChainedScheduler = class("ChainedScheduler")

function ChainedScheduler.new(optimizer, schedulers)
  if type(schedulers) ~= "table" or #schedulers == 0 then
    error("ChainedScheduler: schedulers must be a non-empty table", 3)
  end
  local self = setmetatable(Scheduler.new(optimizer), ChainedScheduler)
  self.schedulers = schedulers
  return self
end

function ChainedScheduler:step()
  Scheduler.step(self)
  local result
  for _, scheduler in ipairs(self.schedulers) do
    result = scheduler:step()
  end
  return result
end

function ChainedScheduler:get_last_lr()
  return self.schedulers[#self.schedulers]:get_last_lr()
end

return {
  Scheduler = Scheduler,
  StepLR = StepLR,
  MultiStepLR = MultiStepLR,
  ExponentialLR = ExponentialLR,
  CosineAnnealingLR = CosineAnnealingLR,
  ReduceLROnPlateau = ReduceLROnPlateau,
  LambdaLR = LambdaLR,
  ConstantLR = ConstantLR,
  LinearLR = LinearLR,
  MultiplicativeLR = MultiplicativeLR,
  CosineAnnealingWarmRestarts = CosineAnnealingWarmRestarts,
  CyclicLR = CyclicLR,
  OneCycleLR = OneCycleLR,
  PolynomialLR = PolynomialLR,
  SequentialLR = SequentialLR,
  ChainedScheduler = ChainedScheduler,
}
