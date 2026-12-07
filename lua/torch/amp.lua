--
-- torch.amp: gradient scaling for low-precision training.
--
-- CPU autocast is not implemented yet; GradScaler is useful with float16
-- parameters and also keeps the standard PyTorch growth/backoff contract.
--
local GradScaler = {}
GradScaler.__index = GradScaler

local function finite_grad(parameter)
  if not parameter:has_grad() then return true end
  local grad = parameter:grad()
  if grad == nil then return true end
  return grad:isfinite():all():item()
end

function GradScaler.new(opts)
  opts = opts or {}
  if type(opts) ~= "table" then
    error("GradScaler options must be a table", 2)
  end
  local scale = opts.init_scale or 65536
  if type(scale) ~= "number" or scale <= 0 then
    error("GradScaler init_scale must be positive", 2)
  end
  return setmetatable({
    enabled = opts.enabled ~= false,
    scale_value = scale,
    growth_factor = opts.growth_factor or 2,
    backoff_factor = opts.backoff_factor or 0.5,
    growth_interval = opts.growth_interval or 2000,
    growth_tracker = 0,
    found_inf = false,
    unscaled = false,
  }, GradScaler)
end

function GradScaler:is_enabled()
  return self.enabled
end

function GradScaler:get_scale()
  return self.scale_value
end

function GradScaler:set_scale(value)
  if type(value) ~= "number" or value <= 0 then
    error("GradScaler set_scale expects a positive number", 2)
  end
  self.scale_value = value
  return self
end

function GradScaler:scale(loss)
  local torch = require("torch")
  if not torch.is_tensor(loss) then
    error("GradScaler:scale expects a Tensor loss", 2)
  end
  if not self.enabled then return loss end
  return loss:mul(self.scale_value)
end

function GradScaler:unscale_(optimizer)
  if not self.enabled then return self end
  if type(optimizer) ~= "table" or type(optimizer.params) ~= "table" then
    error("GradScaler:unscale_ expects an optimizer", 2)
  end
  if self.unscaled then return self end
  self.found_inf = false
  for index = 1, #optimizer.params do
    local parameter = optimizer.params[index]
    if not finite_grad(parameter) then self.found_inf = true end
    if parameter:has_grad() and parameter:grad() ~= nil then
      parameter:grad():div_(self.scale_value)
    end
  end
  self.unscaled = true
  return self
end

function GradScaler:step(optimizer)
  if not self.enabled then
    optimizer:step()
    return true
  end
  if not self.unscaled then self:unscale_(optimizer) end
  if self.found_inf then return false end
  optimizer:step()
  return true
end

function GradScaler:update()
  if not self.enabled then return self end
  if self.found_inf then
    self.scale_value = self.scale_value * self.backoff_factor
    self.growth_tracker = 0
  else
    self.growth_tracker = self.growth_tracker + 1
    if self.growth_tracker >= self.growth_interval then
      self.scale_value = self.scale_value * self.growth_factor
      self.growth_tracker = 0
    end
  end
  self.found_inf = false
  self.unscaled = false
  return self
end

function GradScaler:format()
  return string.format("GradScaler(scale=%g, growth=%g, backoff=%g, interval=%d)",
    self.scale_value, self.growth_factor, self.backoff_factor,
    self.growth_interval)
end

local M = {
  GradScaler = function(opts) return GradScaler.new(opts) end,
}
M.__index = M
setmetatable(M, { __call = function(_, opts) return GradScaler.new(opts) end })

return M
