--
-- torch.optim.optimizer
--
local torch = require("torch")
local ffi = require("ffi")
local lib = require("torch.lib").lib

local Optimizer = {}
Optimizer.__index = Optimizer

local function register_step_hook(self, list, fn, name, prepend)
  if type(fn) ~= "function" then
    error(name .. " expects a function", 3)
  end
  if prepend ~= nil and type(prepend) ~= "boolean" then
    error(name .. " prepend must be a boolean", 3)
  end
  local handle = { removed = false }
  local entry = { fn = fn, handle = handle }
  if prepend then
    table.insert(list, 1, entry)
  else
    list[#list + 1] = entry
  end
  handle.remove = function(h)
    if h.removed then return h end
    h.removed = true
    for index = #list, 1, -1 do
      if list[index].handle == h then table.remove(list, index) end
    end
    return h
  end
  return handle
end

local function install_step_hooks(self)
  self._step_pre_hooks = {}
  self._step_post_hooks = {}
  local function hooked_step(_, ...)
    local args = { ... }
    local kwargs = {}
    local pre_snapshot = {}
    for index = 1, #self._step_pre_hooks do
      pre_snapshot[index] = self._step_pre_hooks[index]
    end
    for _, entry in ipairs(pre_snapshot) do
      local new_args, new_kwargs = entry.fn(self, args, kwargs)
      if type(new_args) == "table" then args = new_args end
      if type(new_kwargs) == "table" then kwargs = new_kwargs end
    end
    local metatable = getmetatable(self)
    local step_fn = metatable and metatable.step or Optimizer.step
    local function pack_values(...)
      return { n = select("#", ...), ... }
    end
    local results = pack_values(step_fn(self, unpack(args, 1, #args)))
    local post_snapshot = {}
    for index = 1, #self._step_post_hooks do
      post_snapshot[index] = self._step_post_hooks[index]
    end
    for _, entry in ipairs(post_snapshot) do
      entry.fn(self, args, kwargs)
    end
    return unpack(results, 1, results.n)
  end
  self.step = hooked_step
end

function Optimizer.new(params, defaults)
  if type(params) ~= "table" then
    error("Optimizer expects a table of parameters or parameter groups", 3)
  end
  defaults = defaults or {}
  local groups = {}
  local list = {}
  local grouped = false
  for index = 1, #params do
    local entry = params[index]
    if not torch.is_tensor(entry) and type(entry) == "table" and
        entry.params ~= nil then
      grouped = true
      break
    end
  end
  if grouped then
    for group_index = 1, #params do
      local source = params[group_index]
      if type(source) ~= "table" or type(source.params) ~= "table" then
        error("optimizer group " .. group_index ..
          " must be a table with a params list", 3)
      end
      local group = {}
      for key, value in pairs(defaults) do group[key] = value end
      for key, value in pairs(source) do
        if key ~= "params" then group[key] = value end
      end
      group.params = {}
      for parameter_index = 1, #source.params do
        local parameter = source.params[parameter_index]
        if not torch.is_tensor(parameter) then
          error("optimizer group " .. group_index .. " parameter " ..
            parameter_index .. " is not a Tensor", 3)
        end
        group.params[#group.params + 1] = parameter
        list[#list + 1] = parameter
      end
      if #group.params == 0 then
        error("optimizer group " .. group_index .. " has no parameters", 3)
      end
      groups[#groups + 1] = group
    end
  else
    local group = { params = {} }
    for key, value in pairs(defaults) do group[key] = value end
    for parameter_index = 1, #params do
      local parameter = params[parameter_index]
      if not torch.is_tensor(parameter) then
        error("optimizer parameter " .. parameter_index .. " is not a Tensor", 3)
      end
      group.params[#group.params + 1] = parameter
      list[#list + 1] = parameter
    end
    groups[1] = group
  end
  if #list == 0 then
    error("Optimizer expects at least one parameter", 3)
  end
  local self = setmetatable({
    params = list,
    param_groups = groups,
    defaults = defaults,
    -- Weak keys: the identity-keyed state of the current parameters must not
    -- keep older parameter objects alive, so a dropped parameter's address can
    -- be reused and the state entry identified again by the stored handle.
    state = setmetatable({}, { __mode = "k" }),
  }, Optimizer)
  install_step_hooks(self)
  self._optimizer_state_dict_pre_hooks = {}
  self._optimizer_state_dict_post_hooks = {}
  self._optimizer_load_state_dict_pre_hooks = {}
  self._optimizer_load_state_dict_post_hooks = {}
  return self
end

function Optimizer:register_state_dict_pre_hook(fn, prepend)
  return register_step_hook(self, self._optimizer_state_dict_pre_hooks, fn,
    "register_state_dict_pre_hook", prepend)
end

function Optimizer:register_state_dict_post_hook(fn, prepend)
  return register_step_hook(self, self._optimizer_state_dict_post_hooks, fn,
    "register_state_dict_post_hook", prepend)
end

function Optimizer:register_load_state_dict_pre_hook(fn, prepend)
  return register_step_hook(self,
    self._optimizer_load_state_dict_pre_hooks, fn,
    "register_load_state_dict_pre_hook", prepend)
end

function Optimizer:register_load_state_dict_post_hook(fn, prepend)
  return register_step_hook(self,
    self._optimizer_load_state_dict_post_hooks, fn,
    "register_load_state_dict_post_hook", prepend)
end

function Optimizer:register_step_pre_hook(fn)
  return register_step_hook(self, self._step_pre_hooks, fn,
    "register_step_pre_hook")
end

function Optimizer:register_step_post_hook(fn)
  return register_step_hook(self, self._step_post_hooks, fn,
    "register_step_post_hook")
end

function Optimizer:add_param_group(source)
  if type(source) ~= "table" or type(source.params) ~= "table" then
    error("add_param_group expects a table with a params list", 2)
  end
  local group = {}
  for key, value in pairs(self.defaults) do group[key] = value end
  for key, value in pairs(source) do
    if key ~= "params" then group[key] = value end
  end
  group.params = {}
  for index = 1, #source.params do
    local parameter = source.params[index]
    if not torch.is_tensor(parameter) then
      error("add_param_group parameter " .. index .. " is not a Tensor", 2)
    end
    group.params[#group.params + 1] = parameter
    self.params[#self.params + 1] = parameter
  end
  if #group.params == 0 then error("add_param_group has no parameters", 2) end
  self.param_groups[#self.param_groups + 1] = group
  return self
end

function Optimizer:group_lr(group)
  return group.lr or self.lr
end

function Optimizer:sync_lr()
  local group = self.param_groups[1]
  if group and group.lr ~= nil then self.lr = group.lr end
  return self
end

function Optimizer:zero_grad()
  local parameters = self.params
  local count = #parameters
  if count == 0 then return self end
  local handles = self._zero_grad_handles
  if handles == nil or self._zero_grad_capacity < count then
    local capacity = 1
    while capacity < count do capacity = capacity * 2 end
    handles = ffi.new("lt_tensor*[?]", capacity)
    self._zero_grad_handles = handles
    self._zero_grad_capacity = capacity
  end
  for index = 1, count do
    handles[index - 1] = parameters[index].h
  end
  if lib.lt_zero_grads(handles, count) ~= 0 then
    error(ffi.string(lib.lt_last_error()), 3)
  end
  return self
end

function Optimizer:state_for(parameter)
  local state = self.state[parameter]
  if state == nil then
    state = { parameter = parameter }
    self.state[parameter] = state
  end
  return state
end

function Optimizer:step()
  error("step() is not implemented for this optimizer", 2)
end

-- State dictionaries ---------------------------------------------------------
--
--   state[i]        per-parameter state of the i-th parameter, in the order
--                   the parameters were added across param_groups (1-based);
--                   tensors are clones and scalars (step counters, flags) are
--                   copied, so later optimizer steps do not touch the dict.
--                   The optimizer's own `state` table stays keyed by tensor
--                   identity; the dict is detached from it.
--   param_groups[i] the group's options (including `lr`) plus `params`, a
--                   1-based list of global parameter indices

local function copy_state_value(value)
  if torch.is_tensor(value) then
    return value:clone()
  end
  if type(value) == "table" then
    local copy = {}
    for key, item in pairs(value) do copy[key] = copy_state_value(item) end
    return copy
  end
  return value
end

local function index_groups(self)
  local positions = {}
  local offset = 0
  for group_index, group in ipairs(self.param_groups) do
    for parameter_index = 1, #group.params do
      positions[group.params[parameter_index]] = offset + parameter_index
    end
    offset = offset + #group.params
  end
  return positions, offset
end

function Optimizer:state_dict()
  for index = 1, #self._optimizer_state_dict_pre_hooks do
    self._optimizer_state_dict_pre_hooks[index].fn(self)
  end
  local positions = index_groups(self)
  local state = {}
  for _, entry in pairs(self.state) do
    local position = entry.parameter and positions[entry.parameter]
    if position ~= nil then
      local copy = copy_state_value(entry)
      copy.parameter = nil
      state[position] = copy
    end
  end
  local param_groups = {}
  for group_index, group in ipairs(self.param_groups) do
    local options = {}
    for key, value in pairs(group) do
      if key ~= "params" then options[key] = copy_state_value(value) end
    end
    options.params = {}
    for parameter_index = 1, #group.params do
      options.params[parameter_index] = positions[group.params[parameter_index]]
    end
    param_groups[group_index] = options
  end
  local result = {
    state = state,
    param_groups = param_groups,
  }
  for index = 1, #self._optimizer_state_dict_post_hooks do
    local replacement = self._optimizer_state_dict_post_hooks[index].fn(
      self, result)
    if type(replacement) == "table" then result = replacement end
  end
  return result
end

function Optimizer:load_state_dict(state_dict)
  local name = getmetatable(self).__name or "Optimizer"
  if type(state_dict) ~= "table" then
    error(name .. ":load_state_dict expects a state dictionary table", 2)
  end
  local shallow = {}
  for key, value in pairs(state_dict) do shallow[key] = value end
  state_dict = shallow
  for index = 1, #self._optimizer_load_state_dict_pre_hooks do
    local replacement =
      self._optimizer_load_state_dict_pre_hooks[index].fn(self, state_dict)
    if type(replacement) == "table" then state_dict = replacement end
  end
  local saved_groups = state_dict.param_groups
  local saved_state = state_dict.state
  if type(saved_groups) ~= "table" then
    error(name .. ":load_state_dict: state dictionary has no " ..
      "param_groups table", 2)
  end
  if saved_state ~= nil and type(saved_state) ~= "table" then
    error(name .. ":load_state_dict: state dictionary `state` must be a " ..
      "table", 2)
  end
  if #saved_groups ~= #self.param_groups then
    error(name .. ":load_state_dict: parameter group count mismatch " ..
      "(optimizer has " .. #self.param_groups .. ", state dict has " ..
      #saved_groups .. ")", 2)
  end

  local positions, total = index_groups(self)
  local parameters = {}
  for group_index, group in ipairs(self.param_groups) do
    for parameter_index = 1, #group.params do
      parameters[positions[group.params[parameter_index]]] = group.params[
        parameter_index]
    end
  end

  local target = {}
  for group_index, saved in ipairs(saved_groups) do
    if type(saved) ~= "table" or type(saved.params) ~= "table" then
      error(name .. ":load_state_dict: group " .. group_index ..
        " in the state dict must be a table with a params list", 2)
    end
    local group = self.param_groups[group_index]
    if #saved.params ~= #group.params then
      error(name .. ":load_state_dict: parameter count mismatch in group " ..
        group_index .. " (optimizer has " .. #group.params ..
        ", state dict has " .. #saved.params .. ")", 2)
    end
    for parameter_index, index in ipairs(saved.params) do
      if type(index) ~= "number" or index % 1 ~= 0 or
          index < 1 or index > total then
        error(name .. ":load_state_dict: group " .. group_index ..
          " parameter " .. parameter_index .. " has invalid index '" ..
          tostring(index) .. "' (expected 1.." .. total .. ")", 2)
      end
      if parameters[index] == nil then
        error(name .. ":load_state_dict: parameter index " .. index ..
          " appears more than once in the state dict", 2)
      end
      target[index] = parameters[index]
      parameters[index] = nil
    end
  end
  for index = 1, total do
    if parameters[index] ~= nil then
      error(name .. ":load_state_dict: parameter index " .. index ..
        " is missing from the state dict", 2)
    end
  end

  local restored = {}
  if saved_state ~= nil then
    for index, entry in pairs(saved_state) do
      if type(index) ~= "number" or target[index] == nil then
        local shown = type(index) == "number" and ("parameter " .. index) or
          type(index)
        error(name .. ":load_state_dict: state key " .. shown ..
          " does not match any parameter (keys must be 1-based parameter " ..
          "indices)", 2)
      end
      if type(entry) ~= "table" then
        error(name .. ":load_state_dict: state for parameter " .. index ..
          " must be a table", 2)
      end
      restored[target[index]] = copy_state_value(entry)
    end
  end

  for group_index, saved in ipairs(saved_groups) do
    local group = self.param_groups[group_index]
    for key, value in pairs(saved) do
      if key ~= "params" then group[key] = copy_state_value(value) end
    end
  end
  -- Schedulers write group learning rates; keep the optimizer-level copy equal
  -- to the restored first group so a restored run uses the same rate.
  if type(self.lr) == "number" then self.lr = self.param_groups[1].lr end
  self.state = restored
  self:sync_lr()
  for index = 1, #self._optimizer_load_state_dict_post_hooks do
    self._optimizer_load_state_dict_post_hooks[index].fn(self)
  end
  return self
end

function Optimizer:format()
  local name = getmetatable(self).__name or "Optimizer"
  return name .. "(" .. #self.params .. " parameters)"
end

Optimizer.__tostring = Optimizer.format

return Optimizer
