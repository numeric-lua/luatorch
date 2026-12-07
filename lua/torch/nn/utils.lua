--
-- torch.nn.utils: weight normalisation.
--
-- This is the legacy PyTorch weight_norm contract: the original `weight`
-- parameter is replaced by a magnitude `weight_g` and a direction `weight_v`;
-- forward recomputes `weight = g * v / ||v||` (norm over every dimension except
-- `dim`).  The computed tensor is exposed as `module.weight` for the layer's
-- forward, so Linear/Conv keep using their normal fast paths.
--
local torch = require("torch")

local M = {}

local EPS = 1e-12

local function norm_except_dim(value, dim)
  local norm = value:pow(2)
  for axis = value:dim(), 1, -1 do
    if axis ~= dim + 1 then
      norm = norm:sum(axis, true)
    end
  end
  return norm:sqrt()
end

local function remove_parameter(module, name)
  local parameter = module._parameters[name]
  if parameter == nil then return nil end
  module._parameters[name] = nil
  for index = 1, #module._parameter_order do
    if module._parameter_order[index] == name then
      table.remove(module._parameter_order, index)
      break
    end
  end
  return parameter
end

local function compute_weight(module, state)
  local g = module._parameters[state.g_name]
  local v = module._parameters[state.v_name]
  local norm = norm_except_dim(v, state.dim):clamp(EPS, math.huge)
  return v:mul(g):div(norm)
end

function M.weight_norm(module, name, dim)
  name = name or "weight"
  dim = dim or 0
  if type(module) ~= "table" or type(module._parameters) ~= "table" then
    error("weight_norm expects an nn.Module", 3)
  end
  if dim ~= 0 then
    error("weight_norm currently supports dim=0 only", 3)
  end
  if module._weight_norm ~= nil then
    error("weight_norm is already applied to this module", 3)
  end
  local weight = module._parameters[name]
  if weight == nil then
    error("weight_norm: module has no parameter '" .. tostring(name) .. "'", 3)
  end

  local g = norm_except_dim(weight, dim):clamp(EPS, math.huge)
  local v = weight:div(g)
  g = g:clone():detach():requires_grad_(true)
  v = v:clone():detach():requires_grad_(true)

  remove_parameter(module, name)
  module[name] = nil
  module:register_parameter(name .. "_g", g)
  module:register_parameter(name .. "_v", v)

  local state = {
    name = name,
    dim = dim,
    g_name = name .. "_g",
    v_name = name .. "_v",
  }
  state.handle = module:register_forward_pre_hook(function(self)
    local computed = compute_weight(self, state)
    self[name] = computed
  end)
  module._weight_norm = state
  module[name] = compute_weight(module, state)
  return module
end

function M.remove_weight_norm(module, name)
  name = name or "weight"
  if type(module) ~= "table" or module._weight_norm == nil then
    error("remove_weight_norm: module has no weight_norm", 3)
  end
  local state = module._weight_norm
  if state.name ~= name then
    error("remove_weight_norm: weight_norm is on '" .. state.name .. "'", 3)
  end
  local weight = module[name]
  if weight == nil then weight = compute_weight(module, state) end
  state.handle:remove()
  remove_parameter(module, state.g_name)
  remove_parameter(module, state.v_name)
  module:register_parameter(name, weight:clone():detach():requires_grad_(true))
  module[name] = module._parameters[name]
  module._weight_norm = nil
  return module
end

function M.is_weight_norm(module)
  return type(module) == "table" and module._weight_norm ~= nil
end

return M
