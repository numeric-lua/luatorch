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



-- ---------------------------------------------------------------------------
-- Spectral normalisation
-- ---------------------------------------------------------------------------

local function spectral_buffer_sizes(weight)
  local sizes = weight:sizes()
  local u, v = {}, {}
  for index = 1, #sizes do
    u[index] = index == 1 and sizes[index] or 1
    v[index] = index == 1 and 1 or sizes[index]
  end
  return u, v
end

local function spectral_sigma(module, state)
  local orig = module._parameters[state.orig_name]
  local out = orig:size(1)
  local rest = math.floor(orig:numel() / out)
  local matrix = orig:reshape(out, rest)
  local u = module._buffers[state.u_name]:reshape(out, 1)
  local v = module._buffers[state.v_name]:reshape(1, rest)
  local sigma = 1
  torch.no_grad(function()
    for _ = 1, state.iterations do
      v = matrix:t():mm(u)
      v = v / v:norm():clamp(state.eps, math.huge)
      u = matrix:mm(v)
      u = u / u:norm():clamp(state.eps, math.huge)
    end
    module._buffers[state.u_name] = u:reshape(module._buffers[state.u_name]:sizes())
    module._buffers[state.v_name] = v:reshape(module._buffers[state.v_name]:sizes())
    sigma = u:t():mm(matrix):mm(v):item()
  end)
  return math.max(sigma, state.eps)
end

function M.spectral_norm(module, name, dim, n_power_iterations, eps)
  name = name or "weight"
  dim = dim or 0
  n_power_iterations = n_power_iterations or 1
  eps = eps or 1e-12
  if type(module) ~= "table" or type(module._parameters) ~= "table" then
    error("spectral_norm expects an nn.Module", 3)
  end
  if dim ~= 0 then error("spectral_norm currently supports dim=0 only", 3) end
  if type(n_power_iterations) ~= "number" or n_power_iterations < 1 or
      n_power_iterations % 1 ~= 0 then
    error("spectral_norm n_power_iterations must be a positive integer", 3)
  end
  if module._spectral_norm ~= nil then
    error("spectral_norm is already applied to this module", 3)
  end
  local weight = module._parameters[name]
  if weight == nil then
    error("spectral_norm: module has no parameter '" .. tostring(name) .. "'", 3)
  end
  local u_sizes, v_sizes = spectral_buffer_sizes(weight)
  local u = torch.rand(unpack(u_sizes)):to(weight:dtype())
  local v = torch.rand(unpack(v_sizes)):to(weight:dtype())
  remove_parameter(module, name)
  module[name] = nil
  module:register_parameter(name .. "_orig", weight:clone():detach())
  module:register_buffer(name .. "_u", u)
  module:register_buffer(name .. "_v", v)
  local state = {
    name = name,
    orig_name = name .. "_orig",
    u_name = name .. "_u",
    v_name = name .. "_v",
    iterations = n_power_iterations,
    eps = eps,
  }
  state.handle = module:register_forward_pre_hook(function(self)
    local sigma = spectral_sigma(self, state)
    self[name] = self._parameters[state.orig_name] / sigma
  end)
  module._spectral_norm = state
  module[name] = module._parameters[state.orig_name] / spectral_sigma(module, state)
  return module
end

function M.remove_spectral_norm(module, name)
  name = name or "weight"
  if type(module) ~= "table" or module._spectral_norm == nil then
    error("remove_spectral_norm: module has no spectral_norm", 3)
  end
  local state = module._spectral_norm
  if state.name ~= name then
    error("remove_spectral_norm: spectral_norm is on '" .. state.name .. "'", 3)
  end
  local weight = module[name]
  if weight == nil then
    weight = module._parameters[state.orig_name] /
      spectral_sigma(module, state)
  end
  state.handle:remove()
  remove_parameter(module, state.orig_name)
  module._buffers[state.u_name] = nil
  module._buffers[state.v_name] = nil
  module:register_parameter(name, weight:clone():detach():requires_grad_(true))
  module[name] = module._parameters[name]
  module._spectral_norm = nil
  return module
end

function M.is_spectral_norm(module)
  return type(module) == "table" and module._spectral_norm ~= nil
end

-- Flatten a parameter list into one contiguous vector.  The result is a
-- detached snapshot; use vector_to_parameters to write values back.
function M.parameters_to_vector(parameters)
  if type(parameters) ~= "table" then
    error("parameters_to_vector expects a list of tensors", 3)
  end
  local pieces = {}
  for index = 1, #parameters do
    local parameter = parameters[index]
    if not torch.is_tensor(parameter) then
      error("parameters_to_vector entry " .. index .. " is not a Tensor", 3)
    end
    pieces[#pieces + 1] = parameter:reshape(parameter:numel())
  end
  if #pieces == 0 then return torch.zeros(0) end
  local vector
  torch.no_grad(function() vector = torch.cat(pieces) end)
  return vector
end

-- Copy a flat vector back into the given parameters, preserving tensor
-- identity and dtype.  The total number of elements must match exactly.
function M.vector_to_parameters(vector, parameters)
  if not torch.is_tensor(vector) or vector:dim() ~= 1 then
    error("vector_to_parameters expects a 1-D Tensor", 3)
  end
  if type(parameters) ~= "table" then
    error("vector_to_parameters expects a list of tensors", 3)
  end
  local total = 0
  for index = 1, #parameters do
    local parameter = parameters[index]
    if not torch.is_tensor(parameter) then
      error("vector_to_parameters entry " .. index .. " is not a Tensor", 3)
    end
    total = total + parameter:numel()
  end
  if total ~= vector:numel() then
    error(string.format(
      "vector_to_parameters size mismatch: vector has %d, parameters have %d",
      vector:numel(), total), 3)
  end
  torch.no_grad(function()
    local offset = 0
    for index = 1, #parameters do
      local parameter = parameters[index]
      local count = parameter:numel()
      if count > 0 then
        local piece = vector:narrow(1, offset + 1, count)
          :reshape(parameter:sizes())
        parameter:copy_(piece)
      end
      offset = offset + count
    end
  end)
  return parameters
end

local function collect_grads(parameters, name)
  if type(parameters) ~= "table" then
    error(name .. " expects a list of tensors", 3)
  end
  local grads = {}
  for index = 1, #parameters do
    local parameter = parameters[index]
    if not torch.is_tensor(parameter) then
      error(name .. " entry " .. index .. " is not a Tensor", 3)
    end
    local grad = parameter:grad()
    if grad ~= nil then grads[#grads + 1] = grad end
  end
  return grads
end

local stateless = {}

local function split_path(path)
  local parts = {}
  for part in path:gmatch("[^.]+") do parts[#parts + 1] = part end
  return parts
end

function stateless.functional_call(module, parameters, buffers, ...)
  if module == nil or type(module) ~= "table" then
    error("functional_call expects a module", 3)
  end
  parameters = parameters or {}
  buffers = buffers or {}
  local saved = {}
  local function install(store, values)
    for name, value in pairs(values) do
      local parts = split_path(name)
      local field = table.remove(parts)
      local owner = #parts > 0 and module:get_submodule(table.concat(parts, "."))
        or module
      saved[#saved + 1] = { owner = owner, store = store, field = field,
        value = owner[store][field], alias = owner[field] }
      owner[store][field] = value
      if owner[field] ~= nil then owner[field] = value end
    end
  end
  install("_parameters", parameters)
  install("_buffers", buffers)
  local ok, result = pcall(function(...) return module(...) end, ...)
  for index = #saved, 1, -1 do
    local entry = saved[index]
    entry.owner[entry.store][entry.field] = entry.value
    if entry.alias ~= nil then entry.owner[entry.field] = entry.alias end
  end
  if not ok then error(result, 2) end
  return result
end

M.stateless = stateless

local parametrize = {}

function parametrize.register_parametrization(module, name, parametrization)
  if type(module) ~= "table" or module._parameters == nil then
    error("register_parametrization expects a module", 3)
  end
  local original = module._parameters[name]
  if original == nil then
    error("register_parametrization: no parameter named '" .. tostring(name) ..
      "'", 3)
  end
  local value
  if type(parametrization) == "function" then
    value = parametrization(original)
  elseif type(parametrization) == "table" then
    value = parametrization(original)
  else
    error("parametrization must be a function or a module", 3)
  end
  if not torch.is_tensor(value) then
    error("parametrization must return a Tensor", 3)
  end
  module._parametrizations = module._parametrizations or {}
  module._parametrizations[name] = {
    original = original,
    parametrization = parametrization,
  }
  value:requires_grad_(true)
  module._parameters[name] = value
  if module[name] ~= nil then module[name] = value end
  return module
end

function parametrize.reparametrize(module)
  if module._parametrizations == nil then return module end
  for name, entry in pairs(module._parametrizations) do
    local value
    if type(entry.parametrization) == "function" then
      value = entry.parametrization(entry.original)
    else
      value = entry.parametrization(entry.original)
    end
    if torch.is_tensor(value) then
      value:requires_grad_(true)
      module._parameters[name] = value
      if module[name] ~= nil then module[name] = value end
    end
  end
  return module
end

function parametrize.is_parametrized(module, name)
  if module._parametrizations == nil then return false end
  if name == nil then
    for _ in pairs(module._parametrizations) do return true end
    return false
  end
  return module._parametrizations[name] ~= nil
end

function parametrize.cached(fn)
  if type(fn) ~= "function" then
    error("parametrize.cached expects a function", 3)
  end
  return fn()
end

function parametrize.remove_parametrizations(module, name)
  local entry = module._parametrizations and module._parametrizations[name]
  if entry == nil then
    error("remove_parametrizations: parameter is not parametrized", 3)
  end
  module._parameters[name] = entry.original
  if module[name] ~= nil then module[name] = entry.original end
  module._parametrizations[name] = nil
  return module
end

M.parametrize = parametrize

function M.get_total_norm(tensors, norm_type, error_if_nonfinite)
  norm_type = norm_type or 2
  if type(tensors) ~= "table" then
    error("get_total_norm expects a list of tensors", 3)
  end
  local values = {}
  for index = 1, #tensors do
    local tensor = tensors[index]
    if not torch.is_tensor(tensor) then
      error("get_total_norm entry " .. index .. " is not a Tensor", 3)
    end
    values[#values + 1] = tensor
  end
  local total
  if norm_type == math.huge then
    total = torch.tensor(0, { dtype = torch.float64 })
    for _, tensor in ipairs(values) do
      total = torch.maximum(total, tensor:abs():max())
    end
  else
    local sum = torch.tensor(0, { dtype = torch.float64 })
    for _, tensor in ipairs(values) do
      sum = sum:add(tensor:abs():pow(norm_type):sum())
    end
    total = sum:pow(1 / norm_type)
  end
  if error_if_nonfinite and not total:isfinite():item() then
    error("get_total_norm: total norm is non-finite", 3)
  end
  return total
end

function M.clip_grads_with_norm_(parameters, max_norm, total_norm)
  if type(max_norm) ~= "number" or max_norm < 0 then
    error("clip_grads_with_norm_ max_norm must be non-negative", 3)
  end
  local grads = collect_grads(parameters, "clip_grads_with_norm_")
  local norm = total_norm
  if norm == nil then norm = M.get_total_norm(grads) end
  if not torch.is_tensor(norm) then
    norm = torch.tensor(norm, { dtype = torch.float64 })
  end
  local value = norm:item()
  if value > max_norm and value > 0 then
    local scale = max_norm / (value + 1e-6)
    torch.no_grad(function()
      for _, grad in ipairs(grads) do grad:mul_(scale) end
    end)
  end
  return parameters
end

function M.clip_grad_norm_(parameters, max_norm, norm_type)
  max_norm = max_norm or 1
  norm_type = norm_type or 2
  if max_norm < 0 then error("clip_grad_norm_ max_norm must be >= 0", 3) end
  local grads = collect_grads(parameters, "clip_grad_norm_")
  local total
  if norm_type == math.huge then
    total = torch.tensor(0, { dtype = torch.float64 })
    for _, grad in ipairs(grads) do
      total = torch.maximum(total, grad:abs():max())
    end
  else
    local sum = torch.tensor(0, { dtype = torch.float64 })
    for _, grad in ipairs(grads) do
      sum = sum:add(grad:abs():pow(norm_type):sum())
    end
    total = sum:pow(1 / norm_type)
  end
  local value = total:item()
  if value > max_norm and value > 0 then
    local scale = max_norm / (value + 1e-6)
    torch.no_grad(function()
      for _, grad in ipairs(grads) do grad:mul_(scale) end
    end)
  end
  return total
end

function M.clip_grad_norm(parameters, max_norm, norm_type)
  return M.clip_grad_norm_(parameters, max_norm, norm_type)
end

function M.clip_grad_value_(parameters, clip_value)
  if type(clip_value) ~= "number" or clip_value < 0 then
    error("clip_grad_value_ clip_value must be non-negative", 3)
  end
  local grads = collect_grads(parameters, "clip_grad_value_")
  torch.no_grad(function()
    for _, grad in ipairs(grads) do
      grad:clamp_(-clip_value, clip_value)
    end
  end)
  return parameters
end

local function orthogonalize(weight)
  local torch = require("torch")
  if not torch.is_tensor(weight) or weight:dim() ~= 2 then
    error("orthogonal expects a 2-D weight matrix", 3)
  end
  local q, r = torch.linalg.qr(weight)
  local columns = q:size(2)
  local result = torch.zeros_like(q)
  for j = 1, columns do
    local diagonal = r:get(j, j)
    local sign = diagonal < 0 and -1 or 1
    for i = 1, q:size(1) do
      result:set(i, j, q:get(i, j) * sign)
    end
  end
  return result
end

function M.orthogonal(module, name)
  name = name or "weight"
  if type(module) ~= "table" or module._parameters == nil then
    error("orthogonal expects an nn.Module", 3)
  end
  return M.parametrize.register_parametrization(module, name, orthogonalize)
end

function M.remove_orthogonal(module, name)
  name = name or "weight"
  return M.parametrize.remove_parametrizations(module, name)
end

M.parametrizations = {
  weight_norm = function(module, name, dim)
    return M.weight_norm(module, name, dim)
  end,
  spectral_norm = function(module, name, dim, n_power_iterations, eps)
    return M.spectral_norm(module, name, dim, n_power_iterations, eps)
  end,
  orthogonal = function(module, name)
    return M.orthogonal(module, name)
  end,
}

function M.skip_init(module_cls, ...)
  local torch = require("torch")
  if type(module_cls) ~= "function" and type(module_cls) ~= "table" then
    error("skip_init expects a module class", 3)
  end
  local module = module_cls(...)
  if type(module) ~= "table" or module._parameters == nil then
    error("skip_init expects a module class returning an nn.Module", 3)
  end
  for _, name in ipairs(module._parameter_order) do
    local parameter = module._parameters[name]
    local empty = torch.empty_like(parameter)
    empty:requires_grad_(parameter:requires_grad())
    module._parameters[name] = empty
    if module[name] ~= nil then module[name] = empty end
  end
  return module
end

local prune = {}

local function prune_state(module, name, create)
  local parameter = module._parameters and module._parameters[name]
  if parameter == nil then
    error("prune: module has no parameter '" .. tostring(name) .. "'", 3)
  end
  module._prune_state = module._prune_state or {}
  local state = module._prune_state[name]
  if state == nil and create then
    state = { original = parameter:clone(),
      mask = require("torch").ones_like(parameter) }
    module._prune_state[name] = state
  end
  return state, parameter
end

local function apply_mask(module, name, mask)
  local state, parameter = prune_state(module, name, true)
  state.mask = mask
  require("torch").no_grad(function()
    parameter:copy_(state.original:mul(mask:to(parameter:dtype())))
  end)
  return module
end

local function prune_count(parameter, amount)
  local numel = parameter:numel()
  local count
  if amount < 1 then
    count = math.floor(amount * numel + 0.5)
  else
    count = math.floor(amount)
  end
  if count < 0 then count = 0 end
  if count > numel then count = numel end
  return count
end

function prune.custom_from_mask(module, name, mask)
  local _, parameter = prune_state(module, name, false)
  if not require("torch").is_tensor(mask) then
    error("prune.custom_from_mask expects a mask tensor", 3)
  end
  local parameter_sizes, mask_sizes = parameter:sizes(), mask:sizes()
  if #parameter_sizes ~= #mask_sizes then
    error("prune.custom_from_mask shape mismatch", 3)
  end
  for i = 1, #parameter_sizes do
    if parameter_sizes[i] ~= mask_sizes[i] then
      error("prune.custom_from_mask shape mismatch", 3)
    end
  end
  return apply_mask(module, name, mask)
end

function prune.random_unstructured(module, name, amount)
  local torch = require("torch")
  local _, parameter = prune_state(module, name, false)
  local count = prune_count(parameter, amount)
  local mask = torch.ones_like(parameter)
  local flat = mask:flatten()
  local order = torch.randperm(parameter:numel()):to("int64"):add(1)
  for i = 1, count do flat:set(order:get(i), 0) end
  return apply_mask(module, name, mask)
end

function prune.l1_unstructured(module, name, amount)
  local torch = require("torch")
  local _, parameter = prune_state(module, name, false)
  local count = prune_count(parameter, amount)
  local mask = torch.ones_like(parameter)
  local flat = mask:flatten()
  local _, indices = parameter:abs():flatten():sort()
  for i = 1, count do flat:set(indices:get(i), 0) end
  return apply_mask(module, name, mask)
end

function prune.remove(module, name)
  local state = module._prune_state and module._prune_state[name]
  if state == nil then
    error("prune.remove: parameter '" .. tostring(name) .. "' is not pruned",
      3)
  end
  local parameter = module._parameters[name]
  require("torch").no_grad(function()
    parameter:copy_(state.original)
  end)
  module._prune_state[name] = nil
  if next(module._prune_state) == nil then module._prune_state = nil end
  return module
end

function prune.random_structured(module, name, amount, dim)
  local torch = require("torch")
  local _, parameter = prune_state(module, name, false)
  dim = dim or 1
  if dim < 0 then dim = parameter:dim() + dim + 1 end
  if dim < 1 or dim > parameter:dim() then
    error("prune.random_structured dimension is out of range", 3)
  end
  local group_count = parameter:size(dim)
  local count
  if amount < 1 then
    count = math.floor(amount * group_count + 0.5)
  else
    count = math.floor(amount)
  end
  if count < 0 then count = 0 end
  if count > group_count then count = group_count end
  local mask = torch.ones_like(parameter)
  if count > 0 then
    local order = torch.randperm(group_count):to("int64"):add(1)
    for i = 1, count do
      mask:select(dim, order:get(i)):fill_(0)
    end
  end
  return apply_mask(module, name, mask)
end

function prune.ln_structured(module, name, amount, n, dim)
  local torch = require("torch")
  local _, parameter = prune_state(module, name, false)
  dim = dim or 1
  if dim < 0 then dim = parameter:dim() + dim + 1 end
  if dim < 1 or dim > parameter:dim() then
    error("prune.ln_structured dimension is out of range", 3)
  end
  local count = prune_count(parameter, amount)
  local norm = parameter:abs():pow(n):sum(dim, true):pow(1 / n)
  local group_count = norm:numel()
  if count > group_count then count = group_count end
  local mask = torch.ones_like(parameter)
  if count > 0 then
    local _, indices = norm:flatten():sort()
    local selected = torch.zeros(group_count, { dtype = parameter:dtype() })
    for i = 1, count do selected:set(indices:get(i), 1) end
    local keep = selected:reshape(norm:sizes()):neg():add(1)
    local expanded = keep:expand(unpack(parameter:sizes()))
    mask = torch.ones_like(parameter):mul(expanded)
  end
  return apply_mask(module, name, mask)
end

function prune.global_unstructured(parameters, amount)
  local torch = require("torch")
  if type(parameters) ~= "table" or #parameters == 0 then
    error("prune.global_unstructured expects a non-empty parameter list", 3)
  end
  local entries = {}
  for _, pair in ipairs(parameters) do
    local module, name = pair[1], pair[2]
    local state, parameter = prune_state(module, name, true)
    entries[#entries + 1] = { module = module, name = name,
      parameter = parameter, state = state,
      mask = torch.ones_like(parameter) }
  end
  local values = {}
  local total = 0
  for _, entry in ipairs(entries) do
    local flat = entry.parameter:abs():flatten()
    for i = 1, flat:numel() do
      values[#values + 1] = { value = flat:get(i), entry = entry, index = i }
    end
    total = total + flat:numel()
  end
  table.sort(values, function(a, b) return a.value < b.value end)
  local count
  if amount < 1 then
    count = math.floor(amount * total + 0.5)
  else
    count = math.floor(amount)
  end
  if count < 0 then count = 0 end
  if count > total then count = total end
  for i = 1, count do
    local item = values[i]
    item.entry.mask:flatten():set(item.index, 0)
  end
  for _, entry in ipairs(entries) do
    apply_mask(entry.module, entry.name, entry.mask)
  end
  return parameters
end

function prune.is_pruned(module)
  return module._prune_state ~= nil and next(module._prune_state) ~= nil
end

M.prune = prune

return M
