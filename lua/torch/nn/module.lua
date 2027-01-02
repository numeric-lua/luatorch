--
-- torch.nn.module
--
-- A small, Torch7-flavoured module system built on Tensor autograd.
-- Modules only implement forward(); gradients come from Tensor:backward().
--
local torch = require("torch")
local ffi = require("ffi")
local lib = require("torch.lib").lib
local Tensor = require("torch.tensor")

local Module = {}
Module.__index = Module
Module.__name = "Module"

function Module.new()
  return setmetatable({
    training = true,
    _parameters = {},
    _parameter_order = {},
    _buffers = {},
    _buffer_order = {},
    _modules = {},
    _module_order = {},
  }, Module)
end

local global_pre_hooks = {}
local global_forward_hooks = {}
local global_full_backward_hooks = {}
local global_full_backward_pre_hooks = {}

-- Build a subclass of Module.  Instances get metamethods copied onto the
-- class itself because Lua looks up metamethods without following __index.
local function class(name)
  local cls = {}
  cls.__index = cls
  cls.__name = name
  cls.__call = function(self, ...)
    if self._hooks == nil and #global_pre_hooks == 0 and
        #global_forward_hooks == 0 and #global_full_backward_hooks == 0 and
        #global_full_backward_pre_hooks == 0 then
      return self:forward(...)
    end
    return Module._call_with_hooks(self, ...)
  end
  cls.__tostring = function(self)
    return self:format()
  end
  setmetatable(cls, {
    __index = Module,
    __call = function(c, ...)
      return c.new(...)
    end,
  })
  return cls
end

Module.class = class

function Module:forward()
  error("forward() is not implemented for " .. self:_get_name(), 2)
end

local function register_global_hook(list, fn)
  if type(fn) ~= "function" then error("hook must be a function", 3) end
  list[#list + 1] = fn
  local handle = { _removed = false }
  function handle:remove()
    if self._removed then return end
    self._removed = true
    for index = #list, 1, -1 do
      if list[index] == fn then table.remove(list, index) end
    end
  end
  return handle
end

function Module.register_module_forward_pre_hook(fn)
  return register_global_hook(global_pre_hooks, fn)
end

function Module.register_module_forward_hook(fn)
  return register_global_hook(global_forward_hooks, fn)
end

function Module.register_module_full_backward_hook(fn)
  return register_global_hook(global_full_backward_hooks, fn)
end

function Module.register_module_full_backward_pre_hook(fn)
  return register_global_hook(global_full_backward_pre_hooks, fn)
end

function Module:__call(...)
  if self._hooks == nil and #global_pre_hooks == 0 and
      #global_forward_hooks == 0 and #global_full_backward_hooks == 0 and
      #global_full_backward_pre_hooks == 0 then
    return self:forward(...)
  end
  return Module._call_with_hooks(self, ...)
end

-- ---------------------------------------------------------------------------
-- module hooks
-- ---------------------------------------------------------------------------

local unpack = table.unpack or unpack

local function pack(...)
  return { n = select("#", ...), ... }
end

local function packed_argument(values)
  if values.n == 1 then
    return values[1]
  end
  if values.n == 0 then
    return nil
  end
  return values
end

-- Full backward hooks work by attaching ordinary Tensor hooks to the most
-- recent forward's input and output.  Those handles must be released when the
-- backward pass finishes (or before the next forward) so they do not pin the
-- graph alive.
local function release_backward_handles(module)
  local handles = module._module_backward_handles
  if handles == nil then
    return
  end
  module._module_backward_handles = nil
  for index = 1, #handles do
    handles[index]:remove()
  end
end

local function hooks_empty(hooks)
  for _, kind in ipairs({ "forward_pre", "forward", "full_backward",
    "full_backward_pre" }) do
    local list = hooks[kind]
    if list ~= nil and #list > 0 then
      return false
    end
  end
  return true
end

local function remove_module_hook(handle)
  if handle._removed then
    return
  end
  handle._removed = true
  local module = handle._module
  local hooks = module._hooks
  if hooks == nil then
    return
  end
  local list = hooks[handle._entry.kind]
  if list ~= nil then
    for index = 1, #list do
      if list[index] == handle._entry then
        table.remove(list, index)
        break
      end
    end
  end
  if hooks_empty(hooks) then
    module._hooks = nil
    release_backward_handles(module)
  end
end

local function register_module_hook(module, kind, fn)
  if type(fn) ~= "function" then
    error("hook must be a function", 3)
  end
  local hooks = module._hooks
  if hooks == nil then
    hooks = {}
    module._hooks = hooks
  end
  local list = hooks[kind]
  if list == nil then
    list = {}
    hooks[kind] = list
  end
  local entry = { fn = fn, kind = kind }
  list[#list + 1] = entry
  -- As with Tensor hooks, the handle owns a strong reference to the module so
  -- `remove` stays valid after the caller drops theirs.
  return {
    _module = module,
    _entry = entry,
    remove = remove_module_hook,
  }
end

function Module:register_forward_pre_hook(fn)
  return register_module_hook(self, "forward_pre", fn)
end

function Module:register_forward_hook(fn)
  return register_module_hook(self, "forward", fn)
end

function Module:register_full_backward_hook(fn)
  return register_module_hook(self, "full_backward", fn)
end

function Module:register_backward_hook(fn)
  return self:register_full_backward_hook(fn)
end

function Module:register_full_backward_pre_hook(fn)
  return register_module_hook(self, "full_backward_pre", fn)
end

function Module:share_memory()
  return self
end

function Module:compile(...)
  return self
end

local function collect_tensor_positions(values)
  local result = {}
  for index = 1, values.n do
    if torch.is_tensor(values[index]) then
      result[#result + 1] = { index = index, tensor = values[index] }
    end
  end
  return result
end

local function setup_full_backward(module, args, outputs, entries,
    pre_entries)
  local input_positions = collect_tensor_positions(args)
  local output_positions = collect_tensor_positions(outputs)
  if #input_positions > 1 then
    error("register_full_backward_hook supports modules with a single Tensor input, got "
      .. #input_positions, 3)
  end
  if #output_positions > 1 then
    error("register_full_backward_hook supports modules with a single Tensor output, got "
      .. #output_positions, 3)
  end
  if #output_positions == 0 then
    return
  end
  local output = output_positions[1].tensor
  if not output:requires_grad() then
    return
  end

  release_backward_handles(module)

  local input = nil
  if #input_positions == 1 and input_positions[1].tensor:requires_grad() then
    input = input_positions[1].tensor
  end

  local handles = {}
  module._module_backward_handles = handles
  local grad_output = nil

  local function hook_fn(entry)
    return type(entry) == "table" and entry.fn or entry
  end

  local function run_pre_hooks(gradient)
    local result = gradient
    for index = 1, #(pre_entries or {}) do
      local replacement = hook_fn(pre_entries[index])(module, result)
      if replacement ~= nil then
        if not torch.is_tensor(replacement) then
          error("full backward pre hook must return a Tensor or nil", 0)
        end
        result = replacement
      end
    end
    return result
  end

  local function run_output_only_hooks(gradient)
    for index = 1, #entries do
      local replacement = hook_fn(entries[index])(module, nil, gradient)
      if replacement ~= nil then
        error("full backward hook cannot replace grad_input when the module has no differentiable input", 0)
      end
    end
  end

  -- The output hook captures grad_output first; the input hook below consumes
  -- it.  Registering it first also handles modules whose input is the output.
  handles[#handles + 1] = output:register_hook(function(gradient)
    local ok_pre, replaced = pcall(run_pre_hooks, gradient)
    if not ok_pre then
      release_backward_handles(module)
      error(replaced, 0)
    end
    gradient = replaced
    grad_output = gradient
    if input ~= nil then
      return nil
    end
    local ok, problem = pcall(run_output_only_hooks, gradient)
    release_backward_handles(module)
    if not ok then
      error(problem, 0)
    end
    return nil
  end)

  if input == nil then
    return
  end

  local function run_input_hooks(grad_input)
    local result = grad_input
    for index = 1, #entries do
      local replacement = hook_fn(entries[index])(module, result, grad_output)
      if replacement ~= nil then
        if not torch.is_tensor(replacement) then
          error("full backward hook must return a Tensor or nil", 0)
        end
        result = replacement
      end
    end
    return result
  end

  handles[#handles + 1] = input:register_hook(function(grad_input)
    if grad_output == nil then
      return nil
    end
    local ok, result = pcall(run_input_hooks, grad_input)
    grad_output = nil
    release_backward_handles(module)
    if not ok then
      error(result, 0)
    end
    return result
  end)
end

function Module._call_with_hooks(self, ...)
  local hooks = self._hooks or {}
  local args = pack(...)

  local function run_pre(list)
    if list ~= nil and #list > 0 then
      local snapshot = {}
      for index = 1, #list do snapshot[index] = list[index] end
      for index = 1, #snapshot do
        local entry = snapshot[index]
        local fn = type(entry) == "table" and entry.fn or entry
        local result = pack(fn(self, unpack(args, 1, args.n)))
        if result.n > 0 and not (result.n == 1 and result[1] == nil) then
          args = result
        end
      end
    end
  end
  run_pre(global_pre_hooks)
  run_pre(hooks.forward_pre)

  local outputs = pack(self:forward(unpack(args, 1, args.n)))
  local input_argument = packed_argument(args)

  local function run_forward(list)
    if list ~= nil and #list > 0 then
      local snapshot = {}
      for index = 1, #list do snapshot[index] = list[index] end
      for index = 1, #snapshot do
        local entry = snapshot[index]
        local fn = type(entry) == "table" and entry.fn or entry
        local result = pack(fn(self, input_argument,
          packed_argument(outputs)))
        if result.n > 0 and not (result.n == 1 and result[1] == nil) then
          outputs = result
        end
      end
    end
  end
  run_forward(hooks.forward)
  run_forward(global_forward_hooks)

  local backward_hooks = hooks.full_backward
  local backward_pre_hooks = hooks.full_backward_pre
  local has_backward = (backward_hooks ~= nil and #backward_hooks > 0) or
    (backward_pre_hooks ~= nil and #backward_pre_hooks > 0) or
    #global_full_backward_hooks > 0 or #global_full_backward_pre_hooks > 0
  if has_backward and torch.is_grad_enabled() then
    local snapshot = {}
    if backward_hooks ~= nil then
      for index = 1, #backward_hooks do snapshot[index] = backward_hooks[index] end
    end
    for index = 1, #global_full_backward_hooks do
      snapshot[#snapshot + 1] = global_full_backward_hooks[index]
    end
    local pre_snapshot = {}
    if backward_pre_hooks ~= nil then
      for index = 1, #backward_pre_hooks do
        pre_snapshot[index] = backward_pre_hooks[index]
      end
    end
    for index = 1, #global_full_backward_pre_hooks do
      pre_snapshot[#pre_snapshot + 1] =
        global_full_backward_pre_hooks[index]
    end
    setup_full_backward(self, args, outputs, snapshot, pre_snapshot)
  end

  return unpack(outputs, 1, outputs.n)
end

function Module:_get_name()
  local mt = getmetatable(self)
  return (mt and mt.__name) or "Module"
end

function Module:extra_repr()
  return ""
end

function Module:format()
  return self:_get_name() .. "(" .. self:extra_repr() .. ")"
end

function Module:register_parameter(name, tensor)
  if not torch.is_tensor(tensor) then
    error("register_parameter expects a Tensor", 3)
  end
  if self._parameters[name] ~= nil then
    error("parameter '" .. name .. "' is already registered", 3)
  end
  if tensor:is_floating_point() then
    tensor:requires_grad_(true)
  end
  self._parameters[name] = tensor
  self._parameter_order[#self._parameter_order + 1] = name
  return tensor
end

function Module:register_buffer(name, tensor)
  if not torch.is_tensor(tensor) then
    error("register_buffer expects a Tensor", 3)
  end
  self._buffers[name] = tensor
  self._buffer_order[#self._buffer_order + 1] = name
  return tensor
end

function Module:register_module(name, child)
  if not (type(child) == "table" and child.forward) then
    error("register_module expects a Module", 3)
  end
  self._modules[name] = child
  self._module_order[#self._module_order + 1] = name
  return child
end

function Module:_collect_parameters(out)
  for _, name in ipairs(self._parameter_order) do
    out[#out + 1] = self._parameters[name]
  end
  for _, name in ipairs(self._module_order) do
    self._modules[name]:_collect_parameters(out)
  end
  return out
end

function Module:add_module(name, module)
  if type(name) ~= "string" or name == "" or name:find("%.") then
    error("add_module expects a non-empty name without dots", 3)
  end
  if type(module) ~= "table" or module.forward == nil then
    error("add_module expects a Module", 3)
  end
  if self._modules[name] == nil then
    self._module_order[#self._module_order + 1] = name
  end
  self._modules[name] = module
  return self
end

function Module:named_children()
  local result = {}
  for _, name in ipairs(self._module_order) do
    result[name] = self._modules[name]
  end
  return result
end

function Module:get_submodule(target)
  if type(target) ~= "string" or target == "" then
    error("get_submodule expects a non-empty dotted path", 3)
  end
  local current = self
  for part in target:gmatch("[^.]+") do
    local child = current._modules and current._modules[part]
    if child == nil then
      error("get_submodule: no module named '" .. target .. "'", 3)
    end
    current = child
  end
  return current
end

function Module:set_submodule(target, module)
  if type(target) ~= "string" or target == "" then
    error("set_submodule expects a non-empty dotted path", 3)
  end
  if type(module) ~= "table" or module.forward == nil then
    error("set_submodule expects a Module", 3)
  end
  local parent_path, leaf = target:match("^(.*)%.([^.]+)$")
  local parent = self
  if parent_path ~= nil and parent_path ~= "" then
    parent = self:get_submodule(parent_path)
  else
    leaf = target
  end
  if parent._modules[leaf] == nil then
    parent._module_order[#parent._module_order + 1] = leaf
  end
  parent._modules[leaf] = module
  return self
end

function Module:children()
  local result = {}
  for _, name in ipairs(self._module_order) do
    result[#result + 1] = self._modules[name]
  end
  return result
end

function Module:modules()
  local result = { self }
  for _, child in ipairs(self:children()) do
    for _, module in ipairs(child:modules()) do
      result[#result + 1] = module
    end
  end
  return result
end

function Module:named_modules(prefix)
  prefix = prefix or ""
  local result = {}
  if prefix == "" then result[""] = self end
  for _, name in ipairs(self._module_order) do
    local key = prefix == "" and name or (prefix .. "." .. name)
    local child = self._modules[name]
    result[key] = child
    for child_key, module in pairs(child:named_modules(key)) do
      result[child_key] = module
    end
  end
  return result
end

function Module:parameters()
  return self:_collect_parameters({})
end

function Module:named_parameters(prefix)
  prefix = prefix or ""
  local result = {}
  for _, name in ipairs(self._parameter_order) do
    result[prefix .. name] = self._parameters[name]
  end
  for _, name in ipairs(self._module_order) do
    local child = self._modules[name]:named_parameters(prefix .. name .. ".")
    for key, value in pairs(child) do
      result[key] = value
    end
  end
  return result
end

function Module:buffers()
  local result = {}
  for _, name in ipairs(self._buffer_order) do
    result[#result + 1] = self._buffers[name]
  end
  for _, name in ipairs(self._module_order) do
    for _, buffer in ipairs(self._modules[name]:buffers()) do
      result[#result + 1] = buffer
    end
  end
  return result
end

local function split_target(target, name)
  if type(target) ~= "string" or target == "" then
    error(name .. " expects a non-empty dotted path", 3)
  end
  local parts = {}
  for part in target:gmatch("[^.]+") do parts[#parts + 1] = part end
  return parts
end

function Module:get_parameter(target)
  local parts = split_target(target, "get_parameter")
  local field = table.remove(parts)
  local module = #parts > 0 and self:get_submodule(table.concat(parts, "."))
    or self
  local parameter = module._parameters[field]
  if parameter == nil then
    error("get_parameter: no parameter named '" .. target .. "'", 3)
  end
  return parameter
end

function Module:get_buffer(target)
  local parts = split_target(target, "get_buffer")
  local field = table.remove(parts)
  local module = #parts > 0 and self:get_submodule(table.concat(parts, "."))
    or self
  local buffer = module._buffers[field]
  if buffer == nil then
    error("get_buffer: no buffer named '" .. target .. "'", 3)
  end
  return buffer
end

function Module:named_buffers(prefix)
  prefix = prefix or ""
  local result = {}
  for _, name in ipairs(self._buffer_order) do
    result[prefix .. name] = self._buffers[name]
  end
  for _, name in ipairs(self._module_order) do
    local child = self._modules[name]:named_buffers(prefix .. name .. ".")
    for key, value in pairs(child) do
      result[key] = value
    end
  end
  return result
end

-- Switch `requires_grad` on every parameter, including nested containers.
function Module:requires_grad_(requires_grad)
  if requires_grad == nil then requires_grad = true end
  for _, parameter in ipairs(self:parameters()) do
    parameter:requires_grad_(requires_grad)
  end
  return self
end

function Module:zero_grad()
  for _, parameter in ipairs(self:parameters()) do
    parameter:zero_grad()
  end
  return self
end

function Module:train(mode)
  if mode == nil then
    mode = true
  end
  self.training = mode and true or false
  for _, name in ipairs(self._module_order) do
    self._modules[name]:train(self.training)
  end
  return self
end

function Module:eval()
  return self:train(false)
end

function Module:to(dtype)
  torch.no_grad(function()
    for _, name in ipairs(self._parameter_order) do
      local converted = self._parameters[name]:to(dtype)
      if converted:is_floating_point() then
        converted:requires_grad_(true)
      end
      self._parameters[name] = converted
    end
    for _, name in ipairs(self._buffer_order) do
      self._buffers[name] = self._buffers[name]:to(dtype)
    end
    for _, name in ipairs(self._module_order) do
      self._modules[name]:to(dtype)
    end
  end)
  self:_refresh_aliases()
  return self
end

function Module:float()
  return self:to("float32")
end

function Module:double()
  return self:to("float64")
end

function Module:half()
  return self:to("float16")
end

function Module:type(dtype)
  return self:to(dtype)
end

function Module:cpu()
  return self
end

-- Subclasses that expose `self.weight` / `self.bias` conveniences override this
-- to refresh them after dtype conversion replaces parameter objects.
function Module:_refresh_aliases() end

-- Apply a function to every child module first, then to this module, mirroring
-- PyTorch's Module.apply traversal.
function Module:apply(fn)
  if type(fn) ~= "function" then
    error("Module:apply expects a function", 2)
  end
  for _, name in ipairs(self._module_order) do
    self._modules[name]:apply(fn)
  end
  fn(self)
  return self
end

function Module:_apply(fn)
  if type(fn) ~= "function" then
    error("Module:_apply expects a function", 2)
  end
  for _, name in ipairs(self._module_order) do
    self._modules[name]:_apply(fn)
  end
  fn(self)
  return self
end

function Module:register_module(name, module)
  return self:add_module(name, module)
end

function Module:get_extra_state()
  return self._extra_state
end

function Module:set_extra_state(state)
  self._extra_state = state
  return self
end

function Module:to_empty(device)
  if device ~= nil and device ~= "cpu" then
    error("to_empty: only the CPU device is supported", 3)
  end
  return self
end

local function make_state_hook(list, fn)
  if type(fn) ~= "function" then error("hook must be a function", 3) end
  list[#list + 1] = fn
  local handle = { _removed = false }
  function handle:remove()
    if self._removed then return end
    self._removed = true
    for index = #list, 1, -1 do
      if list[index] == fn then table.remove(list, index) end
    end
  end
  return handle
end

function Module:register_state_dict_pre_hook(fn)
  self._state_dict_pre_hooks = self._state_dict_pre_hooks or {}
  return make_state_hook(self._state_dict_pre_hooks, fn)
end

function Module:register_state_dict_post_hook(fn)
  self._state_dict_post_hooks = self._state_dict_post_hooks or {}
  return make_state_hook(self._state_dict_post_hooks, fn)
end

function Module:register_load_state_dict_pre_hook(fn)
  self._load_state_dict_pre_hooks = self._load_state_dict_pre_hooks or {}
  return make_state_hook(self._load_state_dict_pre_hooks, fn)
end

function Module:register_load_state_dict_post_hook(fn)
  self._load_state_dict_post_hooks = self._load_state_dict_post_hooks or {}
  return make_state_hook(self._load_state_dict_post_hooks, fn)
end

local function collect_state(module, result, prefix, keep_vars)
  local function snapshot(tensor)
    if keep_vars then return tensor end
    return tensor:detach():clone()
  end
  for _, name in ipairs(module._parameter_order) do
    result[prefix .. name] = snapshot(module._parameters[name])
  end
  for _, name in ipairs(module._buffer_order) do
    result[prefix .. name] = snapshot(module._buffers[name])
  end
  for _, name in ipairs(module._module_order) do
    local child = module._modules[name]
    if child._state_dict_pre_hooks ~= nil then
      for _, hook in ipairs(child._state_dict_pre_hooks) do hook(child) end
    end
    collect_state(child, result, prefix .. name .. ".", keep_vars)
    if child._state_dict_post_hooks ~= nil then
      for _, hook in ipairs(child._state_dict_post_hooks) do
        hook(child, result)
      end
    end
  end
end

function Module:state_dict(destination, prefix, keep_vars)
  if destination ~= nil and type(destination) ~= "table" then
    error("state_dict destination must be a table", 2)
  end
  if prefix ~= nil and type(prefix) ~= "string" then
    error("state_dict prefix must be a string", 2)
  end
  local result = destination or {}
  prefix = prefix or ""
  keep_vars = keep_vars and true or false
  if self._state_dict_pre_hooks ~= nil then
    for _, hook in ipairs(self._state_dict_pre_hooks) do hook(self) end
  end
  -- Detached clones: mutating the model afterwards must not silently
  -- change a snapshot the caller intends to save or reload.
  collect_state(self, result, prefix, keep_vars)
  if self._state_dict_post_hooks ~= nil then
    for _, hook in ipairs(self._state_dict_post_hooks) do hook(self, result) end
  end
  return result
end

function Module:save(path)
  require("torch.nn.serialization").save(self, path)
  return self
end

function Module:load(path)
  require("torch.nn.serialization").load(self, path)
  return self
end

function Module:save_safetensors(path, options)
  require("torch.nn.safetensors").save(self, path, options)
  return self
end

function Module:load_safetensors(path, options)
  require("torch.nn.safetensors").load(self, path, options)
  return self
end

local function sorted_state_keys(state)
  local keys = {}
  for key in pairs(state) do keys[#keys + 1] = key end
  table.sort(keys)
  return keys
end

-- PyTorch-loadable state-dict archive: each key is written directly into a
-- torch::serialize archive, so `torch.load` in Python returns a dict of tensors.
function Module:save_pytorch(path)
  local state = self:state_dict()
  local keys = sorted_state_keys(state)
  local names = ffi.new("const char*[?]", math.max(#keys, 1))
  local tensors = ffi.new("lt_tensor*[?]", math.max(#keys, 1))
  for index = 1, #keys do
    names[index - 1] = keys[index]
    tensors[index - 1] = state[keys[index]].h
  end
  local status = lib.lt_save_state_dict(path, names, tensors, #keys)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 2) end
  return self
end

function Module:load_pytorch(path)
  local state = self:state_dict()
  local keys = sorted_state_keys(state)
  local names = ffi.new("const char*[?]", math.max(#keys, 1))
  local out = ffi.new("lt_tensor*[?]", math.max(#keys, 1))
  for index = 1, #keys do names[index - 1] = keys[index] end
  local status = lib.lt_load_state_dict(path, names, #keys, out)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 2) end
  local loaded = {}
  for index = 1, #keys do
    loaded[keys[index]] = Tensor._wrap_pointer(out[index - 1])
  end
  self:load_state_dict(loaded, true)
  return self
end

local function collect_state_entries(module, prefix, result)
  for _, name in ipairs(module._parameter_order) do
    result[prefix .. name] = {
      owner = module,
      storage = "_parameters",
      field = name,
      tensor = module._parameters[name],
    }
  end
  for _, name in ipairs(module._buffer_order) do
    result[prefix .. name] = {
      owner = module,
      storage = "_buffers",
      field = name,
      tensor = module._buffers[name],
    }
  end
  for _, name in ipairs(module._module_order) do
    collect_state_entries(module._modules[name], prefix .. name .. ".", result)
  end
end

function Module:load_state_dict(source, strict, assign)
  if strict == nil then
    strict = true
  end
  if assign ~= nil and type(assign) ~= "boolean" then
    error("load_state_dict assign must be a boolean", 3)
  end
  assign = assign and true or false
  if self._load_state_dict_pre_hooks ~= nil then
    for _, hook in ipairs(self._load_state_dict_pre_hooks) do
      hook(self, source)
    end
  end
  local entries = {}
  collect_state_entries(self, "", entries)

  local seen = {}
  for name, entry in pairs(entries) do
    local destination = entry.tensor
    local value = source[name]
    if value == nil then
      if strict then
        error("missing key in state_dict: " .. name, 3)
      end
    else
      if not torch.is_tensor(value) then
        error("state_dict entry '" .. name .. "' is not a Tensor", 3)
      end
      if #destination:sizes() ~= #value:sizes() then
        error("size mismatch for '" .. name .. "'", 3)
      end
      local destination_sizes = destination:sizes()
      local value_sizes = value:sizes()
      for i = 1, #destination_sizes do
        if destination_sizes[i] ~= value_sizes[i] then
          error("size mismatch for '" .. name .. "'", 3)
        end
      end
      if assign then
        entry.owner[entry.storage][entry.field] = value
        if entry.owner[entry.field] ~= nil then
          entry.owner[entry.field] = value
        end
      else
        torch.no_grad(function()
          destination:copy_(value)
        end)
      end
      seen[name] = true
    end
  end

  if strict then
    for name in pairs(source) do
      if not seen[name] and entries[name] == nil then
        error("unexpected key in state_dict: " .. name, 3)
      end
    end
  end
  if self._load_state_dict_post_hooks ~= nil then
    for _, hook in ipairs(self._load_state_dict_post_hooks) do hook(self) end
  end
  return self
end

return Module
