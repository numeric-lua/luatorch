--
-- torch.fuse
--
-- Trace a pure elementwise function and compile it to a single LuaJIT loop.
-- The generated kernel avoids intermediate tensors, which is where eager
-- PyTorch pays for chains like `(a * b + c):relu()`.
--
--   local fused = torch.fuse(function(a, b, c)
--     return (a * b + c):relu()
--   end)
--   local out = fused(a, b, c)
--
-- Supported operations: + - * / ^, unary -, relu, abs, neg, clamp, exp, log,
-- sqrt, tanh, sigmoid.  Tensor inputs must have dtype float32 or float64 and
-- broadcast with PyTorch's right-aligned rules; scalars may be mixed in.
--
-- If tracing fails, the original function is called eagerly (correct, slower).
-- If any input requires grad, the eager function is used so autograd works;
-- fused kernels are currently inference-only.  torch.fuse.train and
-- torch.fuse.reduce still require identical tensor shapes and fall back to
-- eager when they differ.  torch.fuse.reduce also takes
-- {dim = d, keepdim = b} to reduce one trailing dimension.
--
local ffi = require("ffi")
local bit = require("bit")
local libmod = require("torch.lib")
local lib = libmod.lib
local Tensor = require("torch.tensor")
local fusec = require("torch.fusec")

ffi.cdef[[
float expf(float); float logf(float); float sqrtf(float); float tanhf(float); float powf(float, float);
float sinf(float); float cosf(float); float tanf(float); float asinf(float); float acosf(float); float atanf(float);
float sinhf(float); float coshf(float); float floorf(float); float ceilf(float); float roundf(float);
float log1pf(float); float expm1f(float); float erff(float); float hypotf(float, float);
double exp(double); double log(double); double sqrt(double); double tanh(double); double pow(double, double);
double sin(double); double cos(double); double tan(double); double asin(double); double acos(double); double atan(double);
double sinh(double); double cosh(double); double floor(double); double ceil(double); double round(double);
double log1p(double); double expm1(double); double erf(double); double hypot(double, double);
]]

local unpack = table.unpack or unpack

local function callable(value)
  if type(value) == "function" then return true end
  if type(value) == "table" then
    local mt = getmetatable(value)
    return mt ~= nil and mt.__call ~= nil
  end
  return false
end

local function pack(...)
  return { n = select("#", ...), ... }
end
local function pack(...)
  return { n = select("#", ...), ... }
end

-- Symbolic expression nodes -------------------------------------------------

local Symbol = {}
Symbol.__index = Symbol
Symbol.__name = "FuseSymbol"

local function node(op, args)
  return setmetatable({ op = op, args = args }, Symbol)
end

local function input_node(index)
  return setmetatable({ op = "tensor_arg", arg = index }, Symbol)
end

local function scalar_node(index)
  return setmetatable({ op = "scalar_arg", arg = index }, Symbol)
end

local function is_symbol(value)
  return type(value) == "table" and getmetatable(value) == Symbol
end

-- Broadcasting --------------------------------------------------------------

local function broadcast_shape(left, right)
  local rank = math.max(#left, #right)
  local result = {}
  for dimension = 1, rank do
    local a = left[#left - rank + dimension]
    local b = right[#right - rank + dimension]
    if a == nil then a = 1 end
    if b == nil then b = 1 end
    if a == b then
      result[dimension] = a
    elseif a == 1 then
      result[dimension] = b
    elseif b == 1 then
      result[dimension] = a
    else
      return nil
    end
  end
  return result
end

local function contiguous_strides(sizes)
  local strides = {}
  local stride = 1
  for dimension = #sizes, 1, -1 do
    strides[dimension] = stride
    stride = stride * sizes[dimension]
  end
  return strides
end

local function broadcast_strides(sizes, output_shape)
  local rank = #output_shape
  local offset = rank - #sizes
  local input_strides = contiguous_strides(sizes)
  local strides = {}
  for dimension = 1, rank do
    local input_dimension = dimension - offset
    if input_dimension < 1 or sizes[input_dimension] == 1 then
      strides[dimension] = 0
    else
      strides[dimension] = input_strides[input_dimension]
    end
  end
  return strides
end

local function index_expression(strides, rank)
  local terms = {}
  for dimension = 1, rank do
    local stride = strides[dimension]
    if stride ~= 0 then
      if stride == 1 then
        terms[#terms + 1] = "i" .. dimension
      else
        terms[#terms + 1] = "i" .. dimension .. " * " .. stride
      end
    end
  end
  if #terms == 0 then
    return "0"
  end
  return table.concat(terms, " + ")
end

Symbol.__add = function(a, b) return node("add", { a, b }) end
Symbol.__sub = function(a, b) return node("sub", { a, b }) end
Symbol.__mul = function(a, b) return node("mul", { a, b }) end
Symbol.__div = function(a, b) return node("div", { a, b }) end
Symbol.__pow = function(a, b) return node("pow", { a, b }) end
Symbol.__unm = function(a) return node("neg", { a }) end

function Symbol:add(other) return self + other end
function Symbol:sub(other) return self - other end
function Symbol:mul(other) return self * other end
function Symbol:div(other) return self / other end
function Symbol:pow(other) return self ^ other end
function Symbol:neg() return node("neg", { self }) end
function Symbol:abs() return node("abs", { self }) end
function Symbol:relu() return node("relu", { self }) end
function Symbol:exp() return node("exp", { self }) end
function Symbol:log() return node("log", { self }) end
function Symbol:sqrt() return node("sqrt", { self }) end
function Symbol:tanh() return node("tanh", { self }) end
function Symbol:sigmoid() return node("sigmoid", { self }) end
function Symbol:clamp(low, high) return node("clamp", { self, low, high }) end
function Symbol:sin() return node("sin", { self }) end
function Symbol:cos() return node("cos", { self }) end
function Symbol:tan() return node("tan", { self }) end
function Symbol:asin() return node("asin", { self }) end
function Symbol:acos() return node("acos", { self }) end
function Symbol:atan() return node("atan", { self }) end
function Symbol:sinh() return node("sinh", { self }) end
function Symbol:cosh() return node("cosh", { self }) end
function Symbol:floor() return node("floor", { self }) end
function Symbol:ceil() return node("ceil", { self }) end
function Symbol:round() return node("round", { self }) end
function Symbol:log1p() return node("log1p", { self }) end
function Symbol:expm1() return node("expm1", { self }) end
function Symbol:erf() return node("erf", { self }) end
function Symbol:sign() return node("sign", { self }) end
function Symbol:square() return node("square", { self }) end
function Symbol:rsqrt() return node("rsqrt", { self }) end
function Symbol:maximum(other) return node("maximum", { self, other }) end
function Symbol:minimum(other) return node("minimum", { self, other }) end
function Symbol:hypot(other) return node("hypot", { self, other }) end

-- Code generation -----------------------------------------------------------

local math_functions = {
  [0] = { -- float32
    exp = "ffi.C.expf",
    log = "ffi.C.logf",
    sqrt = "ffi.C.sqrtf",
    tanh = "ffi.C.tanhf",
    pow = "ffi.C.powf",
    sin = "ffi.C.sinf",
    cos = "ffi.C.cosf",
    tan = "ffi.C.tanf",
    asin = "ffi.C.asinf",
    acos = "ffi.C.acosf",
    atan = "ffi.C.atanf",
    sinh = "ffi.C.sinhf",
    cosh = "ffi.C.coshf",
    floor = "ffi.C.floorf",
    ceil = "ffi.C.ceilf",
    round = "ffi.C.roundf",
    log1p = "ffi.C.log1pf",
    expm1 = "ffi.C.expm1f",
    erf = "ffi.C.erff",
    hypot = "ffi.C.hypotf",
    ctype = "float",
  },
  [1] = { -- float64
    exp = "ffi.C.exp",
    log = "ffi.C.log",
    sqrt = "ffi.C.sqrt",
    tanh = "ffi.C.tanh",
    pow = "ffi.C.pow",
    sin = "ffi.C.sin",
    cos = "ffi.C.cos",
    tan = "ffi.C.tan",
    asin = "ffi.C.asin",
    acos = "ffi.C.acos",
    atan = "ffi.C.atan",
    sinh = "ffi.C.sinh",
    cosh = "ffi.C.cosh",
    floor = "ffi.C.floor",
    ceil = "ffi.C.ceil",
    round = "ffi.C.round",
    log1p = "ffi.C.log1p",
    expm1 = "ffi.C.expm1",
    erf = "ffi.C.erf",
    hypot = "ffi.C.hypot",
    ctype = "double",
  },
}

local function format_number(value)
  if value ~= value then
    return "(0/0)"
  elseif value == math.huge then
    return "math.huge"
  elseif value == -math.huge then
    return "(-math.huge)"
  end
  return string.format("%.17g", value)
end

local function new_temporary(context, expression)
  context.counter = context.counter + 1
  local variable = "v" .. context.counter
  context.lines[#context.lines + 1] =
    string.format("local %s = %s", variable, expression)
  return variable
end

local function emit(node, context)
  if type(node) == "number" then
    return format_number(node)
  end
  if type(node) ~= "table" or getmetatable(node) ~= Symbol then
    error("fuse: invalid expression node", 0)
  end

  local memo = context.memo[node]
  if memo ~= nil then
    return memo
  end

  local op = node.op
  local value

  if op == "tensor_arg" then
    local index = "i"
    if context.tensor_indices ~= nil then
      index = context.tensor_indices[node.arg]
    end
    value = new_temporary(context,
      string.format("t%d[%s]", node.arg, index))
  elseif op == "scalar_arg" then
    value = "s" .. node.arg
  else
    local args = node.args
    local first = args and emit(args[1], context) or nil

    if op == "neg" then
      value = new_temporary(context, "(-" .. first .. ")")
    elseif op == "abs" then
      value = new_temporary(context, "math.abs(" .. first .. ")")
    elseif op == "relu" then
      -- Branchless: a conditional `and/or` defeats LuaJIT's JIT here and is
      -- several times slower than math.max for random data.
      value = new_temporary(context, "math.max(" .. first .. ", 0)")
    elseif op == "exp" then
      value = new_temporary(context, context.math.exp .. "(" .. first .. ")")
    elseif op == "log" then
      value = new_temporary(context, context.math.log .. "(" .. first .. ")")
    elseif op == "sqrt" then
      value = new_temporary(context, context.math.sqrt .. "(" .. first .. ")")
    elseif op == "tanh" then
      value = new_temporary(context, context.math.tanh .. "(" .. first .. ")")
    elseif op == "sigmoid" then
      value = new_temporary(context,
        "(1 / (1 + " .. context.math.exp .. "(-" .. first .. ")))")
    elseif op == "sin" or op == "cos" or op == "tan" or op == "asin" or
        op == "acos" or op == "atan" or op == "sinh" or op == "cosh" or
        op == "floor" or op == "ceil" or op == "round" or op == "log1p" or
        op == "expm1" or op == "erf" then
      value = new_temporary(context, context.math[op] .. "(" .. first .. ")")
    elseif op == "sign" then
      value = new_temporary(context,
        "(((" .. first .. " > 0) and 1 or ((" .. first ..
        " < 0) and -1 or 0)))")
    elseif op == "square" then
      value = new_temporary(context, "(" .. first .. " * " .. first .. ")")
    elseif op == "rsqrt" then
      value = new_temporary(context,
        "(1 / " .. context.math.sqrt .. "(" .. first .. "))")
    elseif op == "clamp" then
      local low = emit(args[2], context)
      local high = emit(args[3], context)
      value = new_temporary(context,
        "math.min(math.max(" .. first .. ", " .. low .. "), " .. high .. ")")
    elseif op == "add" or op == "sub" or op == "mul" or op == "div" then
      local second = emit(args[2], context)
      local symbol = ({ add = "+", sub = "-", mul = "*", div = "/" })[op]
      value = new_temporary(context,
        "(" .. first .. " " .. symbol .. " " .. second .. ")")
    elseif op == "maximum" then
      local second = emit(args[2], context)
      value = new_temporary(context,
        "((" .. first .. " >= " .. second .. ") and " .. first .. " or " .. second .. ")")
    elseif op == "minimum" then
      local second = emit(args[2], context)
      value = new_temporary(context,
        "((" .. first .. " <= " .. second .. ") and " .. first .. " or " .. second .. ")")
    elseif op == "hypot" then
      local second = emit(args[2], context)
      value = new_temporary(context,
        context.math.hypot .. "(" .. first .. ", " .. second .. ")")
    elseif op == "pow" then
      local exponent = args[2]
      if type(exponent) == "number" then
        if exponent == 2 then
          value = new_temporary(context, "(" .. first .. " * " .. first .. ")")
        elseif exponent == 3 then
          value = new_temporary(context,
            "(" .. first .. " * " .. first .. " * " .. first .. ")")
        elseif exponent == 0.5 then
          value = new_temporary(context, context.math.sqrt .. "(" .. first .. ")")
        elseif exponent == -1 then
          value = new_temporary(context, "(1 / " .. first .. ")")
        else
          value = new_temporary(context,
            context.math.pow .. "(" .. first .. ", " .. format_number(exponent) .. ")")
        end
      else
        local second = emit(exponent, context)
        value = new_temporary(context,
          context.math.pow .. "(" .. first .. ", " .. second .. ")")
      end
    else
      error("fuse: unsupported operation '" .. tostring(op) .. "'", 0)
    end
  end

  context.memo[node] = value
  return value
end

local function generate(expression, signature, dtype, layout)
  local math = math_functions[dtype]
  if math == nil then
    return nil, "unsupported dtype for fusion"
  end

  local context = {
    lines = {},
    counter = 0,
    memo = {},
    math = math,
  }
  if layout ~= nil then
    context.tensor_indices = {}
    for index, strides in pairs(layout.strides) do
      if layout.full[index] then
        -- The output counter already walks this tensor in-order.
        context.tensor_indices[index] = "o"
      else
        context.tensor_indices[index] = index_expression(strides, layout.rank)
      end
    end
  end

  local expressions
  if type(expression) == "table" and getmetatable(expression) ~= Symbol then
    expressions = expression
  else
    expressions = { expression }
  end
  local results = {}
  local ok, error_message = pcall(function()
    for index = 1, #expressions do
      results[index] = emit(expressions[index], context)
    end
  end)
  if not ok then
    return nil, error_message
  end

  local parameters = {}
  local prelude = { "local out = ffi.cast(\"" .. math.ctype .. "*\", out_ptr)" }
  for index = 1, #signature do
    parameters[index] = "p" .. index
    if signature:sub(index, index) == "T" then
      prelude[#prelude + 1] = string.format(
        "local t%d = ffi.cast(\"%s*\", p%d)", index, math.ctype, index)
    else
      prelude[#prelude + 1] = string.format("local s%d = p%d", index, index)
    end
  end

  local source_lines = {
    "local ffi = require(\"ffi\")",
    "return function(out_ptr, n, " .. table.concat(parameters, ", ") .. ")",
    "  " .. table.concat(prelude, "\n  "),
  }
  if layout == nil then
    source_lines[#source_lines + 1] = "  for i = 0, n - 1 do"
    source_lines[#source_lines + 1] = "    " .. table.concat(context.lines, "\n    ")
    for index = 1, #results do
      source_lines[#source_lines + 1] = string.format(
        "    out[i + %d * n] = %s", index - 1, results[index])
    end
    source_lines[#source_lines + 1] = "  end"
  else
    source_lines[#source_lines + 1] = "  local o = 0"
    local indents = {}
    local indent = "  "
    for dimension = 1, layout.rank do
      indents[dimension] = indent
      source_lines[#source_lines + 1] = string.format(
        "%sfor i%d = 0, %d - 1 do",
        indent, dimension, layout.output_shape[dimension])
      indent = indent .. "  "
    end
    for _, line in ipairs(context.lines) do
      source_lines[#source_lines + 1] = indent .. line
    end
    for index = 1, #results do
      source_lines[#source_lines + 1] = string.format(
        "%sout[o + %d * n] = %s", indent, index - 1, results[index])
    end
    source_lines[#source_lines + 1] = indent .. "o = o + 1"
    for dimension = layout.rank, 1, -1 do
      source_lines[#source_lines + 1] = indents[dimension] .. "end"
    end
  end
  source_lines[#source_lines + 1] = "end"

  return table.concat(source_lines, "\n")
end

-- Tracing -------------------------------------------------------------------

local function trace(function_value, args)
  local count = args.n
  local symbolic = {}
  for index = 1, count do
    local value = args[index]
    if Tensor.is_tensor(value) then
      symbolic[index] = input_node(index)
    elseif type(value) == "number" then
      symbolic[index] = scalar_node(index)
    else
      return nil, "unsupported argument type: " .. type(value)
    end
  end

  local output = pack(pcall(function_value, unpack(symbolic, 1, count)))
  if not output[1] then
    return nil, tostring(output[2])
  end
  local results = {}
  for index = 2, output.n do results[#results + 1] = output[index] end
  if #results == 0 then
    return nil, "fusion function did not return a tensor expression"
  end
  for index = 1, #results do
    if not is_symbol(results[index]) then
      return nil, "fusion function did not return a tensor expression"
    end
  end
  if #results == 1 then return results[1] end
  return results
end

-- Fused callable ------------------------------------------------------------

local Fused = {}
Fused.__index = Fused

function Fused.new(function_value, options)
  if not callable(function_value) then
    error("torch.fuse expects a function or callable module", 2)
  end
  if type(function_value) ~= "function" then
    local target = function_value
    function_value = function(...) return target(...) end
  end
  options = options or {}
  local backend = options.backend
  if backend == nil then
    backend = os.getenv("LUATORCH_FUSE_BACKEND") or "auto"
  end
  if backend ~= "auto" and backend ~= "c" and backend ~= "lua" then
    error("torch.fuse: backend must be 'auto', 'c' or 'lua'", 3)
  end
  return setmetatable({
    fn = function_value,
    backend = backend,
    traces = {},
    kernels = {},
    last_error = nil,
    last_c_error = nil,
    last_fallback = nil,
    fallbacks = 0,
    _fast_kernels = {},
    _fast_contiguous = {},
    _fast_pointers = {},
    _call_arguments = {},
  }, Fused)
end

-- Inference calls with equal-shaped tensor arguments are the hot path: the
-- flat kernel does not bake in the shape, so it can be reused across shapes.
-- Everything that must be allocated per call in the general path (signature
-- strings, shape tables, FFI pointer/scalar arrays) is cached on the object
-- here and rebuilt only when the call pattern or the shape actually changes.
function Fused:_execute_fast(args, count)
  local grad_enabled = lib.lt_is_grad_enabled() == 1
  local dtype = nil
  local first = nil
  local mask = 0
  local tensor_count, scalar_count = 0, 0

  for index = 1, count do
    local value = args[index]
    if Tensor.is_tensor(value) then
      local value_dtype = value:dtype_id()
      if dtype == nil then
        dtype = value_dtype
        first = value
      elseif value_dtype ~= dtype then
        return nil
      elseif lib.lt_shapes_equal(first.h, value.h) ~= 1 then
        -- Broadcast layouts need the generated stride-aware kernel.
        return nil
      end
      if grad_enabled and value:requires_grad() then
        return nil
      end
      mask = bit.bor(mask, bit.lshift(1, index - 1))
      tensor_count = tensor_count + 1
    elseif type(value) == "number" then
      scalar_count = scalar_count + 1
    else
      return nil
    end
  end

  if first == nil or (dtype ~= 0 and dtype ~= 1) then
    return nil
  end

  local rank = tonumber(lib.lt_dim(first.h))
  local scratch = self._shape_scratch
  if scratch == nil or self._shape_scratch_capacity < rank then
    local capacity = rank < 8 and 8 or rank
    scratch = ffi.new("int64_t[?]", capacity)
    self._shape_scratch = scratch
    self._shape_scratch_capacity = capacity
  end
  if lib.lt_sizes(first.h, scratch) ~= 0 then
    return nil
  end

  local shape = self._fast_shape
  local cached = self._fast_shape_cdata
  local changed = shape == nil or self._fast_rank ~= rank
  if not changed then
    for dimension = 0, rank - 1 do
      if scratch[dimension] ~= cached[dimension] then
        changed = true
        break
      end
    end
  end
  if changed then
    shape = {}
    local sizes = ffi.new("int64_t[?]", rank < 1 and 1 or rank)
    local elements = 1
    for dimension = 0, rank - 1 do
      local size = scratch[dimension]
      shape[dimension + 1] = tonumber(size)
      sizes[dimension] = size
      elements = elements * tonumber(size)
    end
    self._fast_shape = shape
    self._fast_shape_cdata = sizes
    self._fast_rank = rank
    self._fast_numel = elements
  end

  local output_count = 1
  local fast_key = mask * 64 + count * 2 + dtype
  local entry = self._fast_kernels[fast_key]
  local kernel = nil
  if entry ~= nil and self.kernels[entry.key] == entry.kernel then
    kernel = entry.kernel
    output_count = entry.output_count or 1
  end
  if kernel == nil then
    local parts = {}
    for index = 1, count do
      if bit.band(mask, bit.lshift(1, index - 1)) ~= 0 then
        parts[index] = "T"
      else
        parts[index] = "S"
      end
    end
    local signature = table.concat(parts)
    local expression = self.traces[signature]
    if expression == nil then
      local traced, error_message = trace(self.fn, args)
      if traced == nil then
        self.traces[signature] = false
        self.last_error = error_message
        return nil
      end
      expression = traced
      self.traces[signature] = expression
    elseif expression == false then
      return nil
    end
    output_count = 1
    if type(expression) == "table" and getmetatable(expression) ~= Symbol then
      output_count = #expression
    end
    local key = signature .. "|" .. dtype .. "|" .. output_count
    kernel = self.kernels[key]
    if kernel == nil then
      if self.backend ~= "lua" then
        local c_kernel, c_error = fusec.compile(expression, signature, dtype, nil)
        if c_kernel ~= nil then
          kernel = { kind = "c", fn = c_kernel }
        else
          self.last_c_error = c_error
        end
      end
      if kernel == nil then
        local source, error_message = generate(expression, signature, dtype, nil)
        if source == nil then
          self.traces[signature] = false
          self.last_error = error_message
          return nil
        end
        local chunk, load_error = loadstring(source, "=torch.fuse")
        if chunk == nil then
          self.traces[signature] = false
          self.last_error = load_error
          return nil
        end
        kernel = { kind = "lua", fn = chunk() }
        self.last_source = source
      end
      self.kernels[key] = kernel
    end
    self._fast_kernels[fast_key] = { key = key, kernel = kernel,
      output_count = output_count }
  end

  local output
  local output_shape_cdata = self._fast_shape_cdata
  if output_count > 1 then
    local multi_shape = ffi.new("int64_t[?]", rank + 1)
    multi_shape[0] = output_count
    for dimension = 0, rank - 1 do
      multi_shape[dimension + 1] = self._fast_shape_cdata[dimension]
    end
    output = Tensor._wrap(lib.lt_empty(rank + 1, multi_shape, dtype))
    output_shape_cdata = multi_shape
  else
    output = Tensor._wrap(lib.lt_empty(rank, self._fast_shape_cdata, dtype))
  end
  if output == nil then
    return nil
  end
  local elements = self._fast_numel
  if elements == 0 then
    if output_count == 1 then return output end
    local outputs = {}
    for index = 1, output_count do outputs[index] = output:select(1, index) end
    return unpack(outputs, 1, output_count)
  end

  local contiguous = self._fast_contiguous
  local pointers = self._fast_pointers
  local pointer_count = 0
  for index = 1, count do
    if bit.band(mask, bit.lshift(1, index - 1)) ~= 0 then
      local value = args[index]
      local copy = value:is_contiguous() and value or value:contiguous()
      local pointer = lib.lt_data_ptr(copy.h)
      if pointer == nil then
        for clear = 1, pointer_count do contiguous[clear] = nil end
        return nil
      end
      pointer_count = pointer_count + 1
      contiguous[pointer_count] = copy
      pointers[pointer_count] = pointer
    end
  end

  local output_pointer = lib.lt_data_ptr(output.h)
  if output_pointer == nil then
    for clear = 1, pointer_count do contiguous[clear] = nil end
    return nil
  end

  if kernel.kind == "c" then
    local pointer_array = self._pointer_scratch
    local pointer_capacity = tensor_count + 1
    if pointer_array == nil or
      self._pointer_scratch_capacity < pointer_capacity then
      pointer_array = ffi.new("const void*[?]", pointer_capacity + 8)
      self._pointer_scratch = pointer_array
      self._pointer_scratch_capacity = pointer_capacity + 8
    end
    local scalar_array = self._scalar_scratch
    local scalar_capacity = scalar_count < 1 and 1 or scalar_count
    if scalar_array == nil or
      self._scalar_scratch_capacity < scalar_capacity then
      scalar_array = ffi.new("double[?]", scalar_capacity)
      self._scalar_scratch = scalar_array
      self._scalar_scratch_capacity = scalar_capacity
    end
    local tensor_index, scalar_index = 0, 0
    for index = 1, count do
      if bit.band(mask, bit.lshift(1, index - 1)) ~= 0 then
        tensor_index = tensor_index + 1
        pointer_array[tensor_index - 1] = pointers[tensor_index]
      else
        scalar_array[scalar_index] = args[index]
        scalar_index = scalar_index + 1
      end
    end
    pointer_array[tensor_count] = output_pointer
    kernel.fn(pointer_array, scalar_array, elements, lib.lt_get_num_threads())
  else
    local call_arguments = self._call_arguments
    call_arguments[1] = output_pointer
    call_arguments[2] = elements
    local length = 2
    local tensor_index = 0
    for index = 1, count do
      length = length + 1
      if bit.band(mask, bit.lshift(1, index - 1)) ~= 0 then
        tensor_index = tensor_index + 1
        call_arguments[length] = pointers[tensor_index]
      else
        call_arguments[length] = args[index]
      end
    end
    kernel.fn(unpack(call_arguments, 1, length))
  end

  for clear = 1, pointer_count do contiguous[clear] = nil end
  if output_count > 1 then
    local outputs = {}
    for index = 1, output_count do outputs[index] = output:select(1, index) end
    return unpack(outputs, 1, output_count)
  end
  return output
end

function Fused:_execute(given_output, ...)
  local count = select("#", ...)
  local args = pack(...)
  if given_output ~= nil and not Tensor.is_tensor(given_output) then
    error("fused:into expects a Tensor output buffer", 3)
  end
  if given_output == nil and count > 0 and count <= 31 then
    local outputs = pack(self:_execute_fast(args, count))
    if outputs[1] ~= nil then
      return unpack(outputs, 1, outputs.n)
    end
  end
  return self:_execute_slow(given_output, args, count)
end

function Fused:_execute_slow(given_output, args, count)
  local function fallback()
    local results = pack(self.fn(unpack(args, 1, count)))
    if given_output ~= nil then
      if results.n ~= 1 or not Tensor.is_tensor(results[1]) then
        error("fused:into requires a function that returns one tensor", 3)
      end
      given_output:copy_(results[1])
      return given_output
    end
    return unpack(results, 1, results.n)
  end

  if given_output ~= nil and not Tensor.is_tensor(given_output) then
    error("fused:into expects a Tensor output buffer", 3)
  end

  local signature_parts = {}
  local dtype = nil
  local output_shape = nil
  local shapes = {}
  local requires_grad = false
  local grad_enabled = lib.lt_is_grad_enabled() == 1

  for index = 1, count do
    local value = args[index]
    if Tensor.is_tensor(value) then
      signature_parts[index] = "T"
      if grad_enabled and value:requires_grad() then
        requires_grad = true
      end
      local value_dtype = value:dtype_id()
      if dtype == nil then
        dtype = value_dtype
      elseif value_dtype ~= dtype then
        self.last_fallback = "inputs have different dtypes"
        return fallback()
      end
      local sizes = value:sizes()
      shapes[index] = sizes
      if output_shape == nil then
        output_shape = sizes
      else
        local merged = broadcast_shape(output_shape, sizes)
        if merged == nil then
          self.last_fallback = "inputs do not broadcast"
          return fallback()
        end
        output_shape = merged
      end
    elseif type(value) == "number" then
      signature_parts[index] = "S"
    else
      self.last_fallback = "unsupported argument type: " .. type(value)
      return fallback()
    end
  end

  if output_shape == nil or (dtype ~= 0 and dtype ~= 1) then
    self.last_fallback = "unsupported dtype for fusion"
    return fallback()
  end

  -- Equal shapes keep the original flat-index kernel byte-for-byte.  Any
  -- actual broadcast gets a layout with per-dimension logical strides.
  local all_equal = true
  for index = 1, count do
    local sizes = shapes[index]
    if sizes ~= nil then
      if #sizes ~= #output_shape then
        all_equal = false
      else
        for dimension = 1, #output_shape do
          if sizes[dimension] ~= output_shape[dimension] then
            all_equal = false
            break
          end
        end
      end
      if not all_equal then
        break
      end
    end
  end

  local layout = nil
  if not all_equal then
    local output_strides = contiguous_strides(output_shape)
    layout = {
      rank = #output_shape,
      output_shape = output_shape,
      output_strides = output_strides,
      strides = {},
      full = {},
    }
    for index = 1, count do
      local sizes = shapes[index]
      if sizes ~= nil then
        local strides = broadcast_strides(sizes, output_shape)
        layout.strides[index] = strides
        local full = #sizes == #output_shape
        if full then
          for dimension = 1, #output_shape do
            if strides[dimension] ~= output_strides[dimension] then
              full = false
              break
            end
          end
        end
        layout.full[index] = full
      end
    end
  end

  if given_output ~= nil then
    if given_output:dtype_id() ~= dtype then
      error("fused:into output dtype does not match the inputs", 3)
    end
    local output_sizes = given_output:sizes()
    if #output_sizes ~= #output_shape then
      error("fused:into output shape does not match the inputs", 3)
    end
    for dimension = 1, #output_shape do
      if output_sizes[dimension] ~= output_shape[dimension] then
        error("fused:into output shape does not match the inputs", 3)
      end
    end
    if not given_output:is_contiguous() then
      error("fused:into expects a contiguous output buffer", 3)
    end
    if given_output:requires_grad() then
      error("fused:into does not support output tensors requiring grad", 3)
    end
  end

  if requires_grad then
    -- Fused kernels are inference-only for now; eager keeps autograd intact.
    if given_output ~= nil then
      error("fused:into does not support autograd inputs", 3)
    end
    self.last_fallback = "inputs require grad; eager autograd path used"
    return fallback()
  end

  local signature = table.concat(signature_parts)
  local expression = self.traces[signature]
  if expression == nil then
    local traced, error_message = trace(self.fn, args)
    if traced == nil then
      self.traces[signature] = false
      self.last_error = error_message
      self.last_fallback = error_message
      return fallback()
    end
    expression = traced
    self.traces[signature] = expression
  elseif expression == false then
    self.last_fallback = "trace failed: " .. tostring(self.last_error)
    return fallback()
  end
  local output_count = 1
  if type(expression) == "table" and getmetatable(expression) ~= Symbol then
    output_count = #expression
  end

  local key = signature .. "|" .. dtype .. "|" .. output_count
  if layout ~= nil then
    -- Broadcast kernels bake the output shape and per-input strides into the
    -- generated source, so the in-memory key must carry the same pattern.
    local parts = {}
    for index = 1, count do
      local sizes = shapes[index]
      parts[index] = sizes == nil and "s" or table.concat(sizes, ",")
    end
    key = key .. "|" .. table.concat(parts, ";")
  end
  local kernel = self.kernels[key]
  if kernel == nil then
    if self.backend ~= "lua" then
      local c_kernel, c_error = fusec.compile(expression, signature, dtype, layout)
      if c_kernel ~= nil then
        kernel = { kind = "c", fn = c_kernel }
        self.kernels[key] = kernel
      else
        self.last_c_error = c_error
      end
    end
    if kernel == nil then
      local source, error_message = generate(expression, signature, dtype, layout)
      if source == nil then
        self.traces[signature] = false
        self.last_error = error_message
        self.last_fallback = error_message
        return fallback()
      end
      local chunk, load_error = loadstring(source, "=torch.fuse")
      if chunk == nil then
        self.traces[signature] = false
        self.last_error = load_error
        return fallback()
      end
      kernel = { kind = "lua", fn = chunk() }
      self.last_source = source
      self.kernels[key] = kernel
    end
  end

  if given_output ~= nil and output_count > 1 then
    error("fused:into requires a single-output function", 3)
  end
  local output = given_output
  if output == nil then
    if output_count > 1 then
      local shape = { output_count }
      for dimension = 1, #output_shape do
        shape[#shape + 1] = output_shape[dimension]
      end
      output = Tensor._create("empty", shape, { dtype = dtype })
    else
      output = Tensor._create("empty", output_shape, { dtype = dtype })
    end
  end
  local elements = 1
  for dimension = 1, #output_shape do
    elements = elements * output_shape[dimension]
  end
  if elements == 0 then
    if output_count > 1 then
      local outputs = {}
      for index = 1, output_count do outputs[index] = output:select(1, index) end
      return unpack(outputs, 1, output_count)
    end
    return output
  end

  local contiguous = {}
  local pointers = {}
  for index = 1, count do
    if signature_parts[index] == "T" then
      -- Avoid a fresh wrapper when the input is already contiguous; the
      -- allocation shows up as GC pressure in tight fused loops.
      local value = args[index]
      local copy = value:is_contiguous() and value or value:contiguous()
      contiguous[index] = copy
      local pointer = lib.lt_data_ptr(copy.h)
      if pointer == nil then
        return fallback()
      end
      pointers[index] = pointer
    end
  end

  local output_pointer = lib.lt_data_ptr(output.h)
  if output_pointer == nil then
    return fallback()
  end

  if kernel.kind == "c" then
    local tensor_count, scalar_count = 0, 0
    for index = 1, count do
      if signature_parts[index] == "T" then
        tensor_count = tensor_count + 1
      else
        scalar_count = scalar_count + 1
      end
    end

    local pointer_array = ffi.new("const void*[?]", tensor_count + 1)
    local scalar_array = ffi.new("double[?]", math.max(scalar_count, 1))
    local tensor_index, scalar_index = 0, 0
    for index = 1, count do
      if signature_parts[index] == "T" then
        pointer_array[tensor_index] = pointers[index]
        tensor_index = tensor_index + 1
      else
        scalar_array[scalar_index] = args[index]
        scalar_index = scalar_index + 1
      end
    end
    pointer_array[tensor_index] = output_pointer
    kernel.fn(pointer_array, scalar_array, elements,
      lib.lt_get_num_threads())
  else
    local call_arguments = { output_pointer, elements }
    for index = 1, count do
      if signature_parts[index] == "T" then
        call_arguments[#call_arguments + 1] = pointers[index]
      else
        call_arguments[#call_arguments + 1] = args[index]
      end
    end
    kernel.fn(unpack(call_arguments, 1, #call_arguments))
  end
  if output_count > 1 then
    local outputs = {}
    for index = 1, output_count do outputs[index] = output:select(1, index) end
    return unpack(outputs, 1, output_count)
  end
  return output
end

function Fused:diagnostics()
  return {
    last_error = self.last_error,
    last_c_error = self.last_c_error,
    last_fallback = self.last_fallback,
    traced = self.traces,
  }
end

function Fused:run(...)
  return self:_execute(nil, ...)
end

-- Write into a caller-provided contiguous buffer to avoid allocating a new
-- output tensor (and waiting for LuaJIT's GC to reclaim the previous one).
function Fused:into(output, ...)
  return self:_execute(output, ...)
end

Fused.__call = function(self, ...)
  return self:run(...)
end

Fused.__tostring = function(self)
  local compiled = 0
  for _ in pairs(self.kernels) do
    compiled = compiled + 1
  end
  return string.format("Fused(%d kernels)", compiled)
end

-- Fused reductions ----------------------------------------------------------

local FusedReduce = {}
FusedReduce.__index = FusedReduce

local function resolve_reduce_dim(dim, rank)
  local resolved = dim < 0 and dim + rank + 1 or dim
  if resolved < 1 or resolved > rank then
    error(string.format(
      "torch.fuse.reduce: dimension %d out of range for tensor with %d dims",
      dim, rank), 3)
  end
  return resolved
end

function FusedReduce.new(function_value, reduction, options)
  if type(function_value) ~= "function" then
    error("torch.fuse.reduce expects a function", 2)
  end
  if reduction ~= "sum" and reduction ~= "mean" and
    reduction ~= "logsumexp" then
    error("torch.fuse.reduce expects 'sum', 'mean' or 'logsumexp'", 2)
  end
  if options ~= nil and type(options) ~= "table" then
    error("torch.fuse.reduce options must be a table", 2)
  end
  options = options or {}
  if options.dim ~= nil then
    if type(options.dim) ~= "number" or options.dim ~= math.floor(options.dim) then
      error("torch.fuse.reduce dim must be an integer", 2)
    end
    if options.dim == 0 then
      error("torch.fuse.reduce dim is 1-based; dimension 0 is invalid", 2)
    end
  end
  if options.keepdim ~= nil and type(options.keepdim) ~= "boolean" then
    error("torch.fuse.reduce keepdim must be a boolean", 2)
  end
  return setmetatable({
    fn = function_value,
    reduction = reduction,
    options = options,
    traces = {},
    kernels = {},
    train_kernels = {},
    last_error = nil,
  }, FusedReduce)
end

function FusedReduce:run(...)
  local count = select("#", ...)
  local args = pack(...)
  local reduction = self.reduction
  local dim = self.options.dim
  -- keepdim only means something alongside a dimension, matching eager
  -- tl.sum(x, nil, true), which ignores it.
  local keepdim = dim ~= nil and self.options.keepdim == true

  local function fallback()
    local result = self.fn(unpack(args, 1, count))
    if reduction == "mean" then
      return result:mean(dim, keepdim)
    elseif reduction == "logsumexp" then
      return result:logsumexp(dim, keepdim)
    end
    return result:sum(dim, keepdim)
  end

  local signature_parts = {}
  local dtype = nil
  local shape = nil
  local shape_source = nil
  local tensor_count, scalar_count = 0, 0
  local needs_grad = false

  for index = 1, count do
    local value = args[index]
    if Tensor.is_tensor(value) then
      if value:requires_grad() then
        needs_grad = true
      end
      signature_parts[index] = "T"
      tensor_count = tensor_count + 1
      local value_dtype = value:dtype_id()
      if dtype == nil then
        dtype = value_dtype
        shape = value:sizes()
        shape_source = value
      elseif value_dtype ~= dtype then
        return fallback()
      elseif lib.lt_shapes_equal(shape_source.h, value.h) ~= 1 then
        return fallback()
      end
    elseif type(value) == "number" then
      signature_parts[index] = "S"
      scalar_count = scalar_count + 1
    else
      return fallback()
    end
  end

  if shape == nil or tensor_count == 0 or (dtype ~= 0 and dtype ~= 1) then
    return fallback()
  end

  local reduce_dim = nil
  local reduction_layout = nil
  local output_shape = {}
  if dim ~= nil then
    reduce_dim = resolve_reduce_dim(dim, #shape)
    -- Only a contiguous suffix can be reduced without materialising an
    -- index map: the reduced span must be the innermost flat run of elements.
    if reduce_dim ~= #shape then
      return fallback()
    end
    for index = 1, count do
      if Tensor.is_tensor(args[index]) and not args[index]:is_contiguous() then
        return fallback()
      end
    end
    local span = shape[#shape]
    if span == 0 then
      -- Eager mean of an empty span is NaN; keep those edge semantics.
      return fallback()
    end
    local outer = 1
    for dimension = 1, #shape - 1 do
      outer = outer * shape[dimension]
    end
    for dimension = 1, #shape - 1 do
      output_shape[#output_shape + 1] = shape[dimension]
    end
    if keepdim then
      output_shape[#output_shape + 1] = 1
    end
    reduction_layout = { span = span, outer = outer, dim = reduce_dim }
  end

  -- The reduction autograd bridge returns a 0-d loss; dim reductions (keepdim
  -- implies dim) go through eager autograd instead.
  if needs_grad and reduce_dim ~= nil then
    return fallback()
  end

  local signature = table.concat(signature_parts)
  local expression = self.traces[signature]
  if expression == nil then
    local traced, error_message = trace(self.fn, args)
    if traced == nil then
      self.traces[signature] = false
      self.last_error = error_message
      return fallback()
    end
    expression = traced
    self.traces[signature] = expression
  elseif expression == false then
    return fallback()
  end

  local key = signature .. "|" .. dtype
  if reduction_layout ~= nil then
    -- Dim kernels bake the reduction span into the generated C, so unlike a
    -- whole-tensor kernel the same traced signature needs a layout-specific
    -- cache entry.
    key = key .. string.format("|dim:%d:%d",
      reduction_layout.span, reduction_layout.outer)
  end

  if needs_grad then
    local train_kernel = self.train_kernels[key]
    if train_kernel == nil then
      local compiled, error_message = fusec.compile_reduce_train(
        expression, signature, dtype, reduction)
      if compiled == nil then
        self.traces[signature] = false
        self.last_error = error_message
        return fallback()
      end
      train_kernel = compiled
      self.train_kernels[key] = train_kernel
    end

    local input_array = ffi.new("lt_tensor*[?]", tensor_count)
    local scalars = ffi.new("double[?]", math.max(scalar_count, 1))
    local tensor_index, scalar_index = 0, 0
    for index = 1, count do
      if signature_parts[index] == "T" then
        input_array[tensor_index] = args[index].h
        tensor_index = tensor_index + 1
      else
        scalars[scalar_index] = args[index]
        scalar_index = scalar_index + 1
      end
    end

    local pointer = lib.lt_fused_reduce_apply(
      input_array, tensor_count,
      ffi.cast("void*", train_kernel.forward),
      ffi.cast("void*", train_kernel.backward),
      scalar_count > 0 and scalars or nil,
      scalar_count)
    if pointer == nil then
      self.last_error = ffi.string(lib.lt_last_error())
      return fallback()
    end
    return Tensor._wrap(pointer)
  end

  local kernel = self.kernels[key]
  if kernel == nil then
    local compiled, error_message = fusec.compile_reduce(
      expression, signature, dtype, reduction, reduction_layout)
    if compiled == nil then
      self.traces[signature] = false
      self.last_error = error_message
      return fallback()
    end
    kernel = compiled
    self.kernels[key] = kernel
  end

  local output = Tensor._create("empty", output_shape, { dtype = dtype })
  if output:numel() == 0 then
    return output
  end
  local pointers = ffi.new("const void*[?]", tensor_count + 1)
  local scalars = ffi.new("double[?]", math.max(scalar_count, 1))
  local contiguous_inputs = {}
  local tensor_index, scalar_index = 0, 0
  for index = 1, count do
    if signature_parts[index] == "T" then
      local contiguous = args[index]:contiguous()
      contiguous_inputs[index] = contiguous
      pointers[tensor_index] = lib.lt_data_ptr(contiguous.h)
      tensor_index = tensor_index + 1
    else
      scalars[scalar_index] = args[index]
      scalar_index = scalar_index + 1
    end
  end
  pointers[tensor_count] = lib.lt_data_ptr(output.h)

  local elements = 0
  for index = 1, count do
    if signature_parts[index] == "T" then
      elements = args[index]:numel()
      break
    end
  end

  kernel(pointers, scalars, elements, lib.lt_get_num_threads())
  return output
end

FusedReduce.__call = function(self, ...)
  return self:run(...)
end

FusedReduce.__tostring = function(self)
  return string.format("FusedReduce(%s)", self.reduction)
end

-- Fused forward + backward through the C++ autograd bridge -----------------

local FusedTrain = {}
FusedTrain.__index = FusedTrain

function FusedTrain.new(function_value, options)
  if not callable(function_value) then
    error("torch.fuse.train expects a function or callable module", 2)
  end
  if type(function_value) ~= "function" then
    local target = function_value
    function_value = function(...) return target(...) end
  end
  options = options or {}
  if options.differentiable ~= nil and
      type(options.differentiable) ~= "boolean" then
    error("fuse.train differentiable must be a boolean", 3)
  end
  return setmetatable({
    fn = function_value,
    differentiable = options.differentiable == true,
    traces = {},
    kernels = {},
    last_error = nil,
  }, FusedTrain)
end

function FusedTrain:run(...)
  local count = select("#", ...)
  local args = pack(...)
  if self.differentiable then
    return self.fn(unpack(args, 1, count))
  end

  local function fallback()
    return self.fn(unpack(args, 1, count))
  end

  local signature_parts = {}
  local dtype = nil
  local shape = nil
  local shape_source = nil
  local tensor_count, scalar_count = 0, 0

  for index = 1, count do
    local value = args[index]
    if Tensor.is_tensor(value) then
      signature_parts[index] = "T"
      tensor_count = tensor_count + 1
      local value_dtype = value:dtype_id()
      if dtype == nil then
        dtype = value_dtype
        shape = value:sizes()
        shape_source = value
      elseif value_dtype ~= dtype then
        return fallback()
      elseif lib.lt_shapes_equal(shape_source.h, value.h) ~= 1 then
        return fallback()
      end
    elseif type(value) == "number" then
      signature_parts[index] = "S"
      scalar_count = scalar_count + 1
    else
      return fallback()
    end
  end

  if shape == nil or tensor_count == 0 or tensor_count > 8 or
    (dtype ~= 0 and dtype ~= 1) then
    return fallback()
  end

  local signature = table.concat(signature_parts)
  local expression = self.traces[signature]
  if expression == nil then
    local traced, error_message = trace(self.fn, args)
    if traced == nil then
      self.traces[signature] = false
      self.last_error = error_message
      return fallback()
    end
    expression = traced
    self.traces[signature] = expression
  elseif expression == false then
    return fallback()
  end

  local key = signature .. "|" .. dtype
  local kernel = self.kernels[key]
  if kernel == nil then
    local compiled, error_message = fusec.compile_train(
      expression, signature, dtype)
    if compiled == nil then
      self.traces[signature] = false
      self.last_error = error_message
      return fallback()
    end
    kernel = compiled
    self.kernels[key] = kernel
  end

  local input_array = ffi.new("lt_tensor*[?]", tensor_count)
  local scalars = ffi.new("double[?]", math.max(scalar_count, 1))
  local tensor_index, scalar_index = 0, 0
  for index = 1, count do
    if signature_parts[index] == "T" then
      input_array[tensor_index] = args[index].h
      tensor_index = tensor_index + 1
    else
      scalars[scalar_index] = args[index]
      scalar_index = scalar_index + 1
    end
  end

  local pointer = lib.lt_fused_apply(
    input_array, tensor_count,
    ffi.cast("void*", kernel.forward),
    ffi.cast("void*", kernel.backward),
    scalar_count > 0 and scalars or nil,
    scalar_count)
  if pointer == nil then
    self.last_error = ffi.string(lib.lt_last_error())
    return fallback()
  end
  return Tensor._wrap(pointer)
end

FusedTrain.__call = function(self, ...)
  return self:run(...)
end

FusedTrain.__tostring = function(self)
  local compiled = 0
  for _ in pairs(self.kernels) do
    compiled = compiled + 1
  end
  return string.format("FusedTrain(%d kernels)", compiled)
end

local function fuse(function_value, options)
  return Fused.new(function_value, options)
end

local fuse_module = setmetatable({}, {
  __call = function(_, function_value, options)
    return fuse(function_value, options)
  end,
})
fuse_module.train = function(function_value, options)
  return FusedTrain.new(function_value, options)
end
fuse_module.reduce = function(function_value, reduction, options)
  return FusedReduce.new(function_value, reduction, options)
end

-- Linear/conv epilogues.  The matrix multiply or convolution stays on ATen's
-- optimized path; bias addition and the activation are compiled into one fused
-- kernel over the result.  This removes the intermediate bias/activation
-- tensors without pretending to fuse the BLAS kernel itself.
local function epilogue_for(activation, options)
  if activation == nil then
    return function(value) return value end
  end
  if type(activation) ~= "function" then
    error("fused epilogue activation must be a function", 3)
  end
  return fuse(activation, options)
end

fuse_module.linear = function(activation, options)
  local torch = require("torch")
  local epilogue = epilogue_for(activation, options)
  return function(input, weight, bias)
    if not Tensor.is_tensor(input) or not Tensor.is_tensor(weight) then
      error("fused.linear expects input and weight tensors", 3)
    end
    local value
    if bias ~= nil then
      value = torch.addmm(bias, input, weight:t())
    else
      value = torch.mm(input, weight:t())
    end
    return epilogue(value)
  end
end

fuse_module.conv2d = function(activation, options)
  local torch = require("torch")
  local epilogue = epilogue_for(activation, options)
  return function(input, weight, bias, stride, padding, dilation, groups)
    local functional = require("torch.nn.functional")
    local value = functional.conv2d(input, weight, bias, stride, padding,
      dilation, groups)
    return epilogue(value)
  end
end

return fuse_module
