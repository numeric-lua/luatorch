--
-- luatorch / init.lua
--
-- Public entry point.  Mirrors the ergonomics of both PyTorch and Torch7:
--
--   local torch = require("torch")
--   local x = torch.randn(2, 3)
--   local y = x:matmul(torch.ones(3, 4))
--   print(y)
--
-- Functional utilities come from luafun (fun.lua) instead of Moses:
--
--   local fun = require("fun")          -- or torch.fun
--   fun.iter({1, 2, 3}):map(function(x) return x * x end):totable()
--
local libmod = require("torch.lib")
local ffi = libmod.ffi
local lib = libmod.lib
local Tensor = require("torch.tensor")
local fuse = require("torch.fuse")
local fun = require("fun")

local torch = {}

torch.VERSION = "0.139.0"
torch.version = libmod.version
local major, minor, patch = tostring(libmod.version):match("^(%d+)%.(%d+)%.(%d+)")
torch.version_info = {
  major = tonumber(major) or 0,
  minor = tonumber(minor) or 0,
  patch = tonumber(patch) or 0,
}
torch.abi_version = "1"

function torch.get_abi_version()
  return torch.abi_version
end

function torch.check_abi()
  local native = lib.lt_abi_version()
  if tostring(native) ~= tostring(torch.abi_version) then
    error(string.format("ABI mismatch: Lua %s, shim %s",
      tostring(torch.abi_version), tostring(native)), 2)
  end
  return true
end

function torch.build_info()
  return {
    backend = "libtorch/ATen",
    version = libmod.version,
    abi = torch.abi_version,
    cuda = false,
    mkl = true,
    openmp = true,
    cpu_capability = torch.get_cpu_capability(),
    mkl_version = ffi.string(lib.lt_get_mkl_version()),
    mkldnn_version = ffi.string(lib.lt_get_mkldnn_version()),
    openmp_version = ffi.string(lib.lt_get_openmp_version()),
    cxx_flags = ffi.string(lib.lt_get_cxx_flags()),
  }
end
torch.__version = libmod.version
torch.Tensor = Tensor
torch.is_tensor = Tensor.is_tensor
torch.from_blob = Tensor.from_blob
torch.profiler = require("torch.profiler")
torch.fuse = fuse
torch.fuse_train = fuse.train
torch.fuse_reduce = fuse.reduce
torch.ALL_DIMS = Tensor.ALL_DIMS
torch.amp = require("torch.amp")
torch.metrics = require("torch.metrics")
torch.signal = require("torch.signal")
torch.distributions = require("torch.distributions")
torch.stft = torch.signal.stft
torch.istft = torch.signal.istft
torch.spectrogram = torch.signal.spectrogram
torch.mel_spectrogram = torch.signal.mel_spectrogram
torch.resample = torch.signal.resample
torch.griffin_lim = torch.signal.griffin_lim
torch.fun = fun
torch.luafun = fun

-- dtype ids (also accepted as strings everywhere) ---------------------------
torch.float32 = 0
torch.float = 0
torch.float64 = 1
torch.double = 1
torch.int64 = 2
torch.long = 2
torch.int32 = 3
torch.int = 3
torch.int16 = 4
torch.short = 4
torch.int8 = 5
torch.char = 5
torch.uint8 = 6
torch.byte = 6
torch.bool = 7
torch.boolean = 7
torch.float16 = 8
torch.half = 8
torch.complex64 = 9
torch.cfloat = 9
torch.complex128 = 10
torch.cdouble = 10

local default_dtype = 0

-- dtype promotion ------------------------------------------------------------
-- Category 0 is bool, 1 is integer, and 2 is floating point. Unsigned uint8
-- only widens to int16 when combined with a signed 8-bit type.

local dtype_promotion = {
  [7] = { category = 0, bits = 0 },
  [6] = { category = 1, bits = 8, unsigned = true },
  [5] = { category = 1, bits = 8 },
  [4] = { category = 1, bits = 16 },
  [3] = { category = 1, bits = 32 },
  [2] = { category = 1, bits = 64 },
  [8] = { category = 2, bits = 16 },
  [0] = { category = 2, bits = 32 },
  [1] = { category = 2, bits = 64 },
  [9] = { category = 3, bits = 32 },
  [10] = { category = 3, bits = 64 },
}

local integer_by_bits = { [8] = 5, [16] = 4, [32] = 3, [64] = 2 }
local float_by_bits = { [16] = 8, [32] = 0, [64] = 1 }

local function promote_dtype_ids(first, second)
  if first == second then
    return first
  end
  local a, b = dtype_promotion[first], dtype_promotion[second]
  if a.category == 3 or b.category == 3 then
    local complex = a.category == 3 and a or b
    local other = a.category == 3 and b or a
    if complex.bits == 64 or (other.category == 2 and other.bits == 64) then
      return 10
    end
    return 9
  end
  if a.category ~= b.category then
    if a.category > b.category then
      return first
    end
    return second
  end
  if a.category == 0 then
    return first
  elseif a.category == 2 then
    return float_by_bits[math.max(a.bits, b.bits)]
  end
  if a.unsigned and b.unsigned then
    return 6
  end
  if a.unsigned or b.unsigned then
    local signed = a.unsigned and b or a
    if signed.bits <= 8 then
      return 4
    end
    return integer_by_bits[math.max(16, signed.bits)]
  end
  return integer_by_bits[math.max(a.bits, b.bits)]
end

local function resolve_dtype_argument(value, name)
  local resolved = Tensor.resolve_dtype(value)
  if resolved == nil then
    error(name .. " expects a dtype id, name, or alias", 3)
  end
  return resolved
end

function torch.promote_types(first, second)
  return promote_dtype_ids(
    resolve_dtype_argument(first, "promote_types"),
    resolve_dtype_argument(second, "promote_types"))
end

function torch.result_type(first, second)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) then
    error("result_type expects two tensors", 2)
  end
  return promote_dtype_ids(first:dtype_id(), second:dtype_id())
end

local function with_default(opts)
  opts = opts or {}
  if opts.dtype ~= nil then
    return opts
  end
  local copy = {}
  for key, value in pairs(opts) do
    copy[key] = value
  end
  copy.dtype = default_dtype
  return copy
end

-- creation ------------------------------------------------------------------

function torch.tensor(value, opts)
  opts = opts or {}
  if Tensor.is_tensor(value) then
    return value:clone()
  end
  if type(value) == "table" then
    return Tensor.from_table(value, opts)
  end
  if type(value) == "number" or type(value) == "boolean" then
    return Tensor.from_scalar(value, opts)
  end
  error("torch.tensor expects a table, number, boolean or Tensor", 2)
end

-- PyTorch's `as_tensor` shares storage with a tensor input, so it returns one
-- unchanged (note torch.tensor above clones instead).
function torch.as_tensor(value, opts)
  if Tensor.is_tensor(value) then
    return value
  end
  local ok, result = pcall(torch.tensor, value, opts)
  if not ok then
    error("torch.as_tensor expects a table, number, boolean or Tensor", 2)
  end
  return result
end

local function size_creator(kind)
  return function(...)
    local shape, opts = Tensor._parse_shape_opts(...)
    return Tensor._create(kind, shape, with_default(opts))
  end
end

torch.zeros = size_creator("zeros")
torch.ones = size_creator("ones")
torch.empty = size_creator("empty")
torch.rand = size_creator("rand")
torch.randn = size_creator("randn")

function torch.full(...)
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local value = table.remove(args)
  if type(value) ~= "number" then
    error("torch.full expects a numeric fill value", 2)
  end
  local shape
  if #args == 1 and type(args[1]) == "table" then
    shape = args[1]
  else
    shape = args
  end
  if #shape == 0 then
    error("torch.full expects a tensor shape", 2)
  end
  return Tensor._create("full", shape, with_default(opts), value)
end

function torch.eye(n, m, opts)
  if type(m) == "table" then
    opts = m
    m = n
  end
  m = m or n
  if type(n) ~= "number" or n < 0 or n % 1 ~= 0 or
      type(m) ~= "number" or m < 0 or m % 1 ~= 0 then
    error("torch.eye expects non-negative integer sizes", 2)
  end
  opts = with_default(opts)
  return Tensor._wrap(lib.lt_eye(n, m, Tensor.resolve_dtype(opts.dtype)))
end

function torch.arange(...)
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  if #args < 1 or #args > 3 then
    error("torch.arange expects start, stop[, step]", 2)
  end
  local start, stop, step
  if #args == 1 then
    start, stop, step = 0, args[1], 1
  elseif #args == 2 then
    start, stop, step = args[1], args[2], 1
  else
    start, stop, step = args[1], args[2], args[3]
  end
  local dtype = opts.dtype
  if dtype == nil then
    dtype = (start % 1 == 0 and stop % 1 == 0 and step % 1 == 0) and 2 or 0
  end
  return Tensor._wrap(lib.lt_arange(start, stop, step, Tensor.resolve_dtype(dtype)))
end

function torch.linspace(start, stop, steps, opts)
  steps = steps or 100
  opts = with_default(opts)
  return Tensor._wrap(lib.lt_linspace(start, stop, steps, Tensor.resolve_dtype(opts.dtype)))
end

function torch.logspace(start, stop, steps, base, opts)
  steps = steps or 100
  if type(base) == "table" then
    opts = base
    base = 10
  end
  base = base or 10
  if type(base) ~= "number" or base ~= base or base <= 0 or
      base == math.huge then
    error("logspace base must be a positive finite number", 2)
  end
  opts = with_default(opts)
  local dtype = Tensor.resolve_dtype(opts.dtype)
  if dtype ~= torch.float16 and dtype ~= torch.float32 and
      dtype ~= torch.float64 then
    error("logspace supports floating dtypes", 2)
  end
  local exponents = torch.linspace(start, stop, steps, { dtype = dtype })
  return exponents:mul(math.log(base)):exp()
end

function torch.randperm(n, opts)
  opts = with_default(opts)
  return Tensor._wrap(lib.lt_randperm(n, Tensor.resolve_dtype(opts.dtype)))
end

function torch.randint(...)
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local low, high
  if type(args[1]) == "number" and type(args[2]) == "number" then
    low = table.remove(args, 1)
    high = table.remove(args, 1)
  elseif type(args[1]) == "number" and type(args[2]) == "table" then
    low = 0
    high = table.remove(args, 1)
  else
    error("randint expects low/high bounds and a shape", 2)
  end
  if type(low) ~= "number" or low % 1 ~= 0 or
      type(high) ~= "number" or high % 1 ~= 0 then
    error("randint bounds must be integers", 2)
  end
  if high <= low then
    error("randint requires high > low", 2)
  end
  local shape
  if #args == 1 and type(args[1]) == "table" then
    shape = args[1]
  else
    shape = args
  end
  if #shape == 0 then
    error("randint expects a tensor shape", 2)
  end
  for i = 1, #shape do
    local value = shape[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error("randint shape must contain non-negative integers", 2)
    end
  end
  local dtype = Tensor.resolve_dtype(opts.dtype or torch.int64)
  local sample_dtype = torch.float64
  if dtype == torch.float16 or dtype == torch.float32 or
      dtype == torch.float64 then
    sample_dtype = dtype
  end
  local values = torch.rand(shape, { dtype = sample_dtype })
  values = values:mul(high - low):floor():add(low)
  return values:to(dtype)
end

-- random distributions -------------------------------------------------------

local function distribution_shape(args, name)
  local shape
  if #args == 1 and type(args[1]) == "table" then
    shape = args[1]
  else
    shape = args
  end
  if #shape == 0 then
    error(name .. " expects a tensor shape", 2)
  end
  for i = 1, #shape do
    local value = shape[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error(name .. " shape must contain non-negative integers", 2)
    end
  end
  return shape
end

local function distribution_dtype(opts, name)
  opts = with_default(opts)
  local dtype = Tensor.resolve_dtype(opts.dtype)
  if dtype ~= torch.float16 and dtype ~= torch.float32 and
      dtype ~= torch.float64 then
    error(name .. " supports floating dtypes", 2)
  end
  return dtype
end

local function unit_samples(shape)
  return torch.rand(shape, { dtype = torch.float64 })
end

function torch.bernoulli(probability, ...)
  if type(probability) ~= "number" or probability ~= probability or
      probability < 0 or probability > 1 then
    error("bernoulli probability must be in [0, 1]", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "bernoulli")
  local dtype = distribution_dtype(opts, "bernoulli")
  return unit_samples(shape):lt(probability):to(dtype)
end

function torch.exponential(rate, ...)
  if type(rate) ~= "number" or rate ~= rate or rate <= 0 or
      rate == math.huge then
    error("exponential rate must be positive and finite", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "exponential")
  local dtype = distribution_dtype(opts, "exponential")
  local values = unit_samples(shape)
  values = values:neg():add(1):log():div(-rate)
  return values:to(dtype)
end

function torch.geometric(probability, ...)
  if type(probability) ~= "number" or probability ~= probability or
      probability <= 0 or probability > 1 then
    error("geometric probability must be in (0, 1]", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "geometric")
  local dtype = distribution_dtype(opts, "geometric")
  if probability == 1 then
    return torch.zeros(shape, { dtype = dtype })
  end
  local values = unit_samples(shape)
  values = values:neg():add(1):log():div(math.log(1 - probability))
  values = values:floor():clamp_min(0)
  return values:to(dtype)
end

function torch.cauchy(median, scale, ...)
  if type(median) ~= "number" or median ~= median or
      median == math.huge or median == -math.huge then
    error("cauchy median must be finite", 2)
  end
  if type(scale) ~= "number" or scale ~= scale or scale <= 0 or
      scale == math.huge then
    error("cauchy scale must be positive and finite", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "cauchy")
  local dtype = distribution_dtype(opts, "cauchy")
  local values = unit_samples(shape):sub(0.5):mul(math.pi):tan()
  values = values:mul(scale):add(median)
  return values:to(dtype)
end

function torch.log_normal(mean, std, ...)
  if type(mean) ~= "number" or mean ~= mean or mean == math.huge or
      mean == -math.huge then
    error("log_normal mean must be finite", 2)
  end
  if type(std) ~= "number" or std ~= std or std < 0 or std == math.huge then
    error("log_normal std must be non-negative and finite", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "log_normal")
  local dtype = distribution_dtype(opts, "log_normal")
  local normal = torch.randn(shape, { dtype = torch.float64 })
  return normal:mul(std):add(mean):exp():to(dtype)
end

function torch.normal(mean, std, ...)
  if type(mean) ~= "number" or mean ~= mean or mean == math.huge or
      mean == -math.huge then
    error("normal mean must be finite", 2)
  end
  if type(std) ~= "number" or std ~= std or std < 0 or std == math.huge then
    error("normal std must be non-negative and finite", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "normal")
  local dtype = distribution_dtype(opts, "normal")
  local samples = torch.randn(shape, { dtype = torch.float64 })
  return samples:mul(std):add(mean):to(dtype)
end

function torch.uniform(low, high, ...)
  if type(low) ~= "number" or low ~= low or low == math.huge or
      low == -math.huge then
    error("uniform low must be finite", 2)
  end
  if type(high) ~= "number" or high ~= high or high <= low or
      high == math.huge then
    error("uniform high must be finite and greater than low", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "uniform")
  local dtype = distribution_dtype(opts, "uniform")
  return unit_samples(shape):mul(high - low):add(low):to(dtype)
end

function torch.poisson(rate, ...)
  if type(rate) ~= "number" or rate ~= rate or rate < 0 or
      rate == math.huge then
    error("poisson rate must be non-negative and finite", 2)
  end
  local args = { ... }
  local opts = {}
  if #args > 0 and Tensor._is_options(args[#args]) then
    opts = table.remove(args)
  end
  local shape = distribution_shape(args, "poisson")
  local dtype = distribution_dtype(opts, "poisson")
  local count = 1
  for i = 1, #shape do count = count * shape[i] end
  if count == 0 or rate == 0 then
    return torch.zeros(shape, { dtype = dtype })
  end
  local uniforms = unit_samples({ count }):totable()
  local values = {}
  local limit = math.exp(-rate)
  for i = 1, count do
    local product = 1
    local k = 0
    repeat
      k = k + 1
      product = product * uniforms[i]
    until product <= limit
    values[i] = k - 1
  end
  return torch.tensor(values, { dtype = dtype }):reshape(shape)
end

function torch.randint_like(tensor, low, high, opts)
  if not Tensor.is_tensor(tensor) then
    error("randint_like expects a tensor", 2)
  end
  if high == nil then
    error("randint_like expects low and high bounds", 2)
  end
  opts = opts or {}
  return torch.randint(low, high, tensor:sizes(),
    { dtype = opts.dtype or tensor:dtype() })
end

function torch.bernoulli_like(tensor, probability, opts)
  if not Tensor.is_tensor(tensor) then
    error("bernoulli_like expects a tensor", 2)
  end
  opts = opts or {}
  return torch.bernoulli(probability or 0.5, tensor:sizes(),
    { dtype = opts.dtype or tensor:dtype() })
end

-- window functions -----------------------------------------------------------

local function window_arguments(window_length, periodic, opts, name)
  if type(window_length) ~= "number" or window_length < 0 or
      window_length % 1 ~= 0 then
    error(name .. " window_length must be a non-negative integer", 2)
  end
  if type(periodic) == "table" then
    opts = periodic
    periodic = true
  end
  if periodic == nil then periodic = true end
  if type(periodic) ~= "boolean" then
    error(name .. " periodic must be a boolean", 2)
  end
  opts = with_default(opts)
  local dtype = Tensor.resolve_dtype(opts.dtype)
  if dtype ~= torch.float16 and dtype ~= torch.float32 and
      dtype ~= torch.float64 then
    error(name .. " supports floating dtypes", 2)
  end
  return periodic, dtype
end

local function build_window(window_length, periodic, dtype, formula)
  local count = periodic and window_length + 1 or window_length
  local denominator = count - 1
  local values = {}
  for n = 0, count - 1 do
    if denominator == 0 then
      values[n + 1] = 1
    else
      values[n + 1] = formula(n, denominator)
    end
  end
  if periodic then
    for i = #values, window_length + 1, -1 do
      values[i] = nil
    end
  end
  return torch.tensor(values, { dtype = dtype })
end

function torch.hann_window(window_length, periodic, opts)
  local use_periodic, dtype = window_arguments(window_length, periodic, opts,
    "hann_window")
  return build_window(window_length, use_periodic, dtype, function(n, d)
    return 0.5 - 0.5 * math.cos(2 * math.pi * n / d)
  end)
end

function torch.hamming_window(window_length, periodic, opts)
  local use_periodic, dtype = window_arguments(window_length, periodic, opts,
    "hamming_window")
  return build_window(window_length, use_periodic, dtype, function(n, d)
    return 0.54 - 0.46 * math.cos(2 * math.pi * n / d)
  end)
end

function torch.bartlett_window(window_length, periodic, opts)
  local use_periodic, dtype = window_arguments(window_length, periodic, opts,
    "bartlett_window")
  return build_window(window_length, use_periodic, dtype, function(n, d)
    return 1 - math.abs(2 * n / d - 1)
  end)
end

function torch.blackman_window(window_length, periodic, opts)
  local use_periodic, dtype = window_arguments(window_length, periodic, opts,
    "blackman_window")
  return build_window(window_length, use_periodic, dtype, function(n, d)
    return 0.42 - 0.5 * math.cos(2 * math.pi * n / d) +
      0.08 * math.cos(4 * math.pi * n / d)
  end)
end

function torch.kaiser_window(window_length, periodic, beta, opts)
  if type(periodic) == "table" then
    opts = periodic
    periodic = true
  end
  local use_periodic, dtype = window_arguments(window_length, periodic, opts,
    "kaiser_window")
  beta = beta or 12.0
  if type(beta) ~= "number" or beta ~= beta or beta < 0 or
      beta == math.huge then
    error("kaiser_window beta must be a non-negative finite number", 2)
  end
  local count = use_periodic and window_length + 1 or window_length
  local denominator = count - 1
  local arguments = {}
  for n = 0, count - 1 do
    if denominator == 0 then
      arguments[n + 1] = 0
    else
      local position = 2 * n / denominator - 1
      arguments[n + 1] = beta * math.sqrt(math.max(0, 1 - position * position))
    end
  end
  local numerator = torch.i0(torch.tensor(arguments,
    { dtype = torch.float64 })):totable()
  local normalizer = torch.i0(torch.tensor(beta,
    { dtype = torch.float64 })):item()
  local values = {}
  for i = 1, count do values[i] = numerator[i] / normalizer end
  if use_periodic then
    for i = #values, window_length + 1, -1 do values[i] = nil end
  end
  return torch.tensor(values, { dtype = dtype })
end

-- like-constructors ----------------------------------------------------------

function torch.zeros_like(t, opts)
  local out = t:detach():clone()
  if opts and opts.dtype then
    out = out:to(opts.dtype)
  end
  return out:zero_()
end

function torch.empty_like(t, opts)
  if not Tensor.is_tensor(t) then
    error("torch.empty_like expects a tensor", 2)
  end
  opts = opts or {}
  local options = {}
  for key, value in pairs(opts) do
    options[key] = value
  end
  if options.dtype == nil then
    options.dtype = t:dtype()
  end
  return Tensor._create("empty", t:sizes(), options)
end

function torch.ones_like(t, opts)
  local out = t:detach():clone()
  if opts and opts.dtype then
    out = out:to(opts.dtype)
  end
  return out:fill_(1)
end

local function vector_values(input, name)
  if not Tensor.is_tensor(input) then input = torch.tensor(input) end
  if input:dim() ~= 1 then error(name .. " expects a 1-D tensor", 3) end
  return input
end

function torch.bincount(input, weights, minlength)
  input = vector_values(input, "bincount")
  local values = input:to(torch.int64):totable()
  local weight_values
  if weights ~= nil then
    weights = vector_values(weights, "bincount weights")
    if weights:numel() ~= #values then
      error("bincount weights length mismatch", 3)
    end
    weight_values = weights:to(torch.float64):totable()
  end
  if minlength ~= nil and (type(minlength) ~= "number" or minlength < 0 or
      minlength % 1 ~= 0) then
    error("bincount minlength must be a non-negative integer", 3)
  end
  local maximum = -1
  for _, value in ipairs(values) do
    if value < 0 then error("bincount input must be non-negative", 3) end
    if value > maximum then maximum = value end
  end
  local length = math.max(maximum + 1, minlength or 0)
  local counts = {}
  for i = 1, length do counts[i] = 0 end
  for i, value in ipairs(values) do
    counts[value + 1] = counts[value + 1] +
      (weight_values and weight_values[i] or 1)
  end
  return torch.tensor(counts, { dtype = weights and torch.float64 or torch.int64 })
end

function torch.histogram(input, bins, minimum, maximum, weight)
  if not Tensor.is_tensor(input) then
    error("torch.histogram expects a tensor", 2)
  end
  return input:histogram(bins, minimum, maximum, weight)
end

function torch.histc(input, bins, min, max)
  input = vector_values(input, "histc")
  bins = bins or 100
  if type(bins) ~= "number" or bins < 1 or bins % 1 ~= 0 then
    error("histc bins must be a positive integer", 3)
  end
  local values = input:to(torch.float64):totable()
  if #values == 0 then return torch.zeros(bins, { dtype = torch.int64 }) end
  min = min or math.min(unpack(values))
  max = max or math.max(unpack(values))
  if min > max then error("histc min must not exceed max", 3) end
  local counts = {}
  for i = 1, bins do counts[i] = 0 end
  if min == max then
    for _, value in ipairs(values) do
      if value == min then counts[1] = counts[1] + 1 end
    end
  else
    local width = (max - min) / bins
    for _, value in ipairs(values) do
      if value >= min and value <= max then
        local index = math.floor((value - min) / width) + 1
        if index > bins then index = bins end
        counts[index] = counts[index] + 1
      end
    end
  end
  return torch.tensor(counts, { dtype = torch.int64 })
end

function torch.full_like(t, value, opts)
  local out = t:detach():clone()
  if opts and opts.dtype then
    out = out:to(opts.dtype)
  end
  return out:fill_(value)
end

local function random_like(t, opts, generator)
  opts = opts or {}
  local dtype = opts.dtype or t:dtype()
  local sizes = t:sizes()
  if #sizes == 0 then
    return generator(1, { dtype = dtype }):reshape({})
  end
  return generator(sizes, { dtype = dtype })
end

function torch.rand_like(t, opts)
  return random_like(t, opts, torch.rand)
end

function torch.randn_like(t, opts)
  return random_like(t, opts, torch.randn)
end

-- joining --------------------------------------------------------------------

local function tensor_array(tensors, what)
  if type(tensors) ~= "table" or #tensors == 0 then
    error(what .. " expects a non-empty table of tensors", 3)
  end
  local n = #tensors
  local array = ffi.new("lt_tensor*[?]", n)
  for i = 1, n do
    local t = tensors[i]
    if not Tensor.is_tensor(t) then
      error(what .. " expects tensors, got " .. type(t) .. " at position " .. i, 3)
    end
    array[i - 1] = t.h
  end
  return array, n
end

function torch.cat(tensors, dim)
  local array, n = tensor_array(tensors, "torch.cat")
  dim = dim or 1
  local cdim = dim > 0 and dim - 1 or dim
  return Tensor._wrap(lib.lt_cat(array, n, cdim))
end

torch.concatenate = torch.cat

function torch.stack(tensors, dim)
  local array, n = tensor_array(tensors, "torch.stack")
  dim = dim or 1
  local cdim = dim > 0 and dim - 1 or dim
  return Tensor._wrap(lib.lt_stack(array, n, cdim))
end

function torch.split(tensor, split_size_or_sections, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.split expects a tensor", 2)
  end
  return tensor:split(split_size_or_sections, dim)
end

function torch.chunk(tensor, chunks, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.chunk expects a tensor", 2)
  end
  return tensor:chunk(chunks, dim)
end

function torch.unsafe_split(tensor, split_size_or_sections, dim)
  return torch.split(tensor, split_size_or_sections, dim)
end

function torch.unsafe_chunk(tensor, chunks, dim)
  return torch.chunk(tensor, chunks, dim)
end

function torch.unsafe_split_with_sizes(tensor, sizes, dim)
  return torch.split_with_sizes(tensor, sizes, dim)
end

function torch.index_reduce_(input, dim, index, source, reduce, include_self)
  if not Tensor.is_tensor(input) then
    error("torch.index_reduce_ expects a tensor", 2)
  end
  return input:index_reduce_(dim, index, source, reduce, include_self)
end

function torch.unbind(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.unbind expects a tensor", 2)
  end
  return tensor:unbind(dim)
end

local function require_tensor_list(tensors, name)
  if type(tensors) ~= "table" or #tensors == 0 then
    error(name .. " expects a non-empty table of tensors", 2)
  end
  for i = 1, #tensors do
    if not Tensor.is_tensor(tensors[i]) then
      error(name .. " expects tensors; entry " .. i .. " is " ..
        type(tensors[i]), 2)
    end
  end
end

function torch.hstack(tensors)
  require_tensor_list(tensors, "hstack")
  local all_1d = true
  for i = 1, #tensors do
    if tensors[i]:dim() ~= 1 then all_1d = false end
  end
  if all_1d then
    return torch.cat(tensors, 1)
  end
  return torch.cat(tensors, 2)
end

function torch.vstack(tensors)
  require_tensor_list(tensors, "vstack")
  local parts = {}
  for i = 1, #tensors do parts[i] = torch.atleast_2d(tensors[i]) end
  return torch.cat(parts, 1)
end

function torch.dstack(tensors)
  require_tensor_list(tensors, "dstack")
  local parts = {}
  for i = 1, #tensors do parts[i] = torch.atleast_3d(tensors[i]) end
  return torch.cat(parts, 3)
end

function torch.column_stack(tensors)
  require_tensor_list(tensors, "column_stack")
  local all_1d = true
  for i = 1, #tensors do
    if tensors[i]:dim() ~= 1 then all_1d = false end
  end
  if all_1d then
    return torch.stack(tensors, 2)
  end
  return torch.cat(tensors, 2)
end

torch.row_stack = torch.vstack

-- torch.combinations(input, r=2, with_replacement=false)
-- Returns the r-length combinations of a 1-D tensor as rows, in the same
-- lexicographic order as PyTorch (the last column varies fastest).
function torch.combinations(input, r, with_replacement)
  if not Tensor.is_tensor(input) then
    error("torch.combinations expects a tensor", 2)
  end
  if input:dim() ~= 1 then
    error("torch.combinations expects a 1-D tensor", 2)
  end
  r = r == nil and 2 or r
  if type(r) ~= "number" or r ~= math.floor(r) or r < 1 then
    error("torch.combinations r must be a positive integer", 2)
  end
  if with_replacement ~= nil and type(with_replacement) ~= "boolean" then
    error("torch.combinations with_replacement must be a boolean", 2)
  end
  local n = input:size(1)
  if not with_replacement and r > n then
    error("torch.combinations needs r <= input length without replacement", 2)
  end

  local indices = {}
  local current = {}
  local function collect(start, depth)
    if depth == r then
      for position = 1, r do
        indices[#indices + 1] = current[position]
      end
      return
    end
    local last = with_replacement and n or (n - (r - depth - 1))
    for value = start, last do
      current[depth + 1] = value
      collect(with_replacement and value or (value + 1), depth + 1)
    end
  end
  collect(1, 0)

  local rows = #indices / r
  local index_tensor = torch.tensor(indices, { dtype = torch.int64 })
  if rows == 0 then
    return input:index_select(1, index_tensor):reshape(0, r)
  end
  return torch.index_select(input, 1, index_tensor):reshape(rows, r)
end

function torch.cartesian_prod(...)
  local tensors = { ... }
  if #tensors == 0 then
    error("cartesian_prod expects at least one tensor", 2)
  end
  local array = ffi.new("lt_tensor*[?]", #tensors)
  for index, tensor in ipairs(tensors) do
    if not Tensor.is_tensor(tensor) or tensor:dim() ~= 1 then
      error("cartesian_prod expects 1-D tensors", 2)
    end
    array[index - 1] = tensor.h
  end
  return Tensor._wrap(lib.lt_cartesian_prod(array, #tensors))
end
function torch.meshgrid(...)
  local args = { ... }
  local indexing = "ij"
  if #args > 0 and type(args[#args]) == "string" then
    indexing = table.remove(args)
  end
  if #args == 1 and type(args[1]) == "table" and
      not Tensor.is_tensor(args[1]) then
    args = args[1]
  end
  if #args == 0 then
    error("meshgrid expects at least one tensor", 2)
  end
  if indexing ~= "ij" and indexing ~= "xy" then
    error("meshgrid indexing must be 'ij' or 'xy'", 2)
  end
  local lengths = {}
  for i = 1, #args do
    local tensor = args[i]
    if not Tensor.is_tensor(tensor) or tensor:dim() ~= 1 then
      error("meshgrid expects 1-D tensors", 2)
    end
    if tensor:dtype_id() ~= args[1]:dtype_id() then
      error("meshgrid expects tensors with the same dtype", 2)
    end
    lengths[i] = tensor:size(1)
  end
  local shape = {}
  for i = 1, #args do shape[i] = lengths[i] end
  if indexing == "xy" and #args >= 2 then
    shape[1], shape[2] = shape[2], shape[1]
  end
  local outputs = {}
  for i = 1, #args do
    local position = i
    if indexing == "xy" and i <= 2 then position = 3 - i end
    local dims = {}
    for d = 1, #args do dims[d] = 1 end
    dims[position] = lengths[i]
    outputs[i] = args[i]:reshape(dims):expand(shape)
  end
  return unpack(outputs)
end

local function searchsorted_values(sorted, values, right)
  if not Tensor.is_tensor(sorted) or not Tensor.is_tensor(values) then
    error("searchsorted expects two tensors", 2)
  end
  if sorted:dim() ~= 1 then
    error("searchsorted sorted_sequence must be 1-D", 2)
  end
  if right ~= nil and type(right) ~= "boolean" then
    error("searchsorted right must be a boolean", 2)
  end
  return Tensor._wrap(lib.lt_searchsorted(sorted.h, values.h,
    right and 1 or 0)):add(1)
end

function torch.searchsorted(sorted_sequence, values, right)
  return searchsorted_values(sorted_sequence, values, right)
end

function torch.bucketize(input, boundaries, right)
  if not Tensor.is_tensor(boundaries) or boundaries:dim() ~= 1 then
    error("bucketize boundaries must be a 1-D tensor", 2)
  end
  return searchsorted_values(boundaries, input, right)
end

-- A Tensor for tensor inputs; a number or boolean becomes a 0-d tensor whose
-- dtype follows the other branch so ATen can broadcast it.
local function where_branch(value, other, name)
  if Tensor.is_tensor(value) then
    return value
  end
  local dtype = default_dtype
  if Tensor.is_tensor(other) then
    dtype = other:dtype_id()
  elseif type(other) == "boolean" then
    dtype = 7
  end
  if type(value) == "boolean" then
    return Tensor.from_scalar(value, { dtype = dtype })
  end
  if type(value) == "number" then
    return Tensor.from_scalar(value, { dtype = dtype })
  end
  error(name .. " expects tensors or numbers for its branches", 2)
end

-- torch.where(cond, a, b) picks elementwise; either branch may be a number or
-- boolean scalar, and a non-bool cond is first reduced to cond ~= 0. When
-- neither branch is a tensor, two booleans give a bool result (PyTorch) and
-- anything else uses the default dtype.
-- torch.where(cond) is a separate PyTorch form returning the
-- nonzero coordinates of cond as an int64 tensor with one 1-based column per
-- dimension, like cond:nonzero(); a non-bool cond is first reduced to
-- cond ~= 0.
function torch.where(condition, a, b)
  if not Tensor.is_tensor(condition) then
    error("torch.where expects a tensor condition", 2)
  end
  if a == nil and b == nil then
    if condition:dtype() == "bool" then
      return condition:nonzero()
    end
    local mask = condition:ne(0)
    return (mask:nonzero())
  end
  if a == nil or b == nil then
    error("torch.where expects (condition), (condition, a, b)", 2)
  end
  local left = where_branch(a, b, "torch.where")
  local right = where_branch(b, a, "torch.where")
  if left:dtype_id() ~= right:dtype_id() then
    if type(a) == "boolean" then
      left = left:to(right:dtype_id())
    elseif type(b) == "boolean" then
      right = right:to(left:dtype_id())
    end
  end
  if condition:dtype() ~= "bool" then
    condition = condition:ne(0)
  end
  return Tensor._wrap(lib.lt_where(condition.h, left.h, right.h))
end

local function integer_argument(value)
  return type(value) == "number" and value == value and value % 1 == 0 and
    value ~= math.huge and value ~= -math.huge
end

-- One-hot encoding of an integer label tensor: the result appends an extra
-- last dimension of `num_classes` ones/zeros (int64). Without num_classes the
-- width is max + 1. Labels are 1-based like every other index in luatorch:
-- label 1 is column 1, label N is column N, so labels must be positive.
-- (The aten host reshape misreports some shapes, so a fresh tensor is filled.)
function torch.one_hot(tensor, num_classes)
  if not Tensor.is_tensor(tensor) then
    error("torch.one_hot expects a tensor", 2)
  end
  local dtype = tensor:dtype()
  if dtype ~= "int64" and dtype ~= "int32" then
    error("torch.one_hot expects an int64 or int32 LongTensor", 2)
  end
  if num_classes ~= nil and (not integer_argument(num_classes) or
      num_classes < 0) then
    error("torch.one_hot expects a non-negative integer num_classes", 2)
  end
  local shape = tensor:sizes()
  local count = tensor:numel()
  if count == 0 and num_classes == nil then
    num_classes = 0
  end
  if count > 0 then
    local smallest = tensor:min()
    if smallest:item() < 1 then
      error("torch.one_hot expects positive labels", 2)
    end
    if num_classes == nil then
      num_classes = tensor:max():item()
    elseif tensor:max():item() > num_classes then
      error("torch.one_hot expects num_classes larger than every label", 2)
    end
  end
  shape[#shape + 1] = num_classes
  local result = torch.zeros(shape, { dtype = "int64" })
  if count == 0 or num_classes == 0 then
    return result
  end
  local labels = tensor:reshape(-1):totable()
  local flat = result:reshape(-1)
  local base = 0
  for i = 1, count do
    flat[base + labels[i]] = 1
    base = base + num_classes
  end
  return result
end

-- p-norm of the elementwise difference: ||a - b||_p, returned as a 0-d tensor
-- like Tensor:norm. p defaults to 2 (Euclidean distance).
function torch.dist(a, b, p)
  if not (Tensor.is_tensor(a) and Tensor.is_tensor(b)) then
    error("torch.dist expects two tensors", 2)
  end
  if table.concat(a:sizes(), ",") ~= table.concat(b:sizes(), ",") then
    error("torch.dist expects tensors of the same size", 2)
  end
  p = p == nil and 2 or p
  if type(p) ~= "number" or p ~= p or p <= 0 or p == math.huge then
    error("torch.dist expects a finite p > 0", 2)
  end
  return a:sub(b):reshape(-1):norm(p)
end

-- Broadcast shape utilities. Shapes are Lua tables; a single table of shape
-- tables is accepted as well as varargs.
function torch.broadcast_shapes(...)
  local shapes = { ... }
  if #shapes == 1 and type(shapes[1]) == "table" and
      (#shapes[1] == 0 or type(shapes[1][1]) == "table") then
    shapes = shapes[1]
  end
  local result = {}
  for i = 1, #shapes do
    local shape = shapes[i]
    if type(shape) ~= "table" then
      error("broadcast_shapes expects shape tables", 2)
    end
    for d = 1, #shape do
      local value = shape[d]
      if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
          value < 0 or value == math.huge then
        error("broadcast_shapes expects non-negative integer sizes", 2)
      end
    end
    local max_length = math.max(#result, #shape)
    local merged = {}
    for position = 1, max_length do
      local result_index = position - (max_length - #result)
      local shape_index = position - (max_length - #shape)
      local a = result_index >= 1 and result[result_index] or nil
      local b = shape_index >= 1 and shape[shape_index] or nil
      if a == nil then
        merged[position] = b
      elseif b == nil then
        merged[position] = a
      elseif a == b then
        merged[position] = a
      elseif a == 1 then
        merged[position] = b
      elseif b == 1 then
        merged[position] = a
      else
        error("broadcast_shapes: incompatible shapes", 2)
      end
    end
    result = merged
  end
  return result
end

-- Broadcast a list of tensors to a common shape and return expanded views.
function torch.broadcast_tensors(...)
  local tensors = { ... }
  if #tensors == 1 and type(tensors[1]) == "table" and
      (#tensors[1] == 0 or Tensor.is_tensor(tensors[1][1])) then
    tensors = tensors[1]
  end
  if #tensors == 0 then
    error("broadcast_tensors expects at least one tensor", 2)
  end
  local shapes = {}
  for i = 1, #tensors do
    if not Tensor.is_tensor(tensors[i]) then
      error("broadcast_tensors expects tensors", 2)
    end
    shapes[i] = tensors[i]:sizes()
  end
  local shape = torch.broadcast_shapes(unpack(shapes))
  local result = {}
  for i = 1, #tensors do
    local tensor = tensors[i]
    local sizes = {}
    local offset = #shape - tensor:dim()
    for d = 1, #shape do
      local source = d - offset
      if source >= 1 and tensor:size(source) ~= 1 then
        sizes[d] = tensor:size(source)
      else
        sizes[d] = shape[d]
      end
    end
    result[i] = tensor:expand(unpack(sizes))
  end
  return unpack(result)
end

-- Torch7-style typed constructors -------------------------------------------

local function typed_constructor(dtype)
  return function(...)
    local args = { ... }
    if #args == 1 and type(args[1]) == "table" then
      return Tensor.from_table(args[1], { dtype = dtype })
    end
    -- A single number is a length, not a scalar (Torch7 behaviour).
    local shape = Tensor._parse_shape_opts(...)
    return Tensor._create("empty", shape, { dtype = dtype })
  end
end

torch.FloatTensor = typed_constructor(0)
torch.DoubleTensor = typed_constructor(1)
torch.LongTensor = typed_constructor(2)
torch.IntTensor = typed_constructor(3)
torch.ShortTensor = typed_constructor(4)
torch.CharTensor = typed_constructor(5)
torch.ByteTensor = typed_constructor(6)
torch.BoolTensor = typed_constructor(7)
torch.HalfTensor = typed_constructor(8)

-- autograd context -----------------------------------------------------------

function torch.set_grad_enabled(enabled)
  lib.lt_set_grad_enabled(enabled and 1 or 0)
end

function torch.is_grad_enabled()
  return lib.lt_is_grad_enabled() == 1
end

function torch.no_grad(fn)
  local previous = lib.lt_is_grad_enabled()
  lib.lt_set_grad_enabled(0)
  local ok, result = pcall(fn)
  lib.lt_set_grad_enabled(previous)
  if not ok then
    error(result, 0)
  end
  return result
end

function torch.enable_grad(fn)
  if type(fn) ~= "function" then
    error("torch.enable_grad expects a function", 2)
  end
  local previous = lib.lt_is_grad_enabled()
  lib.lt_set_grad_enabled(1)
  local ok, result = pcall(fn)
  lib.lt_set_grad_enabled(previous)
  if not ok then error(result, 0) end
  return result
end

local inference_depth = 0

function torch.inference_mode(fn)
  if type(fn) ~= "function" then
    error("torch.inference_mode expects a function", 2)
  end
  local previous = lib.lt_is_grad_enabled()
  lib.lt_set_grad_enabled(0)
  inference_depth = inference_depth + 1
  local ok, result = pcall(fn)
  inference_depth = inference_depth - 1
  lib.lt_set_grad_enabled(previous)
  if not ok then error(result, 0) end
  return result
end

function torch.is_inference_mode_enabled()
  return inference_depth > 0
end

-- Autograd numerical gradient checker.-- Autograd numerical gradient checker.  Kept in Lua so it exercises the same
-- public autograd path users rely on; inputs are cloned and never mutated.
local function autograd_check_inputs(inputs, name)
  if type(inputs) ~= "table" or #inputs == 0 then
    error(name .. " expects a non-empty table of tensors", 3)
  end
  for index, value in ipairs(inputs) do
    if not torch.is_tensor(value) then
      error(name .. ": input " .. index .. " is not a tensor", 3)
    end
    local dtype = value:dtype()
    if dtype ~= "float" and dtype ~= "float32" and dtype ~= "float64" then
      error(name .. ": input " .. index .. " must be floating point", 3)
    end
  end
end

function torch.autograd_gradcheck(fn, inputs, opts)
  opts = opts or {}
  local name = "gradcheck"
  autograd_check_inputs(inputs, name)
  if type(fn) ~= "function" then
    error(name .. " expects a function", 3)
  end
  local eps = opts.eps or 1e-6
  local atol = opts.atol or 1e-5
  local rtol = opts.rtol or 1e-4
  local analytic_inputs = {}
  for index, value in ipairs(inputs) do
    analytic_inputs[index] = value:clone():requires_grad_(true)
  end
  local output = fn(unpack(analytic_inputs))
  if not torch.is_tensor(output) or output:numel() ~= 1 then
    error(name .. " function must return a tensor with one element", 3)
  end
  output:backward()
  local analytic = {}
  for index, value in ipairs(analytic_inputs) do
    local grad = value:grad()
    if grad == nil then
      error(name .. ": input " .. index .. " has no gradient", 3)
    end
    analytic[index] = grad:clone():detach()
  end
  local function evaluate(index, position, delta)
    local values = {}
    for i, value in ipairs(inputs) do
      values[i] = value:clone():detach()
    end
    local flat = values[index]:reshape(-1)
    flat:set(position, flat:get(position) + delta)
    local before = torch.is_grad_enabled()
    torch.set_grad_enabled(false)
    local ok, result = pcall(fn, unpack(values))
    torch.set_grad_enabled(before)
    if not ok then error(result, 0) end
    if not torch.is_tensor(result) or result:numel() ~= 1 then
      error(name .. " function must return a tensor with one element", 3)
    end
    return result:item()
  end
  local failures = {}
  for index, value in ipairs(inputs) do
    local size = value:numel()
    local expected = analytic[index]:reshape(-1)
    for position = 1, size do
      local numeric = (evaluate(index, position, eps) -
                       evaluate(index, position, -eps)) / (2 * eps)
      local got = expected:get(position)
      local tolerance = atol + rtol * math.abs(numeric)
      if math.abs(got - numeric) > tolerance then
        failures[#failures + 1] = string.format(
          "input %d position %d: analytic %.10g numeric %.10g",
          index, position, got, numeric)
      end
    end
  end
  if #failures > 0 then
    local message = name .. " failed:\n" .. table.concat(failures, "\n")
    if opts.raise == false then return false, message end
    error(message, 3)
  end
  return true
end

function torch.autograd_grad(outputs, inputs, grad_outputs, opts)
  opts = opts or {}
  if not torch.is_tensor(outputs) then
    error("autograd.grad expects an output tensor", 3)
  end
  if type(inputs) ~= "table" or #inputs == 0 then
    error("autograd.grad expects a non-empty table of inputs", 3)
  end
  for index, input in ipairs(inputs) do
    if not torch.is_tensor(input) then
      error("autograd.grad: input " .. index .. " is not a tensor", 3)
    end
  end
  if not outputs:requires_grad() then
    error("autograd.grad: output does not require grad", 3)
  end
  if grad_outputs ~= nil and not torch.is_tensor(grad_outputs) then
    error("autograd.grad: grad_outputs must be a tensor", 3)
  end
  if grad_outputs == nil and outputs:numel() ~= 1 then
    error("autograd.grad: non-scalar outputs need grad_outputs", 3)
  end
  local array = ffi.new("lt_tensor*[?]", #inputs)
  local result = ffi.new("lt_tensor*[?]", #inputs)
  for index, input in ipairs(inputs) do array[index - 1] = input.h end
  Tensor._clear_hook_error()
  local status = Tensor._native_autograd_grad(outputs.h,
    grad_outputs and grad_outputs.h or nil, array, #inputs,
    opts.create_graph and 1 or 0,
    (opts.retain_graph or opts.create_graph) and 1 or 0, result)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 3) end
  local hook_error = Tensor._take_hook_error()
  if hook_error ~= nil then
    error("backward hook failed: " .. hook_error, 3)
  end
  local grads = {}
  for index = 1, #inputs do
    local pointer = result[index - 1]
    if pointer ~= nil then
      grads[index] = Tensor._wrap_pointer(pointer)
    end
  end
  return grads
end

function torch.autograd_forward_make_dual(primal, tangent)
  if not torch.is_tensor(primal) or not torch.is_tensor(tangent) then
    error("forward_ad.make_dual expects two tensors", 3)
  end
  if not torch.is_same_size(primal, tangent) then
    error("forward_ad.make_dual tangent shape mismatch", 3)
  end
  if primal:dtype() ~= tangent:dtype() then
    error("forward_ad.make_dual tensors must share a dtype", 3)
  end
  if not primal:is_floating_point() then
    error("forward_ad.make_dual expects floating-point tensors", 3)
  end
  local out = ffi.new("lt_tensor*[1]")
  local status = lib.lt_make_dual(primal.h, tangent.h, out)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 3) end
  return Tensor._wrap_pointer(out[0])
end

function torch.autograd_forward_unpack_dual(dual)
  if not torch.is_tensor(dual) then
    error("forward_ad.unpack_dual expects a tensor", 3)
  end
  local primal = ffi.new("lt_tensor*[1]")
  local tangent = ffi.new("lt_tensor*[1]")
  local status = lib.lt_unpack_dual(dual.h, primal, tangent)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 3) end
  return Tensor._wrap_pointer(primal[0]), Tensor._wrap_pointer(tangent[0])
end

torch.autograd = torch.autograd or {}

local anomaly_enabled = false

function torch.autograd.set_detect_anomaly(enabled)
  anomaly_enabled = enabled and true or false
end

function torch.autograd.is_anomaly_enabled()
  return anomaly_enabled
end

torch.is_anomaly_enabled = torch.autograd.is_anomaly_enabled
torch.autograd.enable_grad = torch.enable_grad
torch.autograd.no_grad = torch.no_grad
torch.autograd.inference_mode = torch.inference_mode
torch.autograd.is_inference_mode_enabled = torch.is_inference_mode_enabled

local dual_level_count = 0

torch.autograd.forward_ad = {
  make_dual = torch.autograd_forward_make_dual,
  unpack_dual = torch.autograd_forward_unpack_dual,
  enter_dual_level = function()
    dual_level_count = dual_level_count + 1
    return dual_level_count
  end,
  exit_dual_level = function()
    if dual_level_count == 0 then
      error("exit_dual_level called without an active dual level", 3)
    end
    dual_level_count = dual_level_count - 1
    return dual_level_count
  end,
  dual_level = function()
    return dual_level_count
  end,
}

function torch.autograd_backward(outputs, grad_outputs)
  if not torch.is_tensor(outputs) then
    error("autograd.backward expects a tensor", 3)
  end
  outputs:backward(grad_outputs)
end


torch.autograd = torch.autograd or {}
torch.autograd.functional = torch.autograd.functional or {}

local function autograd_functional_inputs(inputs, name)
  if type(inputs) ~= "table" or #inputs == 0 then
    error(name .. " expects a non-empty table of tensors", 3)
  end
  for index, input in ipairs(inputs) do
    if not torch.is_tensor(input) then
      error(name .. ": input " .. index .. " is not a tensor", 3)
    end
  end
end

local function clone_requires_grad(inputs)
  local clones = {}
  for index, input in ipairs(inputs) do
    clones[index] = input:clone():requires_grad_(true)
  end
  return clones
end

local function vector_like(input, vector, name)
  if vector == nil then return nil end
  if not torch.is_tensor(vector) then
    error(name .. ": tangent/vector must be a tensor", 3)
  end
  if vector:numel() ~= input:numel() then
    error(name .. ": tangent/vector size mismatch", 3)
  end
  return vector
end

function torch.autograd.functional.vjp(func, inputs, v, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("vjp expects a function", 3) end
  autograd_functional_inputs(inputs, "vjp")
  if v ~= nil and not torch.is_tensor(v) then
    error("vjp: v must be a tensor", 3)
  end
  local clones = clone_requires_grad(inputs)
  local output = func(unpack(clones))
  if not torch.is_tensor(output) then
    error("vjp: function must return a tensor", 3)
  end
  local grads = torch.autograd.grad(output, clones, v, opts)
  return output, grads
end

function torch.autograd.functional.jvp(func, inputs, v, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("jvp expects a function", 3) end
  autograd_functional_inputs(inputs, "jvp")
  if type(v) ~= "table" or #v ~= #inputs then
    error("jvp: v must be a table with one tangent per input", 3)
  end
  local tangents = {}
  for index, input in ipairs(inputs) do
    tangents[index] = vector_like(input, v[index], "jvp")
  end

  -- Prefer exact forward-mode AD.  Some user functions use operations without
  -- dual support; fall back to central differences in that case.
  local ok, primal, tangent = pcall(function()
    local duals = {}
    for index, input in ipairs(inputs) do
      duals[index] = torch.autograd.forward_ad.make_dual(input, tangents[index])
    end
    local output = func(unpack(duals))
    if not torch.is_tensor(output) then
      error("jvp: function must return a tensor", 3)
    end
    return torch.autograd.forward_ad.unpack_dual(output)
  end)
  if ok then
    return primal, tangent
  end

  local eps = opts.eps or 1e-6
  local base_output = func(unpack(inputs))
  if not torch.is_tensor(base_output) then
    error("jvp: function must return a tensor", 3)
  end
  local plus, minus = {}, {}
  for index, input in ipairs(inputs) do
    plus[index] = input + tangents[index] * eps
    minus[index] = input - tangents[index] * eps
  end
  local out_plus = func(unpack(plus))
  local out_minus = func(unpack(minus))
  return base_output, (out_plus - out_minus) / (2 * eps)
end

local function zero_block(rows, cols, dtype)
  return torch.zeros({ rows, cols }, { dtype = dtype })
end

function torch.autograd.functional.jacobian(func, inputs, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("jacobian expects a function", 3) end
  autograd_functional_inputs(inputs, "jacobian")
  local first = clone_requires_grad(inputs)
  local first_output = func(unpack(first))
  if not torch.is_tensor(first_output) then
    error("jacobian: function must return a tensor", 3)
  end
  local rows = first_output:numel()
  local jacobian = {}
  for index, input in ipairs(inputs) do
    jacobian[index] = zero_block(rows, input:numel(), input:dtype())
  end
  for row = 1, rows do
    local clones = clone_requires_grad(inputs)
    local output = func(unpack(clones))
    local selected = output:reshape(-1):select(1, row)
    if selected:requires_grad() then
      local grads = torch.autograd.grad(selected, clones)
      for index, input in ipairs(inputs) do
        local grad = grads[index]
        if grad ~= nil then
          local flat = grad:reshape(-1)
          local target = jacobian[index]
          for col = 1, input:numel() do
            target:set(row, col, flat:get(col))
          end
        end
      end
    end
  end
  return jacobian
end

function torch.autograd.functional.hessian(func, inputs, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("hessian expects a function", 3) end
  autograd_functional_inputs(inputs, "hessian")
  local blocks = {}
  for index, input in ipairs(inputs) do
    blocks[index] = {}
    for other, other_input in ipairs(inputs) do
      blocks[index][other] = zero_block(input:numel(), other_input:numel(),
        input:dtype())
    end
  end
  for index, input in ipairs(inputs) do
    for row = 1, input:numel() do
      local clones = clone_requires_grad(inputs)
      local output = func(unpack(clones))
      if not torch.is_tensor(output) or output:numel() ~= 1 then
        error("hessian: function must return a tensor with one element", 3)
      end
      local grads = torch.autograd.grad(output, clones, nil,
        { create_graph = true, retain_graph = true })
      local first = grads[index]
      if first ~= nil and first:requires_grad() then
        local selected = first:reshape(-1):select(1, row)
        local second = torch.autograd.grad(selected, clones)
        for other, other_input in ipairs(inputs) do
          local grad = second[other]
          if grad ~= nil then
            local flat = grad:reshape(-1)
            local target = blocks[index][other]
            for col = 1, other_input:numel() do
              target:set(row, col, flat:get(col))
            end
          end
        end
      end
    end
  end
  if #inputs == 1 then return blocks[1][1] end
  return blocks
end

function torch.autograd.functional.hvp(func, inputs, v, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("hvp expects a function", 3) end
  autograd_functional_inputs(inputs, "hvp")
  if type(v) ~= "table" or #v ~= #inputs then
    error("hvp: v must be a table with one vector per input", 3)
  end
  local clones = clone_requires_grad(inputs)
  local output = func(unpack(clones))
  if not torch.is_tensor(output) or output:numel() ~= 1 then
    error("hvp: function must return a tensor with one element", 3)
  end
  local grads = torch.autograd.grad(output, clones, nil,
    { create_graph = true, retain_graph = true })
  local dot = nil
  for index, grad in ipairs(grads) do
    local vector = vector_like(inputs[index], v[index], "hvp")
    local term = grad:reshape(-1):mul(vector:reshape(-1)):sum()
    dot = dot == nil and term or dot:add(term)
  end
  local second = torch.autograd.grad(dot, clones, nil, opts)
  return output, second
end

function torch.autograd.functional.vhp(func, inputs, v, opts)
  opts = opts or {}
  if type(func) ~= "function" then error("vhp expects a function", 3) end
  autograd_functional_inputs(inputs, "vhp")
  if type(v) ~= "table" or #v ~= #inputs then
    error("vhp: v must be a table with one vector per input", 3)
  end
  local clones = clone_requires_grad(inputs)
  local output = func(unpack(clones))
  if not torch.is_tensor(output) or output:numel() ~= 1 then
    error("vhp: function must return a tensor with one element", 3)
  end
  local grads = torch.autograd.grad(output, clones, nil,
    { create_graph = true, retain_graph = true })
  local dot = nil
  for index, grad in ipairs(grads) do
    local vector = vector_like(inputs[index], v[index], "vhp")
    local term = grad:reshape(-1):mul(vector:reshape(-1)):sum()
    dot = dot == nil and term or dot:add(term)
  end
  local product = torch.autograd.grad(dot, clones, nil, opts)
  return output, product
end

torch.autograd = torch.autograd or {}
torch.autograd.functional = torch.autograd.functional or {}
torch.autograd.functional.vjp = torch.autograd.functional.vjp
torch.autograd.functional.jvp = torch.autograd.functional.jvp
torch.autograd.functional.jacobian = torch.autograd.functional.jacobian
torch.autograd.functional.hessian = torch.autograd.functional.hessian
torch.autograd.set_grad_enabled = torch.set_grad_enabled
torch.autograd.is_grad_enabled = torch.is_grad_enabled

local multithreading_enabled = true
torch.autograd.set_multithreading_enabled = function(enabled)
  multithreading_enabled = enabled and true or false
end
torch.autograd.is_multithreading_enabled = function()
  return multithreading_enabled
end
torch.autograd.functional.hvp = torch.autograd.functional.hvp
torch.autograd.functional.vhp = torch.autograd.functional.vhp
torch.autograd.gradcheck = torch.autograd_gradcheck
torch.gradcheck = torch.autograd_gradcheck
torch.autograd.grad = torch.autograd_grad
torch.autograd.backward = torch.autograd_backward

function torch.autograd.Variable(data, requires_grad)
  if not Tensor.is_tensor(data) then data = torch.tensor(data) end
  if requires_grad then data:requires_grad_(true) end
  return data
end

function torch.autograd_gradgradcheck(fn, inputs, opts)
  opts = opts or {}
  local name = "gradgradcheck"
  autograd_check_inputs(inputs, name)
  if type(fn) ~= "function" then error(name .. " expects a function", 3) end
  torch.autograd_gradcheck(fn, inputs, opts)
  local eps = opts.eps or 1e-6
  local atol = opts.atol or 1e-5
  local rtol = opts.rtol or 1e-4
  local function clone_inputs(values)
    local clones = {}
    for index, value in ipairs(values) do
      clones[index] = value:clone():requires_grad_(true)
    end
    return clones
  end
  local function first_gradients(values, graph, retain)
    local clones = clone_inputs(values)
    local output = fn(unpack(clones))
    if not torch.is_tensor(output) or output:numel() ~= 1 then
      error(name .. " function must return a tensor with one element", 3)
    end
    return torch.autograd.grad(output, clones, nil,
      { create_graph = graph, retain_graph = retain })
  end
  local function perturbed(index, position, delta)
    local values = {}
    for i, value in ipairs(inputs) do
      values[i] = value:clone():detach()
    end
    local flat = values[index]:reshape(-1)
    flat:set(position, flat:get(position) + delta)
    return values
  end
  local analytic = {}
  for index, value in ipairs(inputs) do
    analytic[index] = {}
    for position = 1, value:numel() do
      local clones = clone_inputs(inputs)
      local output = fn(unpack(clones))
      local grads = torch.autograd.grad(output, clones, nil,
        { create_graph = true, retain_graph = true })
      local selected = grads[index]:reshape(-1):select(1, position)
      local second = torch.autograd.grad(selected, clones)
      analytic[index][position] = second
    end
  end
  local failures = {}
  for index, value in ipairs(inputs) do
    for position = 1, value:numel() do
      local plus = first_gradients(perturbed(index, position, eps), false, false)
      local minus = first_gradients(perturbed(index, position, -eps), false, false)
      for other, other_input in ipairs(inputs) do
        local p = plus[other] and plus[other]:reshape(-1) or nil
        local m = minus[other] and minus[other]:reshape(-1) or nil
        local a = analytic[index][position][other]
        if p == nil or m == nil or a == nil then
          failures[#failures + 1] = string.format(
            "input %d position %d: missing second gradient for input %d",
            index, position, other)
        else
          local ar = a:reshape(-1)
          for slot = 1, other_input:numel() do
            local numeric = (p:get(slot) - m:get(slot)) / (2 * eps)
            local got = ar:get(slot)
            local tolerance = atol + rtol * math.abs(numeric)
            if math.abs(got - numeric) > tolerance then
              failures[#failures + 1] = string.format(
                "input %d pos %d / input %d pos %d: analytic %.10g numeric %.10g",
                index, position, other, slot, got, numeric)
            end
          end
        end
      end
    end
  end
  if #failures > 0 then
    local message = name .. " failed:\n" .. table.concat(failures, "\n")
    if opts.raise == false then return false, message end
    error(message, 3)
  end
  return true
end
torch.autograd.gradgradcheck = torch.autograd_gradgradcheck

-- FFT (real bridge) -----------------------------------------------------------
-- luatorch has no complex dtype yet.  These functions return/accept the ATen
-- complex result as a real tensor with a final dimension of size 2 (real,
-- imag), so real-input FFTs are usable without changing the tensor model.
torch.fft = torch.fft or {}

local function fft_check(input, name)
  if not torch.is_tensor(input) then
    error(name .. " expects a Tensor", 3)
  end
  if not input:is_floating_point() then
    error(name .. " expects a floating-point Tensor", 3)
  end
end

local function fft_call(name, fn, input, n, dim, norm, allow_complex)
  if not torch.is_tensor(input) then
    error("torch.fft." .. name .. " expects a Tensor", 3)
  end
  if not input:is_floating_point() and
      not (allow_complex and input:is_complex()) then
    error("torch.fft." .. name .. " expects a floating-point or complex Tensor", 3)
  end
  if n ~= nil then
    if type(n) ~= "number" or n % 1 ~= 0 or n < 1 then
      error("torch.fft." .. name .. " n must be a positive integer", 3)
    end
  end
  if norm ~= nil and norm ~= "backward" and norm ~= "ortho" and
      norm ~= "forward" then
    error("torch.fft." .. name .. " norm must be backward, ortho or forward", 3)
  end
  local axis = input:_cdim(dim or -1)
  return torch.Tensor._wrap_pointer(fn(input.h, n or 0, n and 1 or 0, axis, norm))
end

function torch.fft.rfft(input, n, dim, norm)
  if input:is_complex() then
    error("torch.fft.rfft expects a real Tensor", 3)
  end
  return fft_call("rfft", lib.lt_fft_rfft, input, n, dim, norm)
end

function torch.fft.fft(input, n, dim, norm)
  if input:is_complex() then
    return fft_call("fft", lib.lt_fft_fft_c, input, n, dim, norm, true)
  end
  return fft_call("fft", lib.lt_fft_fft, input, n, dim, norm)
end

function torch.fft.ifft(input, n, dim, norm)
  if input:is_complex() then
    return fft_call("ifft", lib.lt_fft_ifft_c, input, n, dim, norm, true)
  end
  if input:dim() == 0 or input:size(input:dim()) ~= 2 then
    error("torch.fft.ifft expects a real/imag pair in the last dimension", 3)
  end
  return fft_call("ifft", lib.lt_fft_ifft, input, n, dim, norm)
end

function torch.fft.irfft(input, n, dim, norm)
  if input:is_complex() then
    return fft_call("irfft", lib.lt_fft_irfft_c, input, n, dim, norm, true)
  end
  if input:dim() == 0 or input:size(input:dim()) ~= 2 then
    error("torch.fft.irfft expects a real/imag pair in the last dimension", 3)
  end
  return fft_call("irfft", lib.lt_fft_irfft, input, n, dim, norm)
end

function torch.fft.rfft2(input, s, dim, norm)
  if not torch.is_tensor(input) then
    error("torch.fft.rfft2 expects a Tensor", 3)
  end
  if input:is_complex() then
    error("torch.fft.rfft2 expects a real Tensor", 3)
  end
  local full = torch.fft.fft2(input, s, dim or { -2, -1 }, norm)
  local dimension = full:dim()
  local half = math.floor(full:size(dimension) / 2) + 1
  return full:narrow(dimension, 1, half)
end

local irfft_nd, fft_nd, fft_default_dims, fft_last_dim, irfft_rebuild

function torch.fft.irfft2(input, s, dim, norm)
  local dims = dim or { -2, -1 }
  if type(dims) ~= "table" or #dims ~= 2 then
    error("torch.fft.irfft2 dim must be a table with two dimensions", 3)
  end
  return irfft_nd("irfft2", input, s, dims, norm)
end

local function fft_shift(name, input, dims, inverse)
  if not torch.is_tensor(input) then
    error("torch.fft." .. name .. " expects a Tensor", 3)
  end
  if dims == nil then
    dims = {}
    for dimension = 1, input:dim() do dims[dimension] = dimension end
  elseif type(dims) == "number" then
    dims = { dims }
  end
  if type(dims) ~= "table" then
    error("torch.fft." .. name .. " dims must be a number or table", 3)
  end
  local result = input
  for index = 1, #dims do
    local dimension = dims[index]
    if dimension < 0 then dimension = result:dim() + dimension + 1 end
    if dimension < 1 or dimension > result:dim() then
      error("torch.fft." .. name .. " dimension out of range", 3)
    end
    local size = result:size(dimension)
    if size > 1 then
      local shift = inverse and math.ceil(size / 2) or math.floor(size / 2)
      local left = result:narrow(dimension, 1, size - shift)
      local right = result:narrow(dimension, size - shift + 1, shift)
      result = torch.cat({ right, left }, dimension)
    end
  end
  return result
end

function torch.fft.fftshift(input, dims)
  return fft_shift("fftshift", input, dims, false)
end

function torch.fft.ifftshift(input, dims)
  return fft_shift("ifftshift", input, dims, true)
end

fft_default_dims = function(input)
  local dims = {}
  for dimension = 1, input:dim() do dims[dimension] = dimension end
  return dims
end

fft_last_dim = function(dims, rank)
  local last = dims[#dims]
  if last < 0 then last = rank + last + 1 end
  if last < 1 or last > rank then
    error("FFT dimension out of range", 3)
  end
  return last
end

irfft_rebuild = function(input, last, n)
  local half = input:size(last)
  if half > math.floor(n / 2) + 1 then
    error("irfft half-spectrum is too large for the output size", 3)
  end
  if n == half then return input end
  local count = n - half
  if count <= 0 then return input end
  local mirror = input:narrow(last, 2, count):conj():flip(last)
  return torch.cat({ input, mirror }, last)
end

fft_nd = function(name, fn, input, s, dims, norm, require_complex)
  if not torch.is_tensor(input) then
    error("torch.fft." .. name .. " expects a Tensor", 3)
  end
  if require_complex and not input:is_complex() then
    error("torch.fft." .. name .. " expects a complex Tensor", 3)
  end
  if not input:is_complex() and not input:is_floating_point() then
    error("torch.fft." .. name .. " expects a floating-point Tensor", 3)
  end
  if norm ~= nil and norm ~= "backward" and norm ~= "ortho" and
      norm ~= "forward" then
    error("torch.fft." .. name .. " norm must be backward, ortho or forward", 3)
  end
  if dims == nil then
    dims = {}
    for dimension = 1, input:dim() do dims[dimension] = dimension end
  end
  if type(dims) ~= "table" or #dims == 0 then
    error("torch.fft." .. name .. " dims must be a non-empty table", 3)
  end
  if s ~= nil and type(s) ~= "table" then
    error("torch.fft." .. name .. " s must be a table of sizes", 3)
  end
  if s ~= nil and #s ~= #dims then
    error("torch.fft." .. name .. " s must have one size per dimension", 3)
  end
  local result = input
  for index = 1, #dims do
    local size = s and s[index] or nil
    if size ~= nil and (type(size) ~= "number" or size < 1 or size % 1 ~= 0) then
      error("torch.fft." .. name .. " sizes must be positive integers", 3)
    end
    local axis = result:_cdim(dims[index])
    result = torch.Tensor._wrap_pointer(fn(result.h, size or 0,
      size and 1 or 0, axis, norm))
  end
  return result
end


irfft_nd = function(name, input, s, dims, norm)
  if not torch.is_tensor(input) then
    error("torch.fft." .. name .. " expects a Tensor", 3)
  end
  if not input:is_complex() then
    error("torch.fft." .. name .. " expects a complex Tensor", 3)
  end
  if type(dims) ~= "table" or #dims == 0 then
    error("torch.fft." .. name .. " dims must be a non-empty table", 3)
  end
  local last = fft_last_dim(dims, input:dim())
  local partial_dims = {}
  local partial_s = s and {}
  for index = 1, #dims - 1 do
    partial_dims[index] = dims[index]
    if partial_s then partial_s[index] = s[index] end
  end
  local partial = input
  if #partial_dims > 0 then
    partial = fft_nd(name .. "_partial", lib.lt_fft_ifft_c, input,
      partial_s, partial_dims, norm, true)
  end
  local half = partial:size(last)
  local n = s and s[#dims] or 2 * (half - 1)
  if type(n) ~= "number" or n < 1 or n % 1 ~= 0 then
    error("torch.fft." .. name .. " output size must be positive", 3)
  end
  local full = irfft_rebuild(partial, last, n)
  local inverse = fft_nd(name, lib.lt_fft_ifft_c, full, { n }, { last },
    norm, true)
  return inverse:real()
end

function torch.fft.rfftn(input, s, dim, norm)
  if not torch.is_tensor(input) then
    error("torch.fft.rfftn expects a Tensor", 3)
  end
  if input:is_complex() then
    error("torch.fft.rfftn expects a real Tensor", 3)
  end
  local dims = dim or fft_default_dims(input)
  local full = fft_nd("rfftn", lib.lt_fft_fft_c, input, s, dims, norm, false)
  local last = fft_last_dim(dims, full:dim())
  local half = math.floor(full:size(last) / 2) + 1
  return full:narrow(last, 1, half)
end

function torch.fft.irfftn(input, s, dim, norm)
  local dims = dim or fft_default_dims(input)
  return irfft_nd("irfftn", input, s, dims, norm)
end

function torch.fft.fft2(input, s, dim, norm)
  return fft_nd("fft2", lib.lt_fft_fft_c, input, s,
    dim or { -2, -1 }, norm, false)
end

function torch.fft.ifft2(input, s, dim, norm)
  return fft_nd("ifft2", lib.lt_fft_ifft_c, input, s,
    dim or { -2, -1 }, norm, true)
end

function torch.fft.fftn(input, s, dim, norm)
  return fft_nd("fftn", lib.lt_fft_fft_c, input, s, dim, norm, false)
end

function torch.fft.ifftn(input, s, dim, norm)
  return fft_nd("ifftn", lib.lt_fft_ifft_c, input, s, dim, norm, true)
end

function torch.fft.fftfreq(n, d)
  if type(n) ~= "number" or n % 1 ~= 0 or n < 1 then
    error("torch.fft.fftfreq n must be a positive integer", 3)
  end
  d = d or 1
  if type(d) ~= "number" or d <= 0 then
    error("torch.fft.fftfreq d must be positive", 3)
  end
  local values = torch.arange(0, n):to(torch.get_default_dtype())
    / (n * d)
  local start = math.floor(n / 2) + 1
  if n % 2 == 1 then start = start + 1 end
  for index = start, n do values:set(index, values:get(index) - 1 / d) end
  return values
end

function torch.fft.rfftfreq(n, d)
  if type(n) ~= "number" or n % 1 ~= 0 or n < 1 then
    error("torch.fft.rfftfreq n must be a positive integer", 3)
  end
  d = d or 1
  if type(d) ~= "number" or d <= 0 then
    error("torch.fft.rfftfreq d must be positive", 3)
  end
  return torch.arange(0, math.floor(n / 2) + 1)
    :to(torch.get_default_dtype()) / (n * d)
end

local function fft_conjugate(input)
  if input:is_complex() then
    return input:conj()
  end
  if input:dim() == 0 or input:size(input:dim()) ~= 2 then
    error("Hermitian FFT expects a complex tensor or a real/imag pair", 3)
  end
  local result = input:clone()
  result:select(input:dim(), 2):mul_(-1)
  return result
end

function torch.fft.hfft(input, n, dim, norm)
  return torch.fft.irfft(fft_conjugate(input), n, dim, norm)
end

function torch.fft.ihfft(input, n, dim, norm)
  return fft_conjugate(torch.fft.rfft(input, n, dim, norm))
end

function torch.fft.hfft2(input, s, dim, norm)
  return torch.fft.irfft2(fft_conjugate(input), s, dim, norm)
end

function torch.fft.ihfft2(input, s, dim, norm)
  return fft_conjugate(torch.fft.rfft2(input, s, dim, norm))
end

function torch.fft.hfftn(input, s, dim, norm)
  return torch.fft.irfftn(fft_conjugate(input), s, dim, norm)
end

function torch.fft.ihfftn(input, s, dim, norm)
  return fft_conjugate(torch.fft.rfftn(input, s, dim, norm))
end

-- free-function aliases ------------------------------------------------------

torch.add = function(a, b) return a:add(b) end
torch.sub = function(a, b) return a:sub(b) end
torch.mul = function(a, b) return a:mul(b) end
torch.div = function(a, b) return a:div(b) end
torch.pow = function(a, b) return a:pow(b) end
function torch.lu(input, pivot, check_errors)
  return torch.linalg.lu_factor(input, pivot, check_errors)
end

function torch.lu_solve(b, LU, pivots, left, adjoint)
  if pivots:dtype() ~= "int32" then pivots = pivots:to("int32") end
  return LU:lu_solve(pivots, b, { left = left, adjoint = adjoint })
end

function torch.qr(input, some)
  return torch.linalg.qr(input, some)
end

function torch.svd(input, some, compute_uv)
  return torch.linalg.svd(input, some, compute_uv)
end

function torch.chain_matmul(...)
  local matrices = { ... }
  if #matrices == 1 and type(matrices[1]) == "table" and
      not Tensor.is_tensor(matrices[1]) then
    matrices = matrices[1]
  end
  return torch.linalg.multi_dot(matrices)
end

function torch.triangular_solve(b, A, upper, transpose, unitriangular)
  if transpose then A = A:t() end
  return torch.linalg.solve_triangular(A, b, {
    upper = upper and true or false,
    unitriangular = unitriangular and true or false,
  })
end

function torch.lstsq(input, A, opts)
  return torch.linalg.lstsq(A, input, opts)
end

function torch.solve(input, A)
  return torch.linalg.solve(A, input), torch.linalg.lu_factor(A)
end

function torch.cholesky(input, upper)
  return input:cholesky(upper and true or false)
end

function torch.asarray(value, dtype)
  if Tensor.is_tensor(value) then
    if dtype ~= nil then return value:to(dtype) end
    return value
  end
  return torch.as_tensor(value, dtype ~= nil and { dtype = dtype } or nil)
end

function torch.scalar_tensor(value, opts)
  if type(value) ~= "number" and type(value) ~= "boolean" then
    error("torch.scalar_tensor expects a scalar", 2)
  end
  return torch.tensor(value, opts or {})
end

function torch.range(start, finish, step, opts)
  if type(start) ~= "number" or type(finish) ~= "number" then
    error("torch.range expects numeric bounds", 2)
  end
  step = step or 1
  if step == 0 then error("torch.range step cannot be zero", 2) end
  local values = {}
  if step > 0 then
    local count = math.floor((finish - start) / step + 1e-10) + 1
    for i = 0, count - 1 do values[#values + 1] = start + i * step end
  else
    local count = math.floor((start - finish) / (-step) + 1e-10) + 1
    for i = 0, count - 1 do values[#values + 1] = start - i * (-step) end
  end
  if #values == 0 then return torch.empty(0, opts or {}) end
  return torch.tensor(values, opts or {})
end

local function integer_pair(a, b)
  if Tensor.is_tensor(a) or Tensor.is_tensor(b) then
    local ta = Tensor.is_tensor(a) and a or torch.tensor(a)
    local tb = Tensor.is_tensor(b) and b or torch.tensor(b)
    return torch.broadcast_tensors(ta, tb)
  end
  return a, b
end

local function gcd_scalar(a, b)
  a, b = math.abs(math.floor(a)), math.abs(math.floor(b))
  while b ~= 0 do a, b = b, a % b end
  return a
end

function torch.gcd(a, b)
  local ta, tb = integer_pair(a, b)
  if not Tensor.is_tensor(ta) then
    return torch.tensor(gcd_scalar(ta, tb))
  end
  local flat_a, flat_b = ta:flatten(), tb:flatten()
  local result = torch.zeros_like(ta)
  local out = result:flatten()
  for i = 1, flat_a:numel() do
    out:set(i, gcd_scalar(flat_a:get(i), flat_b:get(i)))
  end
  return result
end

function torch.lcm(a, b)
  local ta, tb = integer_pair(a, b)
  local function lcm_one(x, y)
    if x == 0 or y == 0 then return 0 end
    local g = gcd_scalar(x, y)
    return math.abs(math.floor(x) * math.floor(y)) / g
  end
  if not Tensor.is_tensor(ta) then return torch.tensor(lcm_one(ta, tb)) end
  local flat_a, flat_b = ta:flatten(), tb:flatten()
  local result = torch.zeros_like(ta)
  local out = result:flatten()
  for i = 1, flat_a:numel() do
    out:set(i, lcm_one(flat_a:get(i), flat_b:get(i)))
  end
  return result
end

function torch.modf(input)
  if not Tensor.is_tensor(input) then
    error("torch.modf expects a tensor", 2)
  end
  local integer = input:trunc()
  return integer, input:sub(integer)
end

local bit = require("bit")

local function bitwise_pair(input, other, fn)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(other) then
    error("bitwise operations expect tensors", 2)
  end
  input, other = torch.broadcast_tensors(input, other)
  local result = torch.zeros_like(input)
  local left, right, out = input:flatten(), other:flatten(), result:flatten()
  for i = 1, left:numel() do
    out:set(i, fn(bit.tobit(math.floor(left:get(i))),
      bit.tobit(math.floor(right:get(i)))))
  end
  return result
end

function torch.bitwise_and(input, other)
  return bitwise_pair(input, other, bit.band)
end

function torch.bitwise_or(input, other)
  return bitwise_pair(input, other, bit.bor)
end

function torch.bitwise_xor(input, other)
  return bitwise_pair(input, other, bit.bxor)
end

function torch.bitwise_not(input)
  if not Tensor.is_tensor(input) then
    error("torch.bitwise_not expects a tensor", 2)
  end
  local result = torch.zeros_like(input)
  local values, out = input:flatten(), result:flatten()
  for i = 1, values:numel() do
    out:set(i, bit.bnot(bit.tobit(math.floor(values:get(i)))))
  end
  return result
end

local function bitwise_shift(input, other, fn)
  if not Tensor.is_tensor(input) then
    error("bitwise shift expects a tensor", 2)
  end
  if not Tensor.is_tensor(other) then
    other = torch.tensor(other, { dtype = input:dtype() })
  end
  input, other = torch.broadcast_tensors(input, other)
  local result = torch.zeros_like(input)
  local left, right, out = input:flatten(), other:flatten(), result:flatten()
  for i = 1, left:numel() do
    out:set(i, fn(bit.tobit(math.floor(left:get(i))),
      math.floor(right:get(i))))
  end
  return result
end

function torch.bitwise_left_shift(input, other)
  return bitwise_shift(input, other, bit.lshift)
end

function torch.bitwise_right_shift(input, other)
  return bitwise_shift(input, other, bit.rshift)
end

function torch.multiply(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.multiply expects a tensor", 2)
  end
  return input:multiply(other)
end

function torch.subtract(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.subtract expects a tensor", 2)
  end
  return input:subtract(other)
end

function torch.power(input, exponent)
  if not Tensor.is_tensor(input) then
    error("torch.power expects a tensor", 2)
  end
  return input:power(exponent)
end

function torch.cbrt(input)
  if not Tensor.is_tensor(input) then
    error("torch.cbrt expects a tensor", 2)
  end
  return input:cbrt()
end

function torch.floordiv(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.floordiv expects a tensor", 2)
  end
  return input:floordiv(other)
end

function torch.arcsinh(input)
  return torch.asinh(input)
end

function torch.arccosh(input)
  return torch.acosh(input)
end

function torch.arctanh(input)
  return torch.atanh(input)
end

function torch.clip(input, minimum, maximum)
  if not Tensor.is_tensor(input) then
    error("torch.clip expects a tensor", 2)
  end
  return input:clip(minimum, maximum)
end

function torch.fix(input)
  if not Tensor.is_tensor(input) then
    error("torch.fix expects a tensor", 2)
  end
  return input:trunc()
end

function torch.truediv(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.truediv expects a tensor", 2)
  end
  return input:div(other)
end

function torch.sgn(input)
  if not Tensor.is_tensor(input) then
    error("torch.sgn expects a tensor", 2)
  end
  if not input:is_complex() then return input:sign() end
  local magnitude = input:abs()
  local quotient = input:div(magnitude)
  return torch.where(magnitude:eq(0), torch.zeros_like(quotient), quotient)
end

function torch.asinh(input)
  if not Tensor.is_tensor(input) then
    error("torch.asinh expects a tensor", 2)
  end
  local abs = input:abs()
  return input:sign():mul(abs:add(abs:pow(2):add(1):sqrt()):log())
end

function torch.acosh(input)
  if not Tensor.is_tensor(input) then
    error("torch.acosh expects a tensor", 2)
  end
  if input:min():item() < 1 then
    error("torch.acosh expects input >= 1", 2)
  end
  return input:add(input:pow(2):sub(1):sqrt()):log()
end

function torch.atanh(input)
  if not Tensor.is_tensor(input) then
    error("torch.atanh expects a tensor", 2)
  end
  if input:min():item() <= -1 or input:max():item() >= 1 then
    error("torch.atanh expects input in (-1, 1)", 2)
  end
  return input:add(1):div(input:neg():add(1)):log():mul(0.5)
end

function torch.logical_and_(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.logical_and_ expects a tensor", 2)
  end
  return input:logical_and_(other)
end

function torch.logical_or_(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.logical_or_ expects a tensor", 2)
  end
  return input:logical_or_(other)
end

function torch.logical_xor_(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.logical_xor_ expects a tensor", 2)
  end
  return input:logical_xor_(other)
end

function torch.logical_not_(input)
  if not Tensor.is_tensor(input) then
    error("torch.logical_not_ expects a tensor", 2)
  end
  return input:logical_not_()
end

function torch.radd(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.radd expects a tensor", 2)
  end
  return input:radd(other)
end

function torch.rmul(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.rmul expects a tensor", 2)
  end
  return input:rmul(other)
end

function torch.rdiv(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.rdiv expects a tensor", 2)
  end
  return input:rdiv(other)
end

function torch.rsub(input, other, alpha)
  if not Tensor.is_tensor(input) then
    error("torch.rsub expects a tensor", 2)
  end
  if alpha == nil then return input:rsub(other) end
  local base
  if Tensor.is_tensor(other) then
    base = other
  else
    base = torch.tensor(other, { dtype = input:dtype() })
  end
  return base:sub(input:mul(alpha))
end

function torch.arcsin(input)
  if not Tensor.is_tensor(input) then
    error("torch.arcsin expects a tensor", 2)
  end
  return torch.asin(input)
end

function torch.arccos(input)
  if not Tensor.is_tensor(input) then
    error("torch.arccos expects a tensor", 2)
  end
  return torch.acos(input)
end

function torch.arctan(input)
  if not Tensor.is_tensor(input) then
    error("torch.arctan expects a tensor", 2)
  end
  return torch.atan(input)
end

function torch.arctan2(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.arctan2 expects a tensor", 2)
  end
  return torch.atan2(input, other)
end

function torch.gradient(input, spacing, dim, edge_order)
  if not Tensor.is_tensor(input) then
    error("torch.gradient expects a tensor", 2)
  end
  if input:dim() == 0 then
    error("torch.gradient expects at least one dimension", 2)
  end
  edge_order = edge_order or 1
  if edge_order ~= 1 and edge_order ~= 2 then
    error("torch.gradient edge_order must be 1 or 2", 2)
  end
  local function gradient_along(axis, given_spacing)
    local n = input:size(axis)
    if n < 2 then
      error("torch.gradient expects at least two elements", 2)
    end
    if edge_order == 2 and n < 3 then
      error("torch.gradient edge_order=2 needs at least three elements", 2)
    end
    local moved = input
    if axis ~= input:dim() then
      moved = input:transpose(axis, input:dim()):contiguous()
    end
    local rows = moved:reshape(-1, n)
    local result = torch.zeros_like(rows)
    local scalar_spacing = type(given_spacing) ~= "table" and
      not Tensor.is_tensor(given_spacing)
    if scalar_spacing and given_spacing ~= nil and
        type(given_spacing) ~= "number" then
      error("torch.gradient spacing must be a number or a tensor", 2)
    end
    local coordinates = nil
    if Tensor.is_tensor(given_spacing) then
      if given_spacing:numel() == 1 then
        scalar_spacing = true
        given_spacing = given_spacing:item()
      else
        if given_spacing:numel() ~= n then
          error("torch.gradient spacing length mismatch", 2)
        end
        coordinates = {}
        for i = 1, n do coordinates[i] = given_spacing:flatten():get(i) end
      end
    end
    local dx = scalar_spacing and (given_spacing or 1) or nil
    for row = 1, rows:size(1) do
      local values = {}
      for i = 1, n do values[i] = rows:get(row, i) end
      local out = {}
      if edge_order == 1 then
        if dx then
          out[1] = (values[2] - values[1]) / dx
          for i = 2, n - 1 do
            out[i] = (values[i + 1] - values[i - 1]) / (2 * dx)
          end
          out[n] = (values[n] - values[n - 1]) / dx
        else
          out[1] = (values[2] - values[1]) /
            (coordinates[2] - coordinates[1])
          for i = 2, n - 1 do
            out[i] = (values[i + 1] - values[i - 1]) /
              (coordinates[i + 1] - coordinates[i - 1])
          end
          out[n] = (values[n] - values[n - 1]) /
            (coordinates[n] - coordinates[n - 1])
        end
      elseif dx then
        out[1] = (-3 * values[1] + 4 * values[2] - values[3]) / (2 * dx)
        for i = 2, n - 1 do
          out[i] = (values[i + 1] - values[i - 1]) / (2 * dx)
        end
        out[n] = (3 * values[n] - 4 * values[n - 1] + values[n - 2]) /
          (2 * dx)
      else
        local x = coordinates
        local x0, x1, x2 = x[1], x[2], x[3]
        out[1] = values[1] * (2 * x0 - x1 - x2) / ((x0 - x1) * (x0 - x2))
          + values[2] * (x0 - x2) / ((x1 - x0) * (x1 - x2))
          + values[3] * (x0 - x1) / ((x2 - x0) * (x2 - x1))
        for i = 2, n - 1 do
          out[i] = (values[i + 1] - values[i - 1]) /
            (x[i + 1] - x[i - 1])
        end
        local xa, xb, xc = x[n - 2], x[n - 1], x[n]
        out[n] = values[n - 2] * (xc - xb) / ((xa - xb) * (xa - xc))
          + values[n - 1] * (xc - xa) / ((xb - xa) * (xb - xc))
          + values[n] * (2 * xc - xa - xb) / ((xc - xa) * (xc - xb))
      end
      for i = 1, n do result:set(row, i, out[i]) end
    end
    local restored = result:reshape(moved:sizes())
    if axis ~= input:dim() then
      restored = restored:transpose(axis, input:dim()):contiguous()
    end
    return restored
  end
  if dim == nil and input:dim() > 1 then
    local results = {}
    for axis = 1, input:dim() do
      local axis_spacing = spacing
      if type(spacing) == "table" then axis_spacing = spacing[axis] end
      results[axis] = gradient_along(axis, axis_spacing)
    end
    return results
  end
  local axis = dim or input:dim()
  if axis < 0 then axis = input:dim() + axis + 1 end
  if axis < 1 or axis > input:dim() then
    error("torch.gradient dimension is out of range", 2)
  end
  return gradient_along(axis, spacing)
end

function torch.cumulative_trapezoid(y, x, dim, initial)
  if not Tensor.is_tensor(y) then
    error("torch.cumulative_trapezoid expects a tensor", 2)
  end
  dim = dim or -1
  if dim < 0 then dim = y:dim() + dim + 1 end
  if dim < 1 or dim > y:dim() then
    error("cumulative_trapezoid dimension is out of range", 2)
  end
  local length = y:size(dim)
  if length < 2 then
    error("cumulative_trapezoid expects at least two points", 2)
  end
  local left = y:narrow(dim, 1, length - 1)
  local right = y:narrow(dim, 2, length - 1)
  local areas = left:add(right):mul(0.5)
  if x ~= nil then
    if not Tensor.is_tensor(x) then
      error("cumulative_trapezoid x must be a tensor", 2)
    end
    if x:numel() ~= length then
      error("cumulative_trapezoid x length mismatch", 2)
    end
    local spacing = x:narrow(dim, 2, length - 1)
      :sub(x:narrow(dim, 1, length - 1))
    areas = areas:mul(spacing)
  end
  local cumulative = areas:cumsum(dim)
  local shape = {}
  for i = 1, y:dim() do shape[i] = y:size(i) end
  shape[dim] = 1
  local start
  if initial ~= nil then
    start = torch.full(shape, initial, { dtype = y:dtype() })
    cumulative = cumulative:add(initial)
  else
    start = torch.zeros(shape, { dtype = y:dtype() })
  end
  return torch.cat({ start, cumulative }, dim)
end

function torch.gesv(B, A)
  return torch.linalg.solve(A, B)
end

function torch.getri(input)
  return input:inverse()
end

function torch.potri(input, upper)
  return input:cholesky_inverse(upper and true or false)
end

function torch.syev(input, uplo)
  return torch.linalg.eigh(input, uplo == "U" and "U" or "L")
end

function torch.syevd(input, uplo)
  return torch.linalg.eigh(input, uplo == "U" and "U" or "L")
end

function torch.potrf(input, upper)
  return input:cholesky(upper and true or false)
end

function torch.isreal(input)
  if not Tensor.is_tensor(input) then
    error("torch.isreal expects a tensor", 2)
  end
  if not input:is_complex() then return true end
  return torch.imag(input):eq(0):all():item()
end

local function geqrf_impl(input)
  if not Tensor.is_tensor(input) or input:dim() ~= 2 then
    error("geqrf expects a 2-D matrix", 2)
  end
  local m, n = input:size(1), input:size(2)
  local a = input:clone()
  local count = math.min(m, n)
  local tau = torch.zeros(count, { dtype = a:dtype() })
  for k = 1, count do
    if m - k + 1 == 1 then
      tau:set(k, 0)
    else
    local x = a:narrow(1, k, m - k + 1):narrow(2, k, 1):clone()
    local x1 = x:get(1, 1)
    local norm = x:pow(2):sum():sqrt():item()
    if norm == 0 then
      tau:set(k, 0)
    else
      local alpha = x1 >= 0 and -norm or norm
      local v1 = x1 - alpha
      x:set(1, 1, x1 - alpha)
      local v = x:div(v1)
      local tau_value = 2 / v:pow(2):sum():item()
      tau:set(k, tau_value)
      if n > k then
        local sub = a:narrow(1, k, m - k + 1):narrow(2, k + 1, n - k)
        local w = v:t():mm(sub)
        sub:copy_(sub:sub(v:mm(w):mul(tau_value)))
      end
      a:set(k, k, alpha)
      for i = 2, m - k + 1 do
        a:set(k + i - 1, k, v:get(i, 1))
      end
    end
    end
  end
  return a, tau
end

local function orgqr_impl(input, tau)
  if not Tensor.is_tensor(input) or input:dim() ~= 2 then
    error("orgqr expects a 2-D matrix", 2)
  end
  if not Tensor.is_tensor(tau) or tau:dim() ~= 1 then
    error("orgqr expects a 1-D tau tensor", 2)
  end
  local m, n = input:size(1), input:size(2)
  local count = tau:numel()
  if count > math.min(m, n) then
    error("orgqr tau length exceeds min(m, n)", 2)
  end
  local q = torch.eye(m, m, { dtype = input:dtype() })
  for k = count, 1, -1 do
    local tau_value = tau:get(k)
    if tau_value ~= 0 then
      local length = m - k + 1
      local v = torch.ones(length, 1, { dtype = input:dtype() })
      for i = 2, length do v:set(i, 1, input:get(k + i - 1, k)) end
      local sub = q:narrow(1, k, length)
      local w = v:t():mm(sub)
      sub:copy_(sub:sub(v:mm(w):mul(tau_value)))
    end
  end
  local columns = math.min(m, n)
  return q:narrow(2, 1, columns)
end

local function ormqr_impl(input, tau, other, left, transpose)
  if not Tensor.is_tensor(input) or input:dim() ~= 2 then
    error("ormqr expects a 2-D QR matrix", 2)
  end
  if not Tensor.is_tensor(tau) or tau:dim() ~= 1 then
    error("ormqr expects a 1-D tau tensor", 2)
  end
  if not Tensor.is_tensor(other) or other:dim() ~= 2 then
    error("ormqr expects a 2-D other matrix", 2)
  end
  if left == nil then left = true end
  if transpose == nil then transpose = false end
  local m, n = input:size(1), input:size(2)
  local count = tau:numel()
  if count > math.min(m, n) then
    error("ormqr tau length exceeds min(m, n)", 2)
  end
  if left and other:size(1) ~= m then
    error("ormqr left multiplication expects other rows == m", 2)
  end
  if not left and other:size(2) ~= m then
    error("ormqr right multiplication expects other columns == m", 2)
  end
  local result = other:clone()
  local function apply(k)
    local tau_value = tau:get(k)
    if tau_value == 0 then return end
    local length = m - k + 1
    local v = torch.ones(length, 1, { dtype = input:dtype() })
    for i = 2, length do v:set(i, 1, input:get(k + i - 1, k)) end
    if left then
      local sub = result:narrow(1, k, length)
      local w = v:t():mm(sub)
      sub:copy_(sub:sub(v:mm(w):mul(tau_value)))
    else
      local sub = result:narrow(2, k, length)
      local w = sub:mm(v)
      sub:copy_(sub:sub(w:mm(v:t()):mul(tau_value)))
    end
  end
  if left then
    if transpose then
      for k = 1, count do apply(k) end
    else
      for k = count, 1, -1 do apply(k) end
    end
  else
    if transpose then
      for k = count, 1, -1 do apply(k) end
    else
      for k = 1, count do apply(k) end
    end
  end
  return result
end

function torch.geqrf(input)
  return geqrf_impl(input)
end

function torch.orgqr(input, tau)
  return orgqr_impl(input, tau)
end

function torch.ormqr(input, tau, other, left, transpose)
  return ormqr_impl(input, tau, other, left, transpose)
end

function torch.eigh(input, uplo)
  return torch.linalg.eigh(input, uplo)
end

function torch.householder_product(input, tau)
  return torch.linalg.householder_product(input, tau)
end

function torch.inv(input)
  return torch.linalg.inv(input)
end

function torch.cholesky_ex(input, opts)
  return torch.linalg.cholesky_ex(input, opts)
end

function torch.inv_ex(input, opts)
  return torch.linalg.inv_ex(input, opts)
end

function torch.solve_ex(input, other, opts)
  return torch.linalg.solve_ex(input, other, opts)
end

function torch.lu_factor_ex(input, opts)
  return torch.linalg.lu_factor_ex(input, opts)
end

function torch.ldl_factor_ex(input, opts)
  return torch.linalg.ldl_factor_ex(input, opts)
end

function torch.lu_factor(input)
  return torch.linalg.lu_factor(input)
end

function torch.ldl_factor(input, hermitian)
  return torch.linalg.ldl_factor(input, hermitian)
end

function torch.solve_triangular(input, other, opts)
  return torch.linalg.solve_triangular(input, other, opts)
end

function torch.ldl_solve(LD, pivots, B, hermitian)
  return torch.linalg.ldl_solve(LD, pivots, B, hermitian)
end

function torch.im2col(input, kernel_size, dilation, padding, stride)
  return require("torch.nn.functional").unfold(input, kernel_size, dilation,
    padding, stride)
end

function torch.col2im(input, output_size, kernel_size, dilation, padding,
    stride)
  return require("torch.nn.functional").fold(input, output_size, kernel_size,
    dilation, padding, stride)
end

function torch.getrf(input)
  return torch.lu(input)
end

function torch.getrs(b, LU, pivots, left, adjoint)
  return torch.lu_solve(b, LU, pivots, left, adjoint)
end

function torch.eigvals(input)
  return torch.linalg.eigvals(input)
end

function torch.eigvalsh(input, uplo)
  return torch.linalg.eigvalsh(input, uplo)
end

function torch.tensorinv(input, ind)
  if not Tensor.is_tensor(input) then
    error("torch.tensorinv expects a tensor", 2)
  end
  return input:tensorinv(ind)
end

function torch.vdot(input, other)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(other) then
    error("torch.vdot expects two tensors", 2)
  end
  return input:dot(other)
end

function torch.cond(input, p)
  return torch.linalg.cond(input, p)
end

function torch.multi_dot(tensors)
  return torch.linalg.multi_dot(tensors)
end

function torch.tensorsolve(input, other, dims)
  return torch.linalg.tensorsolve(input, other, dims)
end

function torch.logdet(input)
  if not Tensor.is_tensor(input) then
    error("torch.logdet expects a tensor", 2)
  end
  local _, logabsdet = torch.slogdet(input)
  return logabsdet
end

function torch.matrix_rank(input, tol, hermitian)
  return torch.linalg.matrix_rank(input, tol, hermitian)
end

function torch.pinverse(input, rcond)
  if rcond == nil then return input:pinv() end
  return input:pinv({ rcond = rcond })
end

function torch.eig(input, eigenvectors)
  return torch.linalg.eig(input)
end

function torch.symeig(input, eigenvectors, upper)
  return torch.linalg.eigh(input, upper and "U" or "L")
end

torch.lapack = {
  gesv = function(...) return torch.gesv(...) end,
  getri = function(...) return torch.getri(...) end,
  potri = function(...) return torch.potri(...) end,
  potrf = function(...) return torch.potrf(...) end,
  syev = function(...) return torch.syev(...) end,
  syevd = function(...) return torch.syevd(...) end,
}

torch.serialization = {
  save = function(...) return torch.save(...) end,
  load = function(...) return torch.load(...) end,
}

torch.testing = {}

function torch.testing.assert_close(actual, expected, rtol, atol)
  if not Tensor.is_tensor(actual) or not Tensor.is_tensor(expected) then
    error("assert_close expects two tensors", 2)
  end
  if not actual:allclose(expected, rtol or 1e-5, atol or 1e-8) then
    error("assert_close failed: tensors differ", 2)
  end
end

torch.testing.assert_allclose = torch.testing.assert_close

function torch.split_with_sizes(input, sizes, dim)
  if not Tensor.is_tensor(input) then
    error("torch.split_with_sizes expects a tensor", 2)
  end
  dim = dim or 1
  if dim < 0 then dim = input:dim() + dim + 1 end
  if dim < 1 or dim > input:dim() then
    error("torch.split_with_sizes dimension is out of range", 2)
  end
  local total = 0
  for i = 1, #sizes do total = total + sizes[i] end
  if total ~= input:size(dim) then
    error("torch.split_with_sizes sizes must sum to the dimension size", 2)
  end
  local pieces = {}
  local offset = 1
  for i = 1, #sizes do
    pieces[i] = input:narrow(dim, offset, sizes[i])
    offset = offset + sizes[i]
  end
  return pieces
end

function torch.renorm(input, p, dim, maxnorm)
  if not Tensor.is_tensor(input) then
    error("torch.renorm expects a tensor", 2)
  end
  local norm = input:norm(p, dim, true)
  local factor = norm:div(maxnorm):clamp_min(1):reciprocal()
  return input:mul(factor)
end

function torch.block_diag(...)
  local blocks = { ... }
  if #blocks == 1 and type(blocks[1]) == "table" and
      not Tensor.is_tensor(blocks[1]) then
    blocks = blocks[1]
  end
  if #blocks == 0 then error("block_diag expects at least one tensor", 2) end
  local rows, columns = 0, 0
  for i, block in ipairs(blocks) do
    if not Tensor.is_tensor(block) or block:dim() ~= 2 then
      error("block_diag expects 2-D tensors", 2)
    end
    rows = rows + block:size(1)
    columns = columns + block:size(2)
  end
  local result = torch.zeros(rows, columns, { dtype = blocks[1]:dtype() })
  local row, column = 0, 0
  for _, block in ipairs(blocks) do
    result:narrow(1, row + 1, block:size(1))
      :narrow(2, column + 1, block:size(2)):copy_(block)
    row = row + block:size(1)
    column = column + block:size(2)
  end
  return result
end

function torch.fmod(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.fmod expects a tensor as its first argument", 2)
  end
  return a:fmod(b)
end
function torch.atan2(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.atan2 expects a tensor as its first argument", 2)
  end
  return a:atan2(b)
end
function torch.copysign(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.copysign expects a tensor as its first argument", 2)
  end
  return a:copysign(b)
end
function torch.floor_divide(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.floor_divide expects a tensor as its first argument", 2)
  end
  return a:floor_divide(b)
end
function torch.heaviside(input, values)
  if not Tensor.is_tensor(input) then
    error("torch.heaviside expects a tensor as its first argument", 2)
  end
  return input:heaviside(values)
end
function torch.addcmul(input, first, second, value)
  if not Tensor.is_tensor(input) then
    error("torch.addcmul expects a tensor as its first argument", 2)
  end
  return input:addcmul(first, second, value)
end
function torch.addcdiv(input, first, second, value)
  if not Tensor.is_tensor(input) then
    error("torch.addcdiv expects a tensor as its first argument", 2)
  end
  return input:addcdiv(first, second, value)
end
function torch.lerp(input, end_tensor, weight)
  if not Tensor.is_tensor(input) then
    error("torch.lerp expects a tensor as its first argument", 2)
  end
  return input:lerp(end_tensor, weight)
end
function torch.logaddexp(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.logaddexp expects a tensor as its first argument", 2)
  end
  return input:logaddexp(other)
end
function torch.logaddexp2(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.logaddexp2 expects a tensor as its first argument", 2)
  end
  return input:logaddexp2(other)
end
function torch.hypot(input, other)
  if not Tensor.is_tensor(input) then
    error("torch.hypot expects a tensor as its first argument", 2)
  end
  return input:hypot(other)
end
function torch.frac(input)
  if not Tensor.is_tensor(input) then
    error("torch.frac expects a tensor", 2)
  end
  return input:frac()
end

function torch.sinc(input)
  if not Tensor.is_tensor(input) then
    error("torch.sinc expects a tensor", 2)
  end
  return input:sinc()
end

function torch.log1p(input)
  if not Tensor.is_tensor(input) then
    error("torch.log1p expects a tensor", 2)
  end
  return input:log1p()
end

function torch.square(input)
  if not Tensor.is_tensor(input) then
    error("torch.square expects a tensor", 2)
  end
  return input:square()
end

function torch.reciprocal(input)
  if not Tensor.is_tensor(input) then
    error("torch.reciprocal expects a tensor", 2)
  end
  return input:reciprocal()
end

function torch.negative(input)
  if not Tensor.is_tensor(input) then
    error("torch.negative expects a tensor", 2)
  end
  return input:neg()
end

function torch.erfcx(input)
  if not Tensor.is_tensor(input) then
    error("torch.erfcx expects a tensor", 2)
  end
  return input:erfcx()
end

function torch.relu(input)
  if not Tensor.is_tensor(input) then
    error("torch.relu expects a tensor", 2)
  end
  return input:relu()
end

function torch.sigmoid(input)
  if not Tensor.is_tensor(input) then
    error("torch.sigmoid expects a tensor", 2)
  end
  return input:sigmoid()
end

function torch.tanh(input)
  if not Tensor.is_tensor(input) then
    error("torch.tanh expects a tensor", 2)
  end
  return input:tanh()
end

function torch.exp(input)
  if not Tensor.is_tensor(input) then
    error("torch.exp expects a tensor", 2)
  end
  return input:exp()
end

function torch.log(input)
  if not Tensor.is_tensor(input) then
    error("torch.log expects a tensor", 2)
  end
  return input:log()
end

function torch.cos(input)
  if not Tensor.is_tensor(input) then
    error("torch.cos expects a tensor", 2)
  end
  return input:cos()
end

function torch.sin(input)
  if not Tensor.is_tensor(input) then
    error("torch.sin expects a tensor", 2)
  end
  return input:sin()
end

function torch.tan(input)
  if not Tensor.is_tensor(input) then
    error("torch.tan expects a tensor", 2)
  end
  return input:tan()
end

function torch.acos(input)
  if not Tensor.is_tensor(input) then
    error("torch.acos expects a tensor", 2)
  end
  return input:acos()
end

function torch.asin(input)
  if not Tensor.is_tensor(input) then
    error("torch.asin expects a tensor", 2)
  end
  return input:asin()
end

function torch.atan(input)
  if not Tensor.is_tensor(input) then
    error("torch.atan expects a tensor", 2)
  end
  return input:atan()
end

function torch.sinh(input)
  if not Tensor.is_tensor(input) then
    error("torch.sinh expects a tensor", 2)
  end
  return input:sinh()
end

function torch.cosh(input)
  if not Tensor.is_tensor(input) then
    error("torch.cosh expects a tensor", 2)
  end
  return input:cosh()
end

function torch.floor(input)
  if not Tensor.is_tensor(input) then
    error("torch.floor expects a tensor", 2)
  end
  return input:floor()
end

function torch.ceil(input)
  if not Tensor.is_tensor(input) then
    error("torch.ceil expects a tensor", 2)
  end
  return input:ceil()
end

function torch.round(input)
  if not Tensor.is_tensor(input) then
    error("torch.round expects a tensor", 2)
  end
  return input:round()
end

function torch.trunc(input)
  if not Tensor.is_tensor(input) then
    error("torch.trunc expects a tensor", 2)
  end
  return input:trunc()
end

function torch.rsqrt(input)
  if not Tensor.is_tensor(input) then
    error("torch.rsqrt expects a tensor", 2)
  end
  return input:rsqrt()
end

function torch.neg(input)
  if not Tensor.is_tensor(input) then
    error("torch.neg expects a tensor", 2)
  end
  return input:neg()
end

local function activation_functional()
  return require("torch.nn.functional")
end

function torch.relu6(input)
  if not Tensor.is_tensor(input) then
    error("torch.relu6 expects a tensor", 2)
  end
  return activation_functional().relu6(input)
end

function torch.mish(input)
  if not Tensor.is_tensor(input) then
    error("torch.mish expects a tensor", 2)
  end
  return activation_functional().mish(input)
end

function torch.mse_loss(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.mse_loss expects a tensor", 2)
  end
  return activation_functional().mse_loss(input, target, reduction)
end

function torch.l1_loss(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.l1_loss expects a tensor", 2)
  end
  return activation_functional().l1_loss(input, target, reduction)
end

function torch.smooth_l1_loss(input, target, reduction, beta)
  if not Tensor.is_tensor(input) then
    error("torch.smooth_l1_loss expects a tensor", 2)
  end
  return activation_functional().smooth_l1_loss(input, target, reduction,
    beta)
end

function torch.huber_loss(input, target, reduction, delta)
  if not Tensor.is_tensor(input) then
    error("torch.huber_loss expects a tensor", 2)
  end
  return activation_functional().huber_loss(input, target, reduction, delta)
end

function torch.hinge_embedding_loss(input, target, margin, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.hinge_embedding_loss expects a tensor", 2)
  end
  return activation_functional().hinge_embedding_loss(input, target, margin,
    reduction)
end

function torch.margin_ranking_loss(first, second, target, margin, reduction)
  if not Tensor.is_tensor(first) then
    error("torch.margin_ranking_loss expects tensors", 2)
  end
  return activation_functional().margin_ranking_loss(first, second, target,
    margin, reduction)
end

function torch.cosine_embedding_loss(first, second, target, margin, reduction)
  if not Tensor.is_tensor(first) then
    error("torch.cosine_embedding_loss expects tensors", 2)
  end
  return activation_functional().cosine_embedding_loss(first, second, target,
    margin, reduction)
end

function torch.triplet_margin_loss(anchor, positive, negative, margin, p, eps,
    reduction)
  if not Tensor.is_tensor(anchor) then
    error("torch.triplet_margin_loss expects tensors", 2)
  end
  return activation_functional().triplet_margin_loss(anchor, positive,
    negative, margin, p, eps, reduction)
end

function torch.binary_cross_entropy(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.binary_cross_entropy expects a tensor", 2)
  end
  return activation_functional().binary_cross_entropy(input, target, reduction)
end

function torch.kl_div(input, target, reduction, log_target)
  if not Tensor.is_tensor(input) then
    error("torch.kl_div expects a tensor", 2)
  end
  return activation_functional().kl_div(input, target, reduction, log_target)
end

function torch.multi_margin_loss(input, target, p, margin, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.multi_margin_loss expects a tensor", 2)
  end
  return activation_functional().multi_margin_loss(input, target, p, margin,
    reduction)
end

function torch.multilabel_margin_loss(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.multilabel_margin_loss expects a tensor", 2)
  end
  return activation_functional().multilabel_margin_loss(input, target,
    reduction)
end

function torch.gaussian_nll_loss(input, target, variance, reduction, full, eps)
  if not Tensor.is_tensor(input) then
    error("torch.gaussian_nll_loss expects a tensor", 2)
  end
  return activation_functional().gaussian_nll_loss(input, target, variance,
    reduction, full, eps)
end

function torch.triplet_margin_with_distance_loss(anchor, positive, negative,
    margin, distance, swap, reduction)
  if not Tensor.is_tensor(anchor) then
    error("torch.triplet_margin_with_distance_loss expects tensors", 2)
  end
  return activation_functional().triplet_margin_with_distance_loss(anchor,
    positive, negative, margin, distance, swap, reduction)
end

function torch.poisson_nll_loss(input, target, reduction, log_input, full,
    eps)
  if not Tensor.is_tensor(input) then
    error("torch.poisson_nll_loss expects a tensor", 2)
  end
  return activation_functional().poisson_nll_loss(input, target, reduction,
    log_input, full, eps)
end

function torch.soft_margin_loss(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.soft_margin_loss expects a tensor", 2)
  end
  return activation_functional().soft_margin_loss(input, target, reduction)
end

function torch.multilabel_soft_margin_loss(input, target, reduction)
  if not Tensor.is_tensor(input) then
    error("torch.multilabel_soft_margin_loss expects a tensor", 2)
  end
  return activation_functional().multilabel_soft_margin_loss(input, target,
    reduction)
end

function torch.dim(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.dim expects a tensor", 2)
  end
  return tensor:dim()
end

function torch.clone(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.clone expects a tensor", 2)
  end
  return tensor:clone()
end

function torch.contiguous(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.contiguous expects a tensor", 2)
  end
  return tensor:contiguous()
end

function torch.detach(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.detach expects a tensor", 2)
  end
  return tensor:detach()
end

function torch.is_contiguous(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_contiguous expects a tensor", 2)
  end
  return tensor:is_contiguous()
end

function torch.is_cuda(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_cuda expects a tensor", 2)
  end
  return tensor:is_cuda()
end

function torch.ndimension(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.ndimension expects a tensor", 2)
  end
  return tensor:dim()
end

local Device = {}
Device.__index = Device

function Device:__tostring()
  if self.index ~= nil then return self.type .. ":" .. self.index end
  return self.type
end

function Device:__eq(other)
  return type(other) == "table" and self.type == other.type and
    self.index == other.index
end

local function parse_device(value)
  if type(value) == "table" and value.type ~= nil then
    if value.type ~= "cpu" and value.type ~= "cuda" then
      error("unknown device type: " .. tostring(value.type), 3)
    end
    return setmetatable({ type = value.type, index = value.index }, Device)
  end
  if type(value) ~= "string" then
    error("device must be a string or a device object", 3)
  end
  local kind, index = value:match("^([%a_]+):?(%d*)$")
  if kind == nil then error("invalid device string: " .. value, 3) end
  if kind ~= "cpu" and kind ~= "cuda" then
    error("unknown device type: " .. kind, 3)
  end
  return setmetatable({
    type = kind,
    index = index ~= "" and tonumber(index) or nil,
  }, Device)
end

local default_device = parse_device("cpu")

function torch.device(value)
  if Tensor.is_tensor(value) then return value:device() end
  return parse_device(value)
end

function torch.set_default_device(value)
  local device = parse_device(value)
  if device.type ~= "cpu" then
    error("only the CPU device is supported by this build", 2)
  end
  default_device = device
  return device
end

function torch.get_default_device()
  return default_device
end

local flash_sdp_state = false
local mem_efficient_sdp_state = false
local math_sdp_state = true

local preferred_linalg_library_state = "default"
local preferred_blas_library_state = "default"
local cufft_plan_cache = { size = 0, max_size = 4096 }
function cufft_plan_cache.clear() cufft_plan_cache.size = 0 end

torch.backends = {
  cuda = {
    is_available = function() return false end,
    is_built = function() return false end,
    flash_sdp_enabled = function() return flash_sdp_state end,
    mem_efficient_sdp_enabled = function() return mem_efficient_sdp_state end,
    math_sdp_enabled = function() return math_sdp_state end,
    enable_flash_sdp = function(enabled)
      flash_sdp_state = enabled and true or false
    end,
    enable_mem_efficient_sdp = function(enabled)
      mem_efficient_sdp_state = enabled and true or false
    end,
    enable_math_sdp = function(enabled)
      math_sdp_state = enabled and true or false
    end,
    matmul = {
      allow_tf32 = true,
      allow_fp16_reduced_precision_reduction = true,
      allow_bf16_reduced_precision_reduction = true,
      allow_fp16_accumulation = false,
    },
    preferred_linalg_library = function(value)
      if value ~= nil then preferred_linalg_library_state = value end
      return preferred_linalg_library_state
    end,
    preferred_blas_library = function(value)
      if value ~= nil then preferred_blas_library_state = value end
      return preferred_blas_library_state
    end,
    cufft_plan_cache = cufft_plan_cache,
  },
  cudnn = {
    is_available = function() return false end,
    is_built = function() return false end,
    version = function() return nil end,
    enabled = false,
    benchmark = false,
    deterministic = false,
    benchmark_limit = 0,
    allow_tf32 = true,
  },
  mkl = {
    is_available = function() return true end,
    verbose = false,
    deterministic = false,
  },
  mkldnn = {
    is_available = function() return true end,
    enabled = true,
    deterministic = false,
  },
  openmp = { is_available = function() return true end },
}

local print_options = {
  precision = 4,
  threshold = 1000,
  edgeitems = 3,
  linewidth = 80,
  profile = "default",
  sci_mode = nil,
}

function torch.set_printoptions(options)
  if type(options) ~= "table" then
    error("torch.set_printoptions expects a table", 2)
  end
  for key, value in pairs(options) do
    if key == "precision" or key == "threshold" or key == "edgeitems" or
        key == "linewidth" then
      if type(value) ~= "number" or value < 0 then
        error("torch.set_printoptions: " .. key .. " must be non-negative", 2)
      end
      print_options[key] = value
    elseif key == "sci_mode" or key == "profile" then
      print_options[key] = value
    else
      error("torch.set_printoptions got unknown option '" .. tostring(key) .. "'",
        2)
    end
  end
end

function torch.get_printoptions()
  local copy = {}
  for key, value in pairs(print_options) do copy[key] = value end
  return copy
end

function torch.can_cast(from_dtype, to_dtype)
  local promoted = torch.promote_types(from_dtype, to_dtype)
  return torch.dtype_name(promoted) == torch.dtype_name(to_dtype)
end

function torch.is_sparse(value)
  if not Tensor.is_tensor(value) then
    error("torch.is_sparse expects a tensor", 2)
  end
  return false
end

function torch.is_pinned(value)
  if not Tensor.is_tensor(value) then
    error("torch.is_pinned expects a tensor", 2)
  end
  return false
end

function torch.is_quantized(value)
  if not Tensor.is_tensor(value) then
    error("torch.is_quantized expects a tensor", 2)
  end
  return false
end

function torch.is_meta(value)
  if not Tensor.is_tensor(value) then
    error("torch.is_meta expects a tensor", 2)
  end
  return false
end

local float32_matmul_precision = "highest"
local deterministic_algorithms = false
local deterministic_warn_only = false

function torch.set_float32_matmul_precision(precision)
  if precision ~= "highest" and precision ~= "high" and
      precision ~= "medium" then
    error("float32 matmul precision must be highest, high, or medium", 2)
  end
  float32_matmul_precision = precision
end

function torch.get_float32_matmul_precision()
  return float32_matmul_precision
end

function torch.use_deterministic_algorithms(enabled, warn_only)
  deterministic_algorithms = enabled and true or false
  deterministic_warn_only = warn_only and true or false
end

function torch.are_deterministic_algorithms_enabled()
  return deterministic_algorithms
end

function torch.is_deterministic_algorithms_warn_only_enabled()
  return deterministic_warn_only
end

function torch.set_deterministic_debug_mode(mode)
  if mode == 0 or mode == "default" then
    deterministic_algorithms = false
    deterministic_warn_only = false
  elseif mode == 1 or mode == "warn" then
    deterministic_algorithms = true
    deterministic_warn_only = true
  elseif mode == 2 or mode == "error" then
    deterministic_algorithms = true
    deterministic_warn_only = false
  else
    error("deterministic debug mode must be 0, 1, 2, default, warn, or error",
      2)
  end
end

function torch.get_deterministic_debug_mode()
  if not deterministic_algorithms then return 0 end
  if deterministic_warn_only then return 1 end
  return 2
end

local default_tensor_type = "torch.FloatTensor"

function torch.set_default_tensor_type(tensor_type)
  local mapping = {
    ["torch.FloatTensor"] = "float32",
    ["torch.DoubleTensor"] = "float64",
    ["torch.HalfTensor"] = "float16",
    ["torch.LongTensor"] = "int64",
    ["torch.IntTensor"] = "int32",
    ["torch.ByteTensor"] = "uint8",
    ["torch.BoolTensor"] = "bool",
  }
  local dtype = mapping[tensor_type]
  if dtype == nil then
    error("unsupported default tensor type: " .. tostring(tensor_type), 2)
  end
  default_tensor_type = tensor_type
  torch.set_default_dtype(dtype)
end

function torch.get_default_tensor_type()
  return default_tensor_type
end

torch.cuda = {
  is_available = function() return false end,
  is_initialized = function() return false end,
  device_count = function() return 0 end,
  current_device = function()
    error("CUDA is not available in this build", 2)
  end,
  synchronize = function()
    error("CUDA is not available in this build", 2)
  end,
  empty_cache = function() end,
  memory_allocated = function() return 0 end,
  max_memory_allocated = function() return 0 end,
  is_bf16_supported = function() return false end,
}

function torch.dtype(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.dtype expects a tensor", 2)
  end
  return tensor:dtype()
end

function torch.element_size(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.element_size expects a tensor", 2)
  end
  return tensor:element_size()
end

function torch.nbytes(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.nbytes expects a tensor", 2)
  end
  return tensor:nbytes()
end

function torch.dsplit(input, sections)
  if not Tensor.is_tensor(input) then
    error("torch.dsplit expects a tensor", 2)
  end
  return input:dsplit(sections)
end

function torch.row_stack(tensors)
  return torch.vstack(tensors)
end

function torch.hsplit(input, sections)
  if not Tensor.is_tensor(input) then
    error("torch.hsplit expects a tensor", 2)
  end
  return input:hsplit(sections)
end

function torch.vsplit(input, sections)
  if not Tensor.is_tensor(input) then
    error("torch.vsplit expects a tensor", 2)
  end
  return input:vsplit(sections)
end

function torch.softmin(input, dim)
  if not Tensor.is_tensor(input) then
    error("torch.softmin expects a tensor", 2)
  end
  return activation_functional().softmin(input, dim)
end

function torch.logsigmoid(input)
  if not Tensor.is_tensor(input) then
    error("torch.logsigmoid expects a tensor", 2)
  end
  return activation_functional().logsigmoid(input)
end

function torch.threshold(input, threshold, value, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.threshold expects a tensor", 2)
  end
  return activation_functional().threshold(input, threshold, value, inplace)
end

function torch.celu(input, alpha, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.celu expects a tensor", 2)
  end
  return activation_functional().celu(input, alpha, inplace)
end

function torch.hardtanh(input, minimum, maximum, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.hardtanh expects a tensor", 2)
  end
  return activation_functional().hardtanh(input, minimum, maximum, inplace)
end

function torch.clamp(input, minimum, maximum)
  if not Tensor.is_tensor(input) then
    error("torch.clamp expects a tensor", 2)
  end
  if maximum == nil then return input:clamp_min(minimum) end
  if minimum == nil then return input:clamp_max(maximum) end
  return input:clamp(minimum, maximum)
end

function torch.signbit(input)
  if not Tensor.is_tensor(input) then
    error("torch.signbit expects a tensor", 2)
  end
  return input:signbit()
end

function torch.ldexp(input, exponent)
  if not Tensor.is_tensor(input) then
    error("torch.ldexp expects a tensor", 2)
  end
  return input:ldexp(exponent)
end

function torch.frexp(input)
  if not Tensor.is_tensor(input) then
    error("torch.frexp expects a tensor", 2)
  end
  return input:frexp()
end

function torch.logsumexp(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.logsumexp expects a tensor", 2)
  end
  if dim == nil then
    error("torch.logsumexp expects a dimension", 2)
  end
  return t:logsumexp(dim, keepdim)
end
torch.matmul = function(a, b) return a:matmul(b) end
torch.mm = function(a, b) return a:mm(b) end
torch.bmm = function(a, b) return a:bmm(b) end
torch.dot = function(a, b) return a:dot(b) end
torch.sum = function(t, dim, keepdim) return t:sum(dim, keepdim) end
torch.mean = function(t, dim, keepdim) return t:mean(dim, keepdim) end

torch.var_mean = function(t, dim, unbiased, keepdim)
  return t:var_mean(dim, unbiased, keepdim)
end
torch.std_mean = function(t, dim, unbiased, keepdim)
  return t:std_mean(dim, unbiased, keepdim)
end
torch.nextafter = function(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.nextafter expects a tensor", 2)
  end
  return a:nextafter(b)
end

torch.remainder = function(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.remainder expects a tensor", 2)
  end
  return a:remainder(b)
end
torch.cov = function(input, correction)
  if not Tensor.is_tensor(input) then
    error("torch.cov expects a tensor", 2)
  end
  if input:dim() ~= 2 then
    error("torch.cov expects a 2-D tensor", 2)
  end
  correction = correction or 1
  local count = input:size(2)
  if count - correction <= 0 then
    error("torch.cov correction must be smaller than the observation count",
      2)
  end
  local centered = input:sub(input:mean(2, true))
  return centered:matmul(centered:t()):div(count - correction)
end
torch.corrcoef = function(input)
  if not Tensor.is_tensor(input) then
    error("torch.corrcoef expects a tensor", 2)
  end
  local covariance = torch.cov(input)
  local deviations = covariance:diag():sqrt()
  return covariance:div(deviations:outer(deviations))
end
torch.prod = function(t, dim, keepdim) return t:prod(dim, keepdim) end
torch.max = function(t, dim, keepdim) return t:max(dim, keepdim) end
torch.min = function(t, dim, keepdim) return t:min(dim, keepdim) end
function torch.amin(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.amin expects a tensor", 2)
  end
  return t:amin(dim, keepdim)
end
function torch.amax(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.amax expects a tensor", 2)
  end
  return t:amax(dim, keepdim)
end
torch.argmax = function(t, dim, keepdim) return t:argmax(dim, keepdim) end
torch.argmin = function(t, dim, keepdim) return t:argmin(dim, keepdim) end
torch.transpose = function(t, d1, d2) return t:transpose(d1, d2) end
function torch.swapaxes(input, dim0, dim1)
  if not Tensor.is_tensor(input) then
    error("torch.swapaxes expects a tensor", 2)
  end
  return input:swapaxes(dim0, dim1)
end
function torch.moveaxis(input, source, destination)
  if not Tensor.is_tensor(input) then
    error("torch.moveaxis expects a tensor", 2)
  end
  return input:moveaxis(source, destination)
end
torch.movedim = torch.moveaxis

local function atleast_rank(rank, tensors)
  local result = {}
  for i = 1, #tensors do
    local tensor = tensors[i]
    if not Tensor.is_tensor(tensor) then
      error("atleast_* expects tensors", 2)
    end
    if tensor:dim() >= rank then
      result[i] = tensor
    else
      local shape = {}
      if rank == 1 then
        shape = { 1 }
      elseif rank == 2 then
        if tensor:dim() == 0 then
          shape = { 1, 1 }
        else
          shape = { 1, tensor:size(1) }
        end
      else
        if tensor:dim() == 0 then
          shape = { 1, 1, 1 }
        elseif tensor:dim() == 1 then
          shape = { 1, tensor:size(1), 1 }
        else
          shape = { tensor:size(1), tensor:size(2), 1 }
        end
      end
      result[i] = tensor:reshape(shape)
    end
  end
  return unpack(result)
end

function torch.atleast_1d(...) return atleast_rank(1, { ... }) end
function torch.atleast_2d(...) return atleast_rank(2, { ... }) end
function torch.atleast_3d(...) return atleast_rank(3, { ... }) end
torch.reshape = function(t, ...) return t:reshape(...) end
function torch.clamp_min(input, minimum)
  if not Tensor.is_tensor(input) then
    error("torch.clamp_min expects a tensor", 2)
  end
  return input:clamp_min(minimum)
end
function torch.clamp_max(input, maximum)
  if not Tensor.is_tensor(input) then
    error("torch.clamp_max expects a tensor", 2)
  end
  return input:clamp_max(maximum)
end
function torch.logit(input, eps)
  if not Tensor.is_tensor(input) then
    error("torch.logit expects a tensor", 2)
  end
  return input:logit(eps)
end
function torch.softplus(input, beta, threshold)
  if not Tensor.is_tensor(input) then
    error("torch.softplus expects a tensor", 2)
  end
  return input:softplus(beta, threshold)
end
function torch.elu(input, alpha)
  if not Tensor.is_tensor(input) then
    error("torch.elu expects a tensor", 2)
  end
  return input:elu(alpha)
end
function torch.selu(input)
  if not Tensor.is_tensor(input) then
    error("torch.selu expects a tensor", 2)
  end
  return input:selu()
end
function torch.silu(input)
  if not Tensor.is_tensor(input) then
    error("torch.silu expects a tensor", 2)
  end
  return input:silu()
end
function torch.gelu(input, approximate)
  if not Tensor.is_tensor(input) then
    error("torch.gelu expects a tensor", 2)
  end
  return input:gelu(approximate)
end
function torch.deg2rad(input)
  if not Tensor.is_tensor(input) then
    error("torch.deg2rad expects a tensor", 2)
  end
  return input:deg2rad()
end
function torch.rad2deg(input)
  if not Tensor.is_tensor(input) then
    error("torch.rad2deg expects a tensor", 2)
  end
  return input:rad2deg()
end
function torch.softsign(input)
  if not Tensor.is_tensor(input) then
    error("torch.softsign expects a tensor", 2)
  end
  return input:softsign()
end
function torch.hardsigmoid(input)
  if not Tensor.is_tensor(input) then
    error("torch.hardsigmoid expects a tensor", 2)
  end
  return input:hardsigmoid()
end
function torch.hardswish(input)
  if not Tensor.is_tensor(input) then
    error("torch.hardswish expects a tensor", 2)
  end
  return input:hardswish()
end
torch.expm1 = function(t) return t:expm1() end
torch.exp2 = function(t)
  if not Tensor.is_tensor(t) then
    error("torch.exp2 expects a tensor", 2)
  end
  return t:exp2()
end

-- functional helpers that are defined further below but reused by the
-- Tensor method aliases registered here
local binary_wrappers = {}

-- Functional forms for the unary Tensor methods that were only reachable as
-- methods (PyTorch exposes both spellings).
local function unary_wrapper(name)
  return function(t)
    if not Tensor.is_tensor(t) then
      error("torch." .. name .. " expects a tensor", 2)
    end
    return t[name](t)
  end
end

for _, name in ipairs({
  "neg", "rsqrt", "sin", "cos", "tan", "asin", "acos", "atan",
  "sinh", "cosh", "floor", "ceil", "round", "trunc", "sign",
}) do
  torch[name] = unary_wrapper(name)
end

local function tensor_binary_wrapper(name)
  return function(left, right)
    if not Tensor.is_tensor(left) then
      error("torch." .. name .. " expects a tensor", 2)
    end
    return left[name](left, right)
  end
end

for _, name in ipairs({
  "eq", "ne", "lt", "le", "gt", "ge",
  "logical_and", "logical_or", "logical_xor", "maximum", "minimum",
}) do
  binary_wrappers[name] = tensor_binary_wrapper(name)
  torch[name] = binary_wrappers[name]
end

torch.clone = unary_wrapper("clone")
torch.detach = unary_wrapper("detach")
torch.logical_not = unary_wrapper("logical_not")

torch.all = function(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.all expects a tensor", 2)
  end
  return t:all(dim, keepdim)
end

torch.any = function(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.any expects a tensor", 2)
  end
  return t:any(dim, keepdim)
end

torch.cumsum = function(t, dim)
  if not Tensor.is_tensor(t) then
    error("torch.cumsum expects a tensor", 2)
  end
  return t:cumsum(dim)
end

torch.cumprod = function(t, dim)
  if not Tensor.is_tensor(t) then
    error("torch.cumprod expects a tensor", 2)
  end
  return t:cumprod(dim)
end

torch.std = function(t, dim, unbiased, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.std expects a tensor", 2)
  end
  return t:std(dim, unbiased, keepdim)
end

torch.var = function(t, dim, unbiased, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.var expects a tensor", 2)
  end
  return t:var(dim, unbiased, keepdim)
end

torch.inverse = unary_wrapper("inverse")
torch.det = unary_wrapper("det")
torch.slogdet = unary_wrapper("slogdet")
torch.matrix_exp = unary_wrapper("matrix_exp")
torch.svdvals = unary_wrapper("svdvals")

torch.select = function(t, dim, index)
  if not Tensor.is_tensor(t) then
    error("torch.select expects a tensor", 2)
  end
  return t:select(dim, index)
end

torch.pinv = function(t, opts)
  if not Tensor.is_tensor(t) then
    error("torch.pinv expects a tensor", 2)
  end
  return t:pinv(opts)
end

torch.matrix_power = function(t, exponent)
  if not Tensor.is_tensor(t) then
    error("torch.matrix_power expects a tensor", 2)
  end
  return t:matrix_power(exponent)
end

torch.vecdot = function(left, right, dim)
  if not Tensor.is_tensor(left) or not Tensor.is_tensor(right) then
    error("torch.vecdot expects two tensors", 2)
  end
  return left:vecdot(right, dim)
end

torch.norm = function(t, p, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.norm expects a tensor", 2)
  end
  return t:norm(p, dim, keepdim)
end
torch.log2 = function(t) return t:log2() end
torch.log10 = function(t) return t:log10() end
torch.erf = function(t) return t:erf() end
torch.erfc = function(t) return t:erfc() end
torch.erfinv = function(t) return t:erfinv() end
torch.i0 = function(t) return t:i0() end
torch.i0e = function(t) return t:i0e() end
torch.i1 = function(t) return t:i1() end
torch.i1e = function(t) return t:i1e() end
torch.bessel_j0 = function(t) return t:bessel_j0() end
torch.bessel_j1 = function(t) return t:bessel_j1() end
torch.bessel_y0 = function(t) return t:bessel_y0() end
torch.bessel_y1 = function(t) return t:bessel_y1() end
torch.modified_bessel_k0 = function(t) return t:modified_bessel_k0() end
torch.modified_bessel_k1 = function(t) return t:modified_bessel_k1() end
torch.spherical_bessel_j0 = function(t) return t:spherical_bessel_j0() end
function torch.polygamma(order, input)
  if not Tensor.is_tensor(input) then
    error("torch.polygamma expects a tensor as its second argument", 2)
  end
  return input:polygamma(order)
end
function torch.mvlgamma(input, order)
  if not Tensor.is_tensor(input) then
    error("torch.mvlgamma expects a tensor as its first argument", 2)
  end
  return input:mvlgamma(order)
end
function torch.igamma(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.igamma expects a tensor as its first argument", 2)
  end
  return a:igamma(b)
end
function torch.igammac(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.igammac expects a tensor as its first argument", 2)
  end
  return a:igammac(b)
end
torch.lgamma = function(t) return t:lgamma() end
torch.digamma = function(t) return t:digamma() end
torch.ndtr = function(t) return t:ndtr() end
torch.log_ndtr = function(t) return t:log_ndtr() end
torch.ndtri = function(t) return t:ndtri() end
torch.sqrt = function(t) return t:sqrt() end
torch.abs = function(t) return t:abs() end
torch.absolute = torch.abs

-- Trapezoidal integration. `x` may be a tensor of sample positions; when it
-- is omitted, `dx` (default 1) is the uniform spacing. `opts` accepts `dim`
-- and `dx`, and the integrated dimension defaults to the last one.
function torch.trapz(y, x, opts)
  return torch.trapezoid(y, x, opts)
end

function torch.trapezoid(y, x, opts)
  if not Tensor.is_tensor(y) then
    error("torch.trapezoid expects a tensor as its first argument", 2)
  end
  if x ~= nil and not Tensor.is_tensor(x) then
    if type(x) == "table" and opts == nil then
      opts, x = x, nil
    else
      error("torch.trapezoid x must be a Tensor or nil", 2)
    end
  end
  return y:trapezoid(x, opts)
end


function torch.logical_not(a)
  if not Tensor.is_tensor(a) then
    error("torch.logical_not expects a tensor", 2)
  end
  return a:logical_not()
end

-- logical_and/logical_or: the Tensor methods take a Tensor or a boolean; the
-- torch-level forms follow PyTorch and read any other operand as "nonzero"
-- (e.g. torch.logical_and(t, 1)). logical_xor likewise accepts any number.
torch.logical_and = function(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.logical_and expects a tensor", 2)
  end
  if type(b) == "number" then
    b = b ~= 0
  end
  return a:logical_and(b)
end

torch.logical_or = function(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.logical_or expects a tensor", 2)
  end
  if type(b) == "number" then
    b = b ~= 0
  end
  return a:logical_or(b)
end

-- XOR is built from AND/OR/NOT so it stays dtype-agnostic (integers and
-- floats are read as "nonzero" like PyTorch), while the logical methods only
-- accept bool tensors.
function torch.logical_xor(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.logical_xor expects a tensor", 2)
  end
  local right
  if Tensor.is_tensor(b) then
    right = b:ne(0)
  elseif type(b) == "number" or type(b) == "boolean" then
    right = b ~= 0
  else
    error("torch.logical_xor expects a Tensor or a number", 2)
  end
  local left = a:ne(0)
  return left:logical_or(right):logical_and(
    left:logical_and(right):logical_not())
end

function torch.eq(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.eq expects a tensor", 2)
  end
  return a:eq(b)
end

function torch.gt(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.gt expects a tensor", 2)
  end
  return a:gt(b)
end

function torch.lt(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.lt expects a tensor", 2)
  end
  return a:lt(b)
end

function torch.ge(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.ge expects a tensor", 2)
  end
  return a:ge(b)
end

function torch.le(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.le expects a tensor", 2)
  end
  return a:le(b)
end

function torch.ne(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.ne expects a tensor", 2)
  end
  return a:ne(b)
end

function torch.greater(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.greater expects a tensor", 2)
  end
  return a:gt(b)
end

function torch.less(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.less expects a tensor", 2)
  end
  return a:lt(b)
end

function torch.greater_equal(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.greater_equal expects a tensor", 2)
  end
  return a:ge(b)
end

function torch.less_equal(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.less_equal expects a tensor", 2)
  end
  return a:le(b)
end

function torch.not_equal(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.not_equal expects a tensor", 2)
  end
  return a:ne(b)
end

function torch.equal(a, b)
  return a:equal(b)
end

function torch.allclose(a, b, rtol, atol, equal_nan)
  return a:allclose(b, rtol, atol, equal_nan)
end

function torch.isclose(a, b, rtol, atol, equal_nan)
  if not Tensor.is_tensor(a) then
    error("torch.isclose expects a tensor as its first argument", 2)
  end
  return a:isclose(b, rtol, atol, equal_nan)
end

-- NaN / Inf predicates -------------------------------------------------------

function torch.isnan(t)
  if not Tensor.is_tensor(t) then
    error("torch.isnan expects a tensor", 2)
  end
  return t:isnan()
end

function torch.isinf(t)
  if not Tensor.is_tensor(t) then
    error("torch.isinf expects a tensor", 2)
  end
  return t:isinf()
end

function torch.isfinite(t)
  if not Tensor.is_tensor(t) then
    error("torch.isfinite expects a tensor", 2)
  end
  return t:isfinite()
end

function torch.isposinf(t)
  if not Tensor.is_tensor(t) then
    error("torch.isposinf expects a tensor", 2)
  end
  return t:isposinf()
end

function torch.isneginf(t)
  if not Tensor.is_tensor(t) then
    error("torch.isneginf expects a tensor", 2)
  end
  return t:isneginf()
end

function torch.nan_to_num(t, nan, posinf, neginf)
  if not Tensor.is_tensor(t) then
    error("torch.nan_to_num expects a tensor", 2)
  end
  return t:nan_to_num(nan, posinf, neginf)
end

function torch.nan_to_num_(t, nan, posinf, neginf)
  if not Tensor.is_tensor(t) then
    error("torch.nan_to_num_ expects a tensor", 2)
  end
  return t:nan_to_num_(nan, posinf, neginf)
end

-- Reductions -----------------------------------------------------------------

function torch.aminmax(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.aminmax expects a tensor", 2)
  end
  return t:aminmax(dim, keepdim)
end

function torch.count_nonzero(t, dim)
  if not Tensor.is_tensor(t) then
    error("torch.count_nonzero expects a tensor", 2)
  end
  return t:count_nonzero(dim)
end

function torch.nansum(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nansum expects a tensor", 2)
  end
  return t:nansum(dim, keepdim)
end

function torch.nanprod(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanprod expects a tensor", 2)
  end
  return t:nanprod(dim, keepdim)
end

function torch.nanargmax(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanargmax expects a tensor", 2)
  end
  return t:nanargmax(dim, keepdim)
end

function torch.nanargmin(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanargmin expects a tensor", 2)
  end
  return t:nanargmin(dim, keepdim)
end

function torch.nancumsum(t, dim)
  if not Tensor.is_tensor(t) then
    error("torch.nancumsum expects a tensor", 2)
  end
  return t:nancumsum(dim)
end

function torch.nancumprod(t, dim)
  if not Tensor.is_tensor(t) then
    error("torch.nancumprod expects a tensor", 2)
  end
  return t:nancumprod(dim)
end

function torch.nanmean(t, dim, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanmean expects a tensor", 2)
  end
  return t:nanmean(dim, keepdim)
end

function torch.nanvar(t, dim, unbiased, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanvar expects a tensor", 2)
  end
  return t:nanvar(dim, unbiased, keepdim)
end

function torch.nanstd(t, dim, unbiased, keepdim)
  if not Tensor.is_tensor(t) then
    error("torch.nanstd expects a tensor", 2)
  end
  return t:nanstd(dim, unbiased, keepdim)
end

-- neural-network primitives -------------------------------------------------

local function as_pair(value, name)
  if value == nil then
    return 1, 1
  end
  if type(value) == "number" then
    return value, value
  end
  if type(value) == "table" and #value == 2 then
    return value[1], value[2]
  end
  error(name .. " must be a number or a {height, width} table", 3)
end

local reduction_codes = { none = 0, mean = 1, sum = 2 }

local function reduction_code(value)
  if value == nil then
    return 1
  end
  if type(value) == "number" then
    if value >= 0 and value <= 2 then
      return value
    end
    error("reduction must be 0 (none), 1 (mean) or 2 (sum)", 3)
  end
  local code = reduction_codes[value]
  if code == nil then
    error("unknown reduction '" .. tostring(value) .. "'", 3)
  end
  return code
end

function torch.softmax(input, dim)
  return input:softmax(dim)
end

function torch.log_softmax(input, dim)
  return input:log_softmax(dim)
end

function torch.conv2d(input, weight, bias, stride, padding, dilation, groups)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(weight) then
    error("torch.conv2d expects input and weight tensors", 2)
  end
  local stride_h, stride_w = as_pair(stride or 1, "stride")
  local pad_h, pad_w = as_pair(padding or 0, "padding")
  local dilation_h, dilation_w = as_pair(dilation or 1, "dilation")
  local bias_pointer = nil
  if bias ~= nil and bias ~= false then
    if not Tensor.is_tensor(bias) then
      error("torch.conv2d: bias must be a Tensor or nil", 2)
    end
    bias_pointer = bias.h
  end
  return Tensor._wrap(lib.lt_conv2d(
    input.h, weight.h, bias_pointer,
    stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
    groups or 1))
end

function torch.conv_transpose2d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(weight) then
    error("torch.conv_transpose2d expects input and weight tensors", 2)
  end
  local stride_h, stride_w = as_pair(stride or 1, "stride")
  local pad_h, pad_w = as_pair(padding or 0, "padding")
  local output_pad_h, output_pad_w = as_pair(output_padding or 0,
    "output_padding")
  local dilation_h, dilation_w = as_pair(dilation or 1, "dilation")
  local bias_pointer = nil
  if bias ~= nil and bias ~= false then
    if not Tensor.is_tensor(bias) then
      error("torch.conv_transpose2d: bias must be a Tensor or nil", 2)
    end
    bias_pointer = bias.h
  end
  return Tensor._wrap(lib.lt_conv_transpose2d(
    input.h, weight.h, bias_pointer,
    stride_h, stride_w, pad_h, pad_w, output_pad_h, output_pad_w,
    dilation_h, dilation_w, groups or 1))
end

function torch.max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode)
  if not Tensor.is_tensor(input) then
    error("torch.max_pool2d expects a Tensor", 2)
  end
  local kernel_h, kernel_w = as_pair(kernel_size, "kernel_size")
  local stride_h, stride_w = as_pair(stride or kernel_size, "stride")
  local pad_h, pad_w = as_pair(padding or 0, "padding")
  local dilation_h, dilation_w = as_pair(dilation or 1, "dilation")
  return Tensor._wrap(lib.lt_max_pool2d(
    input.h,
    kernel_h, kernel_w, stride_h, stride_w,
    pad_h, pad_w, dilation_h, dilation_w,
    ceil_mode and 1 or 0))
end

function torch.avg_pool2d(input, kernel_size, stride, padding, ceil_mode, count_include_pad)
  if not Tensor.is_tensor(input) then
    error("torch.avg_pool2d expects a Tensor", 2)
  end
  local kernel_h, kernel_w = as_pair(kernel_size, "kernel_size")
  local stride_h, stride_w = as_pair(stride or kernel_size, "stride")
  local pad_h, pad_w = as_pair(padding or 0, "padding")
  if count_include_pad == nil then
    count_include_pad = true
  end
  return Tensor._wrap(lib.lt_avg_pool2d(
    input.h, kernel_h, kernel_w, stride_h, stride_w,
    pad_h, pad_w, ceil_mode and 1 or 0, count_include_pad and 1 or 0))
end

local function shape_cdata(shape)
  local array = ffi.new("int64_t[?]", #shape)
  for i = 1, #shape do
    array[i - 1] = shape[i]
  end
  return array, #shape
end

function torch.linear(input, weight, bias)
  return require("torch.nn.functional").linear(input, weight, bias)
end

function torch.fold(input, output_size, kernel_size, dilation, padding, stride)
  return require("torch.nn.functional").fold(input, output_size, kernel_size,
    dilation, padding, stride)
end

function torch.conv1d(input, weight, bias, stride, padding, dilation, groups)
  return require("torch.nn.functional").conv1d(input, weight, bias, stride,
    padding, dilation, groups)
end

function torch.conv3d(input, weight, bias, stride, padding, dilation, groups)
  return require("torch.nn.functional").conv3d(input, weight, bias, stride,
    padding, dilation, groups)
end

function torch.conv_transpose3d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  return require("torch.nn.functional").conv_transpose3d(input, weight, bias,
    stride, padding, output_padding, groups, dilation)
end

function torch.conv_transpose1d(input, weight, bias, stride, padding,
    output_padding, groups, dilation)
  return require("torch.nn.functional").conv_transpose1d(input, weight, bias,
    stride, padding, output_padding, groups, dilation)
end

function torch.embedding_bag(input, weight, offsets, max_norm, norm_type,
    scale_grad_by_freq, mode, sparse, per_sample_weights, include_last_offset,
    padding_idx)
  return require("torch.nn.functional").embedding_bag(input, weight, offsets,
    max_norm, norm_type, scale_grad_by_freq, mode, sparse, per_sample_weights,
    include_last_offset, padding_idx)
end

function torch.max_pool1d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  return require("torch.nn.functional").max_pool1d_with_indices(input,
    kernel_size, stride, padding, dilation, ceil_mode)
end

function torch.max_pool2d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  return require("torch.nn.functional").max_pool2d_with_indices(input,
    kernel_size, stride, padding, dilation, ceil_mode)
end

function torch.max_pool3d_with_indices(input, kernel_size, stride, padding,
    dilation, ceil_mode)
  return require("torch.nn.functional").max_pool3d_with_indices(input,
    kernel_size, stride, padding, dilation, ceil_mode)
end

function torch.affine_grid(theta, size, align_corners)
  return require("torch.nn.functional").affine_grid(theta, size,
    align_corners)
end

function torch.local_response_norm(input, size, alpha, beta, k)
  return require("torch.nn.functional").local_response_norm(input, size,
    alpha, beta, k)
end

function torch.leaky_relu(input, negative_slope, inplace)
  return require("torch.nn.functional").leaky_relu(input, negative_slope,
    inplace)
end

function torch.prelu(input, weight)
  return require("torch.nn.functional").prelu(input, weight)
end

function torch.rrelu(input, lower, upper, training, inplace)
  return require("torch.nn.functional").rrelu(input, lower, upper, training,
    inplace)
end

function torch.circular_pad(input, pad)
  return require("torch.nn.functional").circular_pad(input, pad)
end

function torch.softmax2d(input)
  return require("torch.nn.functional").softmax2d(input)
end

function torch.hardshrink(input, lambd)
  return require("torch.nn.functional").hardshrink(input, lambd)
end

function torch.softshrink(input, lambd)
  return require("torch.nn.functional").softshrink(input, lambd)
end

function torch.tanhshrink(input)
  return require("torch.nn.functional").tanhshrink(input)
end

function torch.glu(input, dim)
  return require("torch.nn.functional").glu(input, dim)
end

function torch.rms_norm(input, normalized_shape, weight, eps)
  return require("torch.nn.functional").rms_norm(input, normalized_shape,
    weight, eps)
end

function torch.gumbel_softmax(logits, tau, hard, dim)
  return require("torch.nn.functional").gumbel_softmax(logits, tau, hard, dim)
end

function torch.lp_pool1d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  return require("torch.nn.functional").lp_pool1d(input, norm_type,
    kernel_size, stride, padding, ceil_mode)
end

function torch.lp_pool2d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  return require("torch.nn.functional").lp_pool2d(input, norm_type,
    kernel_size, stride, padding, ceil_mode)
end

function torch.lp_pool3d(input, norm_type, kernel_size, stride, padding,
    ceil_mode)
  return require("torch.nn.functional").lp_pool3d(input, norm_type,
    kernel_size, stride, padding, ceil_mode)
end

function torch.scaled_dot_product_attention(query, key, value, opts)
  return require("torch.nn.functional").scaled_dot_product_attention(query,
    key, value, opts)
end

function torch.upsample(input, size, scale_factor, mode, align_corners)
  return require("torch.nn.functional").upsample(input, size, scale_factor,
    mode, align_corners)
end

function torch.ctc_loss(log_probs, targets, input_lengths, target_lengths,
    blank, reduction, zero_infinity)
  return require("torch.nn.functional").ctc_loss(log_probs, targets,
    input_lengths, target_lengths, blank, reduction, zero_infinity)
end

function torch.multi_head_attention_forward(query, key, value, embed_dim,
    num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v, add_zero_attn,
    dropout_p, out_proj_weight, out_proj_bias, training, key_padding_mask,
    need_weights, attn_mask, use_separate_proj_weight, q_proj_weight,
    k_proj_weight, v_proj_weight, static_k, static_v, average_attn_weights)
  return require("torch.nn.functional").multi_head_attention_forward(query, key,
    value, embed_dim, num_heads, in_proj_weight, in_proj_bias, bias_k, bias_v,
    add_zero_attn, dropout_p, out_proj_weight, out_proj_bias, training,
    key_padding_mask, need_weights, attn_mask, use_separate_proj_weight,
    q_proj_weight, k_proj_weight, v_proj_weight, static_k, static_v,
    average_attn_weights)
end

function torch.unflatten(input, dim, sizes)
  return require("torch.nn.functional").unflatten(input, dim, sizes)
end

function torch.fractional_max_pool2d(input, output_size, random_samples)
  return require("torch.nn.functional").fractional_max_pool2d(input,
    output_size, random_samples)
end

function torch.fractional_max_pool3d(input, output_size, random_samples)
  return require("torch.nn.functional").fractional_max_pool3d(input,
    output_size, random_samples)
end

function torch.batch_norm(input, running_mean, running_var, weight, bias,
    training, momentum, eps)
  return require("torch.nn.functional").batch_norm(input, running_mean,
    running_var, weight, bias, training, momentum, eps)
end

function torch.group_norm(input, num_groups, weight, bias, eps)
  return require("torch.nn.functional").group_norm(input, num_groups, weight,
    bias, eps)
end

function torch.instance_norm(input, running_mean, running_var, weight, bias,
    use_input_stats, momentum, eps)
  return require("torch.nn.functional").instance_norm(input, running_mean,
    running_var, weight, bias, use_input_stats, momentum, eps)
end

function torch.normalize(input, p, dim, eps)
  return require("torch.nn.functional").normalize(input, p, dim, eps)
end

function torch.grid_sample(input, grid, mode, padding_mode, align_corners)
  return require("torch.nn.functional").grid_sample(input, grid, mode,
    padding_mode, align_corners)
end

function torch.upsample_nearest(input, size, scale_factor)
  return require("torch.nn.functional").upsample_nearest(input, size,
    scale_factor)
end

function torch.upsample_bilinear(input, size, scale_factor, align_corners)
  return require("torch.nn.functional").upsample_bilinear(input, size,
    scale_factor, align_corners)
end

function torch.upsample_bicubic(input, size, scale_factor, align_corners)
  return require("torch.nn.functional").upsample_bicubic(input, size,
    scale_factor, align_corners)
end

function torch.adaptive_avg_pool1d(input, output_size)
  return require("torch.nn.functional").adaptive_avg_pool1d(input, output_size)
end

function torch.adaptive_avg_pool3d(input, output_size)
  return require("torch.nn.functional").adaptive_avg_pool3d(input, output_size)
end

function torch.adaptive_max_pool1d(input, output_size, return_indices)
  return require("torch.nn.functional").adaptive_max_pool1d(input, output_size,
    return_indices)
end

function torch.adaptive_max_pool3d(input, output_size, return_indices)
  return require("torch.nn.functional").adaptive_max_pool3d(input, output_size,
    return_indices)
end

function torch.max_pool3d(input, kernel_size, stride, padding, dilation,
    ceil_mode, return_indices)
  return require("torch.nn.functional").max_pool3d(input, kernel_size, stride,
    padding, dilation, ceil_mode, return_indices)
end

function torch.adaptive_avg_pool2d(input, output_size)
  return require("torch.nn.functional").adaptive_avg_pool2d(input, output_size)
end

function torch.adaptive_max_pool2d(input, output_size, return_indices)
  return require("torch.nn.functional").adaptive_max_pool2d(input, output_size,
    return_indices)
end

function torch.upsample_linear1d(input, size, scale_factor, align_corners)
  return require("torch.nn.functional").upsample_linear1d(input, size,
    scale_factor, align_corners)
end

function torch.upsample_trilinear3d(input, size, scale_factor, align_corners)
  return require("torch.nn.functional").upsample_trilinear3d(input, size,
    scale_factor, align_corners)
end

function torch.avg_pool1d(input, kernel_size, stride, padding, ceil_mode,
    count_include_pad)
  return require("torch.nn.functional").avg_pool1d(input, kernel_size, stride,
    padding, ceil_mode, count_include_pad)
end

function torch.avg_pool3d(input, kernel_size, stride, padding, ceil_mode,
    count_include_pad, divisor_override)
  return require("torch.nn.functional").avg_pool3d(input, kernel_size, stride,
    padding, ceil_mode, count_include_pad, divisor_override)
end

function torch.max_pool1d(input, kernel_size, stride, padding, dilation,
    ceil_mode, return_indices)
  return require("torch.nn.functional").max_pool1d(input, kernel_size, stride,
    padding, dilation, ceil_mode, return_indices)
end

function torch.max_unpool1d(input, indices, output_size, kernel_size, stride,
    padding)
  return require("torch.nn.functional").max_unpool1d(input, indices,
    output_size, kernel_size, stride, padding)
end

function torch.max_unpool2d(input, indices, output_size, kernel_size, stride,
    padding)
  return require("torch.nn.functional").max_unpool2d(input, indices,
    output_size, kernel_size, stride, padding)
end

function torch.max_unpool3d(input, indices, output_size, kernel_size, stride,
    padding)
  return require("torch.nn.functional").max_unpool3d(input, indices,
    output_size, kernel_size, stride, padding)
end

function torch.embedding(weight, indices)
  if not Tensor.is_tensor(weight) or not Tensor.is_tensor(indices) then
    error("torch.embedding expects weight and indices tensors", 2)
  end
  -- Embedding indices are 1-based at the Lua surface.
  local zero_based = indices:to(torch.int64):sub(1)
  return Tensor._wrap(lib.lt_embedding(weight.h, zero_based.h))
end

function torch.layer_norm(input, normalized_shape, weight, bias, eps)
  if not Tensor.is_tensor(input) then
    error("torch.layer_norm expects a Tensor input", 2)
  end
  local shape
  if type(normalized_shape) == "number" then
    shape = { normalized_shape }
  elseif type(normalized_shape) == "table" then
    shape = normalized_shape
  else
    error("torch.layer_norm: normalized_shape must be a number or table", 2)
  end
  local weight_pointer = nil
  if weight ~= nil then
    if not Tensor.is_tensor(weight) then
      error("torch.layer_norm: weight must be a Tensor or nil", 2)
    end
    weight_pointer = weight.h
  end
  local bias_pointer = nil
  if bias ~= nil then
    if not Tensor.is_tensor(bias) then
      error("torch.layer_norm: bias must be a Tensor or nil", 2)
    end
    bias_pointer = bias.h
  end
  local array, ndim = shape_cdata(shape)
  return Tensor._wrap(lib.lt_layer_norm(
    input.h, weight_pointer, bias_pointer, ndim, array, eps or 1e-5))
end

function torch.cross_entropy(input, target, reduction)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(target) then
    error("torch.cross_entropy expects input and target tensors", 2)
  end
  -- Class labels are 1-based at the Lua surface; ATen expects 0-based targets.
  local zero_based = target:to(torch.int64):sub(1)
  local code = reduction_code(reduction)
  local dtype = input:dtype_id()
  local sizes = input:sizes()
  local class_count = #sizes >= 2 and sizes[2] or 0
  if input:dim() == 2 and target:dim() == 1 and
    (code == 1 or code == 2) and (dtype == 0 or dtype == 1) and
    class_count <= 4096 then
    local fused = lib.lt_fused_cross_entropy(input.h, zero_based.h, code)
    if fused ~= nil then
      return Tensor._wrap(fused)
    end
  end
  return Tensor._wrap(lib.lt_cross_entropy(input.h, zero_based.h, code))
end

function torch.nll_loss(input, target, reduction)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(target) then
    error("torch.nll_loss expects input and target tensors", 2)
  end
  local zero_based = target:to(torch.int64):sub(1)
  return Tensor._wrap(lib.lt_nll_loss(input.h, zero_based.h, reduction_code(reduction)))
end

function torch.binary_cross_entropy_with_logits(input, target, reduction)
  if not Tensor.is_tensor(input) or not Tensor.is_tensor(target) then
    error("torch.binary_cross_entropy_with_logits expects two tensors", 2)
  end
  return Tensor._wrap(lib.lt_binary_cross_entropy_with_logits(
    input.h, target.h, reduction_code(reduction)))
end

function torch.uniform_(tensor, low, high)
  if not Tensor.is_tensor(tensor) then
    error("torch.uniform_ expects a Tensor", 2)
  end
  return tensor:uniform_(low, high)
end

-- sorting, selection, gather/scatter ----------------------------------------

function torch.sort(tensor, dim, descending)
  return tensor:sort(dim, descending)
end

function torch.argsort(tensor, dim, descending)
  if not Tensor.is_tensor(tensor) then
    error("torch.argsort expects a tensor", 2)
  end
  return tensor:argsort(dim, descending)
end

function torch.diff(tensor, n, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.diff expects a tensor", 2)
  end
  return tensor:diff(n, dim)
end

function torch.roll(tensor, shifts, dims)
  if not Tensor.is_tensor(tensor) then
    error("torch.roll expects a tensor", 2)
  end
  return tensor:roll(shifts, dims)
end

function torch.tile(tensor, reps)
  if not Tensor.is_tensor(tensor) then
    error("torch.tile expects a tensor", 2)
  end
  return tensor:tile(reps)
end

-- `repeat` is a Lua keyword, so it cannot follow a dot in source. The
-- non-mutating repeat is reachable as t:repeat_(...), torch.repeat_(t, ...),
-- or torch["repeat"](t, ...).
local function torch_repeat(tensor, ...)
  if not Tensor.is_tensor(tensor) then
    error("torch.repeat expects a tensor", 2)
  end
  return Tensor["repeat"](tensor, ...)
end

torch["repeat"] = torch_repeat
torch.repeat_ = torch_repeat

function torch.repeat_interleave(tensor, repeats, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.repeat_interleave expects a tensor", 2)
  end
  return tensor:repeat_interleave(repeats, dim)
end

function torch.topk(tensor, k, dim, largest, sorted_flag)
  return tensor:topk(k, dim, largest, sorted_flag)
end

function torch.nonzero(tensor)
  return tensor:nonzero()
end

function torch.argwhere(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.argwhere expects a tensor", 2)
  end
  return tensor:nonzero()
end

function torch.positive(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.positive expects a tensor", 2)
  end
  return tensor:positive()
end

function torch.ravel(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.ravel expects a tensor", 2)
  end
  return tensor:ravel()
end

function torch.swapaxes(tensor, dim0, dim1)
  if not Tensor.is_tensor(tensor) then
    error("torch.swapaxes expects a tensor", 2)
  end
  return tensor:swapaxes(dim0, dim1)
end

function torch.swapdims(tensor, dim0, dim1)
  if not Tensor.is_tensor(tensor) then
    error("torch.swapdims expects a tensor", 2)
  end
  return tensor:swapdims(dim0, dim1)
end

function torch.flatten(tensor, start_dim, end_dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.flatten expects a tensor", 2)
  end
  return tensor:flatten(start_dim, end_dim)
end

function torch.squeeze(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.squeeze expects a tensor", 2)
  end
  return tensor:squeeze(dim)
end

function torch.unsqueeze(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.unsqueeze expects a tensor", 2)
  end
  return tensor:unsqueeze(dim)
end

function torch.transpose(tensor, dim0, dim1)
  if not Tensor.is_tensor(tensor) then
    error("torch.transpose expects a tensor", 2)
  end
  return tensor:transpose(dim0, dim1)
end

function torch.narrow(tensor, dim, start, length)
  if not Tensor.is_tensor(tensor) then
    error("torch.narrow expects a tensor", 2)
  end
  return tensor:narrow(dim, start, length)
end

function torch.unfold(tensor, dim, size, step)
  if not Tensor.is_tensor(tensor) then
    error("torch.unfold expects a tensor", 2)
  end
  return tensor:unfold(dim, size, step)
end

function torch.as_strided(tensor, sizes, strides, storage_offset)
  if not Tensor.is_tensor(tensor) then
    error("torch.as_strided expects a tensor", 2)
  end
  return tensor:as_strided(sizes, strides, storage_offset)
end

function torch.svd_lowrank(input, q, niter)
  return torch.linalg.svd_lowrank(input, q, niter)
end

function torch.pca_lowrank(input, q, center, niter)
  return torch.linalg.pca_lowrank(input, q, center, niter)
end

function torch.matrix_norm(input, ord, dim1, dim2, keepdim)
  return torch.linalg.matrix_norm(input, ord, dim1, dim2, keepdim)
end

function torch.vector_norm(input, ord, dim, keepdim)
  return torch.linalg.vector_norm(input, ord, dim, keepdim)
end

function torch.pad(input, pad, mode, value)
  return require("torch.nn.functional").pad(input, pad, mode, value)
end

function torch.constant_pad_nd(input, pad, value)
  return require("torch.nn.functional").pad(input, pad, "constant",
    value or 0)
end

function torch.reflection_pad1d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "reflect")
end

function torch.reflection_pad2d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "reflect")
end

function torch.replication_pad1d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "replicate")
end

function torch.replication_pad2d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "replicate")
end

function torch.reflection_pad3d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "reflect")
end

function torch.replication_pad3d(input, pad)
  return require("torch.nn.functional").pad(input, pad, "replicate")
end

function torch.interpolate(input, opts)
  return require("torch.nn.functional").interpolate(input, opts)
end

function torch.permute(tensor, ...)
  if not Tensor.is_tensor(tensor) then
    error("torch.permute expects a tensor", 2)
  end
  return tensor:permute(...)
end

function torch.select(tensor, dim, index)
  if not Tensor.is_tensor(tensor) then
    error("torch.select expects a tensor", 2)
  end
  return tensor:select(dim, index)
end


function torch.t(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.t expects a tensor", 2)
  end
  return tensor:t()
end

function torch.msort(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.msort expects a tensor", 2)
  end
  local values = tensor:sort(1)
  return values
end

function torch.all(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.all expects a tensor", 2)
  end
  return tensor:all(dim, keepdim)
end

function torch.any(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.any expects a tensor", 2)
  end
  return tensor:any(dim, keepdim)
end

function torch.argmax(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.argmax expects a tensor", 2)
  end
  return tensor:argmax(dim, keepdim)
end

function torch.argmin(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.argmin expects a tensor", 2)
  end
  return tensor:argmin(dim, keepdim)
end

function torch.nanmax(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.nanmax expects a tensor", 2)
  end
  return tensor:nanmax(dim, keepdim)
end

function torch.nanmin(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.nanmin expects a tensor", 2)
  end
  return tensor:nanmin(dim, keepdim)
end

function torch.median(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.median expects a tensor", 2)
  end
  return tensor:median(dim)
end

function torch.quantile(tensor, q, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.quantile expects a tensor", 2)
  end
  return tensor:quantile(q, dim, keepdim)
end

function torch.abs_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.abs_ expects a tensor", 2)
  end
  return tensor:abs_()
end

function torch.neg_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.neg_ expects a tensor", 2)
  end
  return tensor:neg_()
end

function torch.sqrt_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sqrt_ expects a tensor", 2)
  end
  return tensor:sqrt_()
end

function torch.relu_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.relu_ expects a tensor", 2)
  end
  return tensor:relu_()
end

function torch.sigmoid_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sigmoid_ expects a tensor", 2)
  end
  return tensor:sigmoid_()
end

function torch.exp_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.exp_ expects a tensor", 2)
  end
  return tensor:exp_()
end

function torch.log_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.log_ expects a tensor", 2)
  end
  return tensor:log_()
end

function torch.cos_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.cos_ expects a tensor", 2)
  end
  return tensor:cos_()
end

function torch.sin_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sin_ expects a tensor", 2)
  end
  return tensor:sin_()
end

function torch.tan_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.tan_ expects a tensor", 2)
  end
  return tensor:tan_()
end

function torch.acos_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.acos_ expects a tensor", 2)
  end
  return tensor:acos_()
end

function torch.asin_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.asin_ expects a tensor", 2)
  end
  return tensor:asin_()
end

function torch.atan_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.atan_ expects a tensor", 2)
  end
  return tensor:atan_()
end

function torch.sinh_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sinh_ expects a tensor", 2)
  end
  return tensor:sinh_()
end

function torch.cosh_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.cosh_ expects a tensor", 2)
  end
  return tensor:cosh_()
end

function torch.floor_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.floor_ expects a tensor", 2)
  end
  return tensor:floor_()
end

function torch.ceil_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.ceil_ expects a tensor", 2)
  end
  return tensor:ceil_()
end

function torch.round_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.round_ expects a tensor", 2)
  end
  return tensor:round_()
end

function torch.trunc_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.trunc_ expects a tensor", 2)
  end
  return tensor:trunc_()
end

function torch.frac_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.frac_ expects a tensor", 2)
  end
  return tensor:frac_()
end

function torch.erf_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.erf_ expects a tensor", 2)
  end
  return tensor:erf_()
end

function torch.erfc_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.erfc_ expects a tensor", 2)
  end
  return tensor:erfc_()
end

function torch.erfinv_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.erfinv_ expects a tensor", 2)
  end
  return tensor:erfinv_()
end

function torch.log2_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.log2_ expects a tensor", 2)
  end
  return tensor:log2_()
end

function torch.log10_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.log10_ expects a tensor", 2)
  end
  return tensor:log10_()
end

function torch.expm1_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.expm1_ expects a tensor", 2)
  end
  return tensor:expm1_()
end

function torch.log1p_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.log1p_ expects a tensor", 2)
  end
  return tensor:log1p_()
end

function torch.sinc_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sinc_ expects a tensor", 2)
  end
  return tensor:sinc_()
end

function torch.rsqrt_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.rsqrt_ expects a tensor", 2)
  end
  return tensor:rsqrt_()
end

function torch.sign_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.sign_ expects a tensor", 2)
  end
  return tensor:sign_()
end

function torch.softplus_(tensor, beta, threshold)
  if not Tensor.is_tensor(tensor) then
    error("torch.softplus_ expects a tensor", 2)
  end
  return tensor:softplus_(beta, threshold)
end

function torch.silu_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.silu_ expects a tensor", 2)
  end
  return tensor:silu_()
end

function torch.gelu_(tensor, approximate)
  if not Tensor.is_tensor(tensor) then
    error("torch.gelu_ expects a tensor", 2)
  end
  return tensor:gelu_(approximate)
end

function torch.elu_(tensor, alpha)
  if not Tensor.is_tensor(tensor) then
    error("torch.elu_ expects a tensor", 2)
  end
  return tensor:elu_(alpha)
end

function torch.mish_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.mish_ expects a tensor", 2)
  end
  return tensor:mish_()
end

function torch.relu6_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.relu6_ expects a tensor", 2)
  end
  return tensor:relu6_()
end

function torch.hardsigmoid_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.hardsigmoid_ expects a tensor", 2)
  end
  return tensor:hardsigmoid_()
end

function torch.hardswish_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.hardswish_ expects a tensor", 2)
  end
  return tensor:hardswish_()
end

function torch.softsign_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.softsign_ expects a tensor", 2)
  end
  return tensor:softsign_()
end

function torch.selu_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.selu_ expects a tensor", 2)
  end
  return tensor:selu_()
end

function torch.clamp_(tensor, minimum, maximum)
  if not Tensor.is_tensor(tensor) then
    error("torch.clamp_ expects a tensor", 2)
  end
  if maximum == nil then return tensor:clamp_min_(minimum) end
  if minimum == nil then return tensor:clamp_max_(maximum) end
  return tensor:clamp_(minimum, maximum)
end

function torch.clamp_min_(tensor, minimum)
  if not Tensor.is_tensor(tensor) then
    error("torch.clamp_min_ expects a tensor", 2)
  end
  return tensor:clamp_min_(minimum)
end

function torch.clamp_max_(tensor, maximum)
  if not Tensor.is_tensor(tensor) then
    error("torch.clamp_max_ expects a tensor", 2)
  end
  return tensor:clamp_max_(maximum)
end

function torch.nextafter(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.nextafter expects a tensor", 2)
  end
  return a:nextafter(b)
end

function torch.nan_to_num_(tensor, nan, posinf, neginf)
  if not Tensor.is_tensor(tensor) then
    error("torch.nan_to_num_ expects a tensor", 2)
  end
  return tensor:nan_to_num_(nan, posinf, neginf)
end

function torch.addcmul_(input, first, second, value)
  if not Tensor.is_tensor(input) then
    error("torch.addcmul_ expects a tensor", 2)
  end
  return input:addcmul_(first, second, value)
end

function torch.addcdiv_(input, first, second, value)
  if not Tensor.is_tensor(input) then
    error("torch.addcdiv_ expects a tensor", 2)
  end
  return input:addcdiv_(first, second, value)
end

function torch.lerp_(input, end_tensor, weight)
  if not Tensor.is_tensor(input) then
    error("torch.lerp_ expects a tensor", 2)
  end
  return input:lerp_(end_tensor, weight)
end

function torch.copy_(input, source)
  if not Tensor.is_tensor(input) then
    error("torch.copy_ expects a tensor", 2)
  end
  return input:copy_(source)
end

function torch.fill_diagonal_(input, value)
  if not Tensor.is_tensor(input) then
    error("torch.fill_diagonal_ expects a tensor", 2)
  end
  return input:fill_diagonal_(value)
end

function torch.stride(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.stride expects a tensor", 2)
  end
  return tensor:stride(dim)
end

function torch.storage_offset(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.storage_offset expects a tensor", 2)
  end
  return tensor:storage_offset()
end

function torch.retain_grad(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.retain_grad expects a tensor", 2)
  end
  return tensor:retain_grad()
end

function torch.register_hook(tensor, hook)
  if not Tensor.is_tensor(tensor) then
    error("torch.register_hook expects a tensor", 2)
  end
  return tensor:register_hook(hook)
end

function torch.requires_grad_(tensor, flag)
  if not Tensor.is_tensor(tensor) then
    error("torch.requires_grad_ expects a tensor", 2)
  end
  return tensor:requires_grad_(flag)
end

function torch.empty_strided(sizes, strides, opts)
  if type(sizes) ~= "table" or type(strides) ~= "table" or
      #sizes ~= #strides then
    error("torch.empty_strided expects matching size and stride tables", 2)
  end
  local storage = 1
  for i = 1, #sizes do
    if type(sizes[i]) ~= "number" or sizes[i] < 0 or
        type(strides[i]) ~= "number" or strides[i] < 1 then
      error("torch.empty_strided expects non-negative sizes and positive strides",
        2)
    end
    storage = storage + (sizes[i] - 1) * strides[i]
  end
  local storage_tensor = torch.empty(storage, opts)
  return storage_tensor:as_strided(sizes, strides, 0)
end

function torch.is_set_to(first, second)
  if not Tensor.is_tensor(first) then
    error("torch.is_set_to expects a tensor", 2)
  end
  return first == second
end

function torch.dropout(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.dropout expects a tensor", 2)
  end
  return require("torch.nn.functional").dropout(input, p, training, inplace)
end

function torch.dropout1d(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.dropout1d expects a tensor", 2)
  end
  return require("torch.nn.functional").dropout1d(input, p, training, inplace)
end

function torch.dropout2d(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.dropout2d expects a tensor", 2)
  end
  return require("torch.nn.functional").dropout2d(input, p, training, inplace)
end

function torch.dropout3d(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.dropout3d expects a tensor", 2)
  end
  return require("torch.nn.functional").dropout3d(input, p, training, inplace)
end

function torch.alpha_dropout(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.alpha_dropout expects a tensor", 2)
  end
  return require("torch.nn.functional").alpha_dropout(input, p, training,
    inplace)
end

function torch.feature_alpha_dropout(input, p, training, inplace)
  if not Tensor.is_tensor(input) then
    error("torch.feature_alpha_dropout expects a tensor", 2)
  end
  return require("torch.nn.functional").feature_alpha_dropout(input, p,
    training, inplace)
end

function torch.pixel_shuffle(input, upscale_factor)
  if not Tensor.is_tensor(input) then
    error("torch.pixel_shuffle expects a tensor", 2)
  end
  return require("torch.nn.functional").pixel_shuffle(input, upscale_factor)
end

function torch.pixel_unshuffle(input, downscale_factor)
  if not Tensor.is_tensor(input) then
    error("torch.pixel_unshuffle expects a tensor", 2)
  end
  return require("torch.nn.functional").pixel_unshuffle(input,
    downscale_factor)
end

function torch.channel_shuffle(input, groups)
  if not Tensor.is_tensor(input) then
    error("torch.channel_shuffle expects a tensor", 2)
  end
  return require("torch.nn.functional").channel_shuffle(input, groups)
end

function torch.fill_(tensor, value)
  if not Tensor.is_tensor(tensor) then
    error("torch.fill_ expects a tensor", 2)
  end
  return tensor:fill_(value)
end

function torch.zero_(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.zero_ expects a tensor", 2)
  end
  return tensor:zero_()
end

function torch.normal_(tensor, mean, std)
  if not Tensor.is_tensor(tensor) then
    error("torch.normal_ expects a tensor", 2)
  end
  return tensor:normal_(mean, std)
end

function torch.uniform_(tensor, low, high)
  if not Tensor.is_tensor(tensor) then
    error("torch.uniform_ expects a tensor", 2)
  end
  return tensor:uniform_(low, high)
end

function torch.bernoulli_(tensor, probability)
  if not Tensor.is_tensor(tensor) then
    error("torch.bernoulli_ expects a tensor", 2)
  end
  return tensor:bernoulli_(probability)
end

function torch.add_(a, b, alpha)
  if not Tensor.is_tensor(a) then
    error("torch.add_ expects a tensor", 2)
  end
  if alpha ~= nil and alpha ~= 1 then
    if Tensor.is_tensor(b) then b = b:mul(alpha) else b = b * alpha end
  end
  return a:add_(b)
end

function torch.sub_(a, b, alpha)
  if not Tensor.is_tensor(a) then
    error("torch.sub_ expects a tensor", 2)
  end
  if alpha ~= nil and alpha ~= 1 then
    if Tensor.is_tensor(b) then b = b:mul(alpha) else b = b * alpha end
  end
  return a:sub_(b)
end

function torch.mul_(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.mul_ expects a tensor", 2)
  end
  return a:mul_(b)
end

function torch.div_(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.div_ expects a tensor", 2)
  end
  return a:div_(b)
end

function torch.pow_(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.pow_ expects a tensor", 2)
  end
  return a:pow_(b)
end

function torch.add(a, b, alpha)
  if not Tensor.is_tensor(a) then
    error("torch.add expects a tensor", 2)
  end
  if alpha ~= nil and alpha ~= 1 then
    if Tensor.is_tensor(b) then b = b:mul(alpha) else b = b * alpha end
  end
  return a:add(b)
end

function torch.sub(a, b, alpha)
  if not Tensor.is_tensor(a) then
    error("torch.sub expects a tensor", 2)
  end
  if alpha ~= nil and alpha ~= 1 then
    if Tensor.is_tensor(b) then b = b:mul(alpha) else b = b * alpha end
  end
  return a:sub(b)
end

function torch.mul(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.mul expects a tensor", 2)
  end
  return a:mul(b)
end

function torch.pow(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.pow expects a tensor", 2)
  end
  return a:pow(b)
end

function torch.mod(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.mod expects a tensor", 2)
  end
  return a:remainder(b)
end

function torch.div(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.div expects a tensor", 2)
  end
  return a:div(b)
end
torch.divide = torch.div
torch.true_divide = torch.div

function torch.flip(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.flip expects a tensor", 2)
  end
  if type(dim) == "table" then
    local result = tensor
    for i = 1, #dim do result = result:flip(dim[i]) end
    return result
  end
  return tensor:flip(dim)
end

function torch.fliplr(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.fliplr expects a tensor", 2)
  end
  if tensor:dim() < 2 then
    error("torch.fliplr expects at least 2 dimensions", 2)
  end
  return tensor:flip(2)
end

function torch.flipud(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.flipud expects a tensor", 2)
  end
  if tensor:dim() < 1 then
    error("torch.flipud expects at least 1 dimension", 2)
  end
  return tensor:flip(1)
end

function torch.rot90(tensor, k, dims)
  if not Tensor.is_tensor(tensor) then
    error("torch.rot90 expects a tensor", 2)
  end
  k = k or 1
  if type(k) ~= "number" or k % 1 ~= 0 then
    error("torch.rot90 k must be an integer", 2)
  end
  dims = dims or { 1, 2 }
  if type(dims) ~= "table" or #dims ~= 2 or dims[1] == dims[2] then
    error("torch.rot90 dims must contain two distinct dimensions", 2)
  end
  if tensor:dim() < math.max(dims[1], dims[2]) then
    error("torch.rot90 dimensions are out of range", 2)
  end
  local turns = k % 4
  if turns < 0 then turns = turns + 4 end
  local first, second = dims[1], dims[2]
  if turns == 0 then return tensor end
  if turns == 1 then
    return tensor:transpose(first, second):flip(first)
  elseif turns == 2 then
    return tensor:flip(first):flip(second)
  end
  return tensor:transpose(first, second):flip(second)
end

function torch.broadcast_to(tensor, shape)
  if not Tensor.is_tensor(tensor) then
    error("torch.broadcast_to expects a tensor", 2)
  end
  if type(shape) ~= "table" then
    error("torch.broadcast_to expects a shape table", 2)
  end
  return tensor:expand(shape)
end

function torch.index_select(tensor, dim, indices)
  if not Tensor.is_tensor(tensor) then
    error("torch.index_select expects a tensor", 2)
  end
  return tensor:index_select(dim, indices)
end

function torch.masked_select(tensor, mask)
  if not Tensor.is_tensor(tensor) then
    error("torch.masked_select expects a tensor", 2)
  end
  return tensor:masked_select(mask)
end

function torch.masked_fill(tensor, mask, value)
  if not Tensor.is_tensor(tensor) then
    error("torch.masked_fill expects a tensor", 2)
  end
  return tensor:masked_fill(mask, value)
end

function torch.take_along_dim(tensor, indices, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.take_along_dim expects a tensor", 2)
  end
  return tensor:take_along_dim(indices, dim)
end

function torch.index_add_(input, dim, index, source, alpha)
  if not Tensor.is_tensor(input) then
    error("torch.index_add_ expects input, index, and source tensors", 2)
  end
  return input:index_add_(dim, index, source, alpha)
end

function torch.scatter_reduce_(input, dim, index, source, reduce, include_self)
  if not Tensor.is_tensor(input) then
    error("torch.scatter_reduce_ expects a tensor", 2)
  end
  return input:scatter_reduce_(dim, index, source, reduce, include_self)
end

function torch.scatter_reduce(input, dim, index, source, reduce, include_self)
  return input:scatter_reduce(dim, index, source, reduce, include_self)
end

function torch.index_reduce(input, dim, index, source, reduce, include_self)
  return input:index_reduce(dim, index, source, reduce, include_self)
end

function torch.narrow_copy(input, dim, start, length)
  return input:narrow_copy(dim, start, length)
end

function torch.put(input, index, source, accumulate)
  if not Tensor.is_tensor(input) then
    error("torch.put expects a tensor", 2)
  end
  return input:put(index, source, accumulate)
end

function torch.put_(input, index, source, accumulate)
  if not Tensor.is_tensor(input) then
    error("torch.put_ expects a tensor", 2)
  end
  return input:put_(index, source, accumulate)
end

function torch.index_put(input, indices, values, accumulate)
  if not Tensor.is_tensor(input) then
    error("torch.index_put expects a tensor", 2)
  end
  return input:index_put(indices, values, accumulate)
end

function torch.index_put_(input, indices, values, accumulate)
  if not Tensor.is_tensor(input) then
    error("torch.index_put_ expects a tensor", 2)
  end
  return input:index_put_(indices, values, accumulate)
end

function torch.select_scatter(input, src, dim, index)
  if not Tensor.is_tensor(input) then
    error("torch.select_scatter expects a tensor", 2)
  end
  return input:select_scatter(src, dim, index)
end

function torch.diagonal_scatter(input, src, offset, dim1, dim2)
  if not Tensor.is_tensor(input) then
    error("torch.diagonal_scatter expects a tensor", 2)
  end
  return input:diagonal_scatter(src, offset, dim1, dim2)
end

function torch.slice_scatter(input, src, dim, start, stop, step)
  if not Tensor.is_tensor(input) then
    error("torch.slice_scatter expects a tensor", 2)
  end
  return input:slice_scatter(src, dim, start, stop, step)
end

function torch.index_copy_(input, dim, index, source)
  if not Tensor.is_tensor(input) then
    error("torch.index_copy_ expects a tensor", 2)
  end
  return input:index_copy_(dim, index, source)
end

function torch.index_fill_(input, dim, index, value)
  if not Tensor.is_tensor(input) then
    error("torch.index_fill_ expects a tensor", 2)
  end
  return input:index_fill_(dim, index, value)
end

function torch.masked_fill_(input, mask, value)
  if not Tensor.is_tensor(input) then
    error("torch.masked_fill_ expects a tensor", 2)
  end
  return input:masked_fill_(mask, value)
end

function torch.scatter_add_(input, dim, index, source)
  if not Tensor.is_tensor(input) then
    error("torch.scatter_add_ expects a tensor", 2)
  end
  return input:scatter_add_(dim, index, source)
end

function torch.tensor_split(input, indices_or_sections, dim)
  if not Tensor.is_tensor(input) then
    error("tensor_split expects a tensor", 2)
  end
  return input:tensor_split(indices_or_sections, dim)
end
function torch.index_add(input, dim, index, source, alpha)
  if not Tensor.is_tensor(input) then
    error("torch.index_add expects input, index, and source tensors", 2)
  end
  return input:index_add(dim, index, source, alpha)
end

function torch.isin(elements, test_elements, assume_unique, invert)
  if not Tensor.is_tensor(elements) or not Tensor.is_tensor(test_elements) then
    error("torch.isin expects two tensors", 2)
  end
  -- Sort the test set once and binary-search each element: the previous
  -- broadcast comparison materialised numel(elements) * numel(test) booleans,
  -- which is unusable for large inputs.
  local sequence = {}
  if test_elements:numel() > 0 then
    sequence = test_elements:reshape({ test_elements:numel() }):sort()
      :totable()
  end
  local function contains(value)
    local low, high = 1, #sequence
    while low <= high do
      local middle = math.floor((low + high) / 2)
      local candidate = sequence[middle]
      if candidate == value then
        return true
      elseif candidate < value then
        low = middle + 1
      else
        high = middle - 1
      end
    end
    return false
  end
  if elements:dim() == 0 then
    local result = torch.tensor(contains(elements:item()),
      { dtype = torch.bool })
    if invert then result = result:logical_not() end
    return result
  end
  local flat = elements:reshape({ elements:numel() }):totable()
  local flags = {}
  for index = 1, #flat do flags[index] = contains(flat[index]) end
  local result = torch.tensor(flags, { dtype = torch.bool })
    :reshape(elements:sizes())
  if invert then result = result:logical_not() end
  return result
end

function torch.gather(tensor, dim, index)
  return tensor:gather(dim, index)
end

function torch.take(tensor, index)
  if not Tensor.is_tensor(tensor) then
    error("torch.take expects a tensor as its first argument", 2)
  end
  return tensor:take(index)
end

function torch.scatter(tensor, dim, index, source)
  return tensor:scatter(dim, index, source)
end

function torch.scatter_(tensor, dim, index, source)
  if not Tensor.is_tensor(tensor) then
    error("torch.scatter_ expects a tensor", 2)
  end
  return tensor:scatter_(dim, index, source)
end

function torch.index_fill(tensor, dim, index, value)
  return tensor:index_fill(dim, index, value)
end

function torch.masked_scatter(tensor, mask, source)
  return tensor:masked_scatter(mask, source)
end

function torch.masked_scatter_(input, mask, source)
  if not Tensor.is_tensor(input) then
    error("torch.masked_scatter_ expects a tensor", 2)
  end
  return input:masked_scatter_(mask, source)
end

function torch.scatter_add(tensor, dim, index, source)
  return tensor:scatter_add(dim, index, source)
end

function torch.index_copy(tensor, dim, index, source)
  return tensor:index_copy(dim, index, source)
end

function torch.unique(tensor, sorted_flag, return_inverse, return_counts)
  return tensor:unique(sorted_flag, return_inverse, return_counts)
end

function torch.unique_consecutive(tensor, return_inverse, return_counts)
  if not Tensor.is_tensor(tensor) then
    error("torch.unique_consecutive expects a tensor", 2)
  end
  return tensor:unique_consecutive(return_inverse, return_counts)
end

function torch.fmax(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.fmax expects a tensor as its first argument", 2)
  end
  return a:fmax(b)
end

function torch.fmin(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.fmin expects a tensor as its first argument", 2)
  end
  return a:fmin(b)
end

function torch.kthvalue(tensor, k, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.kthvalue expects a tensor", 2)
  end
  return tensor:kthvalue(k, dim, keepdim)
end

function torch.mode(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.mode expects a tensor", 2)
  end
  return tensor:mode(dim, keepdim)
end

function torch.nanmedian(tensor, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.nanmedian expects a tensor", 2)
  end
  return tensor:nanmedian(dim, keepdim)
end

function torch.nanquantile(tensor, q, dim, keepdim)
  if not Tensor.is_tensor(tensor) then
    error("torch.nanquantile expects a tensor", 2)
  end
  return tensor:nanquantile(q, dim, keepdim)
end

function torch.logcumsumexp(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.logcumsumexp expects a tensor", 2)
  end
  return tensor:logcumsumexp(dim)
end

function torch.cummax(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.cummax expects a tensor", 2)
  end
  return tensor:cummax(dim)
end

function torch.cummin(tensor, dim)
  if not Tensor.is_tensor(tensor) then
    error("torch.cummin expects a tensor", 2)
  end
  return tensor:cummin(dim)
end

function torch.entr(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.entr expects a tensor", 2)
  end
  return tensor:entr()
end

function torch.expit(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.expit expects a tensor", 2)
  end
  return torch.special.expit(tensor)
end

function torch.zeta(tensor, q)
  if not Tensor.is_tensor(tensor) then
    error("torch.zeta expects a tensor", 2)
  end
  if type(q) == "number" then
    q = torch.tensor(q, { dtype = tensor:dtype() })
  end
  return torch.special.zeta(tensor, q)
end

function torch.psi(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.psi expects a tensor", 2)
  end
  return torch.special.psi(tensor)
end

function torch.gammaln(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.gammaln expects a tensor", 2)
  end
  return torch.special.gammaln(tensor)
end

function torch.gammainc(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.gammainc expects a tensor", 2)
  end
  if type(b) == "number" then
    b = torch.tensor(b, { dtype = a:dtype() })
  end
  return torch.special.gammainc(a, b)
end

function torch.gammaincc(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.gammaincc expects a tensor", 2)
  end
  if type(b) == "number" then
    b = torch.tensor(b, { dtype = a:dtype() })
  end
  return torch.special.gammaincc(a, b)
end

function torch.airy_ai(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.airy_ai expects a tensor", 2)
  end
  return torch.special.airy_ai(tensor)
end

function torch.multigammaln(tensor, dimensions)
  if not Tensor.is_tensor(tensor) then
    error("torch.multigammaln expects a tensor", 2)
  end
  if type(dimensions) ~= "number" or dimensions < 1 or
      dimensions % 1 ~= 0 then
    error("torch.multigammaln dimensions must be a positive integer", 2)
  end
  return torch.special.multigammaln(tensor, dimensions)
end

function torch.modified_bessel_i0(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.modified_bessel_i0 expects a tensor", 2)
  end
  return torch.special.modified_bessel_i0(tensor)
end

function torch.modified_bessel_i1(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.modified_bessel_i1 expects a tensor", 2)
  end
  return torch.special.modified_bessel_i1(tensor)
end

function torch.scaled_modified_bessel_k0(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.scaled_modified_bessel_k0 expects a tensor", 2)
  end
  return torch.special.scaled_modified_bessel_k0(tensor)
end

function torch.scaled_modified_bessel_k1(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.scaled_modified_bessel_k1 expects a tensor", 2)
  end
  return torch.special.scaled_modified_bessel_k1(tensor)
end

function torch.xlogy(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.xlogy expects a tensor as its first argument", 2)
  end
  return a:xlogy(b)
end

function torch.xlog1py(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.xlog1py expects a tensor as its first argument", 2)
  end
  return a:xlog1py(b)
end

function torch.multinomial(tensor, num_samples, replacement)
  return tensor:multinomial(num_samples, replacement)
end

-- linear algebra -------------------------------------------------------------

-- Resolve a 1-based linalg dimension, accepting negative values. Kept local
-- so matrix_norm and the norm dispatcher validate dimensions identically.
local function linalg_dim(value, rank, name)
  if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
      value == math.huge or value == -math.huge then
    error(name .. " dimension must be an integer", 3)
  end
  local dim = math.floor(value)
  if dim < 0 then dim = rank + dim + 1 end
  if dim < 1 or dim > rank then
    error(string.format("%s dimension out of range (got %s, expected 1..%d)",
      name, tostring(value), rank), 3)
  end
  return dim
end

-- Compute a matrix norm over an arbitrary pair of dimensions. The selected
-- dimensions are moved to the end, batch dimensions are flattened only for
-- the SVD-backed orders, and keepdim restores the original rank with the two
-- reduced dimensions set to one.
local function matrix_norm_tensor(a, ord, dim1, dim2, keepdim)
  if ord == nil then ord = "fro" end
  local rank = a:dim()
  if rank < 2 then
    error("matrix_norm expects a tensor with at least 2 dimensions", 3)
  end
  if dim1 == nil then dim1 = rank - 1 end
  if dim2 == nil then dim2 = rank end
  dim1 = linalg_dim(dim1, rank, "matrix_norm")
  dim2 = linalg_dim(dim2, rank, "matrix_norm")
  if dim1 == dim2 then
    error("matrix_norm dims must be different", 3)
  end

  local valid_ord = ord == "fro" or ord == "nuc" or ord == 1 or ord == -1 or
    ord == 2 or ord == -2 or ord == math.huge or ord == -math.huge
  if not valid_ord then
    error("matrix_norm supports 'fro', 'nuc', 1, -1, 2, -2, inf, and -inf", 3)
  end
  if ord == "nuc" or ord == 2 or ord == -2 then
    local dtype = a:dtype()
    if dtype ~= "float32" and dtype ~= "float64" then
      error("matrix_norm spectral and nuclear orders support float32 and " ..
        "float64 tensors", 3)
    end
  end

  local permutation = {}
  for i = 1, rank do
    if i ~= dim1 and i ~= dim2 then
      permutation[#permutation + 1] = i
    end
  end
  permutation[#permutation + 1] = dim1
  permutation[#permutation + 1] = dim2
  local permuted = a:permute(unpack(permutation))

  local batch_shape = {}
  for i = 1, rank - 2 do batch_shape[i] = permuted:size(i) end
  local rows, columns = permuted:size(-2), permuted:size(-1)

  local result
  if ord == "fro" then
    result = permuted:pow(2):sum(-1):sum(-1):sqrt()
  elseif ord == 1 or ord == -1 then
    local sums = permuted:abs():sum(-2)
    result = ord == 1 and sums:max(-1) or sums:min(-1)
  elseif ord == math.huge or ord == -math.huge then
    local sums = permuted:abs():sum(-1)
    result = ord == math.huge and sums:max(-1) or sums:min(-1)
  else
    local count = 1
    for i = 1, #batch_shape do count = count * batch_shape[i] end
    if count == 0 then
      -- An empty batch has no matrices to decompose; preserve its shape.
      result = permuted:pow(2):sum(-1):sum(-1):sqrt()
    else
      local _, singular = permuted:reshape(count, rows, columns):svd(false)
      if ord == "nuc" then
        result = singular:sum(-1)
      elseif ord == 2 then
        result = singular:max(-1)
      else
        result = singular:min(-1)
      end
    end
  end

  if result:dim() ~= #batch_shape then
    result = result:reshape(batch_shape)
  end
  if keepdim then
    local shape = {}
    for i = 1, rank do
      if i == dim1 or i == dim2 then
        shape[i] = 1
      else
        shape[i] = a:size(i)
      end
    end
    result = result:reshape(shape)
  end
  return result
end

-- Vector norm with the full real-valued order set. Positive orders and +inf
-- reuse the native reduction; zero counts nonzeros; negative finite orders are
-- built from abs/pow/sum, and -inf is the minimum absolute value. A missing
-- dim reduces every dimension, matching the flattening behavior of norm.
local function vector_norm_tensor(a, ord, dim, keepdim)
  ord = ord == nil and 2 or ord
  if type(ord) ~= "number" then
    error("vector_norm ord must be a number", 3)
  end
  local rank = a:dim()
  local resolved = dim
  if resolved ~= nil then
    resolved = linalg_dim(resolved, rank, "vector_norm")
  end

  local result
  if ord == 0 then
    result = a:ne(0):to(a:dtype_id()):sum(resolved, keepdim)
  elseif ord == math.huge then
    result = a:abs():max(resolved, keepdim)
  elseif ord == -math.huge then
    result = a:abs():min(resolved, keepdim)
  elseif ord > 0 then
    result = a:norm(ord, resolved, keepdim)
  else
    result = a:abs():pow(ord):sum(resolved, keepdim):pow(1 / ord)
  end
  if keepdim and dim == nil then
    local shape = {}
    for i = 1, rank do shape[i] = 1 end
    result = result:reshape(shape)
  end
  return result
end

-- Count singular values (or absolute eigenvalues for hermitian inputs) above
-- a threshold. The default threshold follows PyTorch's rank convention:
-- max(m, n) * eps(dtype) * largest value. A supplied tol is used as an
-- absolute cutoff and a supplied rtol as rtol * largest.
local function matrix_rank_values(values, tol, rows, columns, dtype, rtol)
  local largest = 0
  for i = 1, #values do
    if values[i] > largest then largest = values[i] end
  end
  local threshold
  if rtol ~= nil then
    threshold = rtol * largest
  elseif tol ~= nil then
    threshold = tol
  else
    local epsilon = dtype == "float32" and 1.1920929e-7 or
      2.220446049250313e-16
    threshold = math.max(rows, columns) * epsilon * largest
  end
  local rank = 0
  for i = 1, #values do
    if values[i] > threshold then rank = rank + 1 end
  end
  return rank
end

-- Rank of a matrix or batch of matrices from its singular values. A 2-D input
-- keeps the historical Lua-number result; batches return an int64 tensor with
-- the batch shape. hermitian=true uses absolute eigenvalues of a real
-- symmetric square matrix instead of the SVD.
local function matrix_rank_tensor(a, tol, hermitian, rtol)
  if not Tensor.is_tensor(a) then
    error("matrix_rank expects a tensor", 3)
  end
  if a:dim() < 2 then
    error("matrix_rank expects a matrix or a batch of matrices", 3)
  end
  local dtype = a:dtype()
  if dtype ~= "float32" and dtype ~= "float64" then
    error("matrix_rank supports float32 and float64 tensors", 3)
  end
  if hermitian ~= nil and type(hermitian) ~= "boolean" then
    error("matrix_rank hermitian must be a boolean", 3)
  end
  if tol ~= nil and (type(tol) ~= "number" or tol ~= tol or tol < 0 or
      tol == math.huge) then
    error("matrix_rank tol must be a non-negative finite number", 3)
  end
  if rtol ~= nil and (type(rtol) ~= "number" or rtol ~= rtol or rtol < 0 or
      rtol == math.huge) then
    error("matrix_rank rtol must be a non-negative finite number", 3)
  end
  if tol ~= nil and rtol ~= nil then
    error("matrix_rank accepts either tol or rtol, not both", 3)
  end
  local rows, columns = a:size(-2), a:size(-1)
  if hermitian and rows ~= columns then
    error("matrix_rank hermitian=true expects square matrices", 3)
  end

  local values
  if hermitian then
    values = a:eigvalsh("L"):abs()
  else
    values = a:svdvals()
  end

  if a:dim() == 2 then
    return matrix_rank_values(values:totable(), tol, rows, columns, dtype,
      rtol)
  end

  local batch_shape = {}
  for i = 1, a:dim() - 2 do batch_shape[i] = a:size(i) end
  local batch_count = 1
  for i = 1, #batch_shape do
    batch_count = batch_count * batch_shape[i]
  end
  if batch_count == 0 then
    return torch.zeros(batch_shape, { dtype = torch.int64 })
  end

  local k = math.min(rows, columns)
  local flat = values:reshape(batch_count, k)
  local ranks = {}
  for i = 1, batch_count do
    ranks[i] = matrix_rank_values(flat:select(1, i):totable(), tol,
      rows, columns, dtype, rtol)
  end
  return torch.tensor(ranks, { dtype = torch.int64 }):reshape(batch_shape)
end

-- Condition number of a matrix or batch of matrices. The spectral orders
-- (2 and -2) use singular values and accept rectangular inputs; every other
-- order multiplies the norm of the input by the norm of its inverse, so it
-- requires square matrices. -2 is smallest/largest singular value, matching
-- PyTorch's reciprocal condition number for that order.
local function cond_tensor(a, p)
  if not Tensor.is_tensor(a) then
    error("cond expects a tensor", 3)
  end
  if a:dim() < 2 then
    error("cond expects a matrix or a batch of matrices", 3)
  end
  local dtype = a:dtype()
  if dtype ~= "float32" and dtype ~= "float64" then
    error("cond supports float32 and float64 tensors", 3)
  end
  if p == nil then p = 2 end
  if type(p) == "string" then p = p:lower() end
  local square = a:size(-2) == a:size(-1)

  if p == 2 then
    return matrix_norm_tensor(a, 2, -2, -1) /
      matrix_norm_tensor(a, -2, -2, -1)
  elseif p == -2 then
    return matrix_norm_tensor(a, -2, -2, -1) /
      matrix_norm_tensor(a, 2, -2, -1)
  end

  local valid = p == 1 or p == -1 or p == math.huge or p == -math.huge or
    p == "fro" or p == "nuc"
  if not valid then
    error("cond supports 2, -2, 1, -1, inf, -inf, 'fro', and 'nuc'", 3)
  end
  if not square then
    error("cond with p=" .. tostring(p) .. " expects square matrices", 3)
  end
  local inverse = a:inverse()
  return matrix_norm_tensor(a, p, -2, -1) *
    matrix_norm_tensor(inverse, p, -2, -1)
end

local function distance_order(p, name)
  p = p or 2
  if type(p) ~= "number" or p <= 0 or p == math.huge then
    error(name .. " p must be positive and finite", 2)
  end
  return p
end

function torch.cosine_similarity(first, second, dim, eps)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) then
    error("cosine_similarity expects two tensors", 2)
  end
  dim = dim or 1
  eps = eps or 1e-8
  local dot = first:mul(second):sum(dim)
  local norm_first = first:pow(2):sum(dim):sqrt()
  local norm_second = second:pow(2):sum(dim):sqrt()
  return dot:div(norm_first:mul(norm_second):clamp_min(eps))
end

function torch.pairwise_distance(first, second, p, eps, keepdim)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) then
    error("pairwise_distance expects two tensors", 2)
  end
  p = distance_order(p, "pairwise_distance")
  eps = eps or 1e-6
  local difference = first:sub(second):abs():add(eps)
  local summed = difference:pow(p):sum(-1, keepdim and true or false)
  return summed:pow(1 / p)
end

function torch.pdist(input, p)
  if not Tensor.is_tensor(input) then
    error("pdist expects a tensor", 2)
  end
  if input:dim() ~= 2 then
    error("pdist expects a 2-D tensor", 2)
  end
  p = distance_order(p, "pdist")
  local count = input:size(1)
  local rows = {}
  for i = 1, count do
    local row = input:narrow(1, i, 1)
    rows[i] = input:sub(row):abs():pow(p):sum(2):pow(1 / p)
  end
  return torch.stack(rows, 1)
end

function torch.cdist(first, second, p)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) then
    error("cdist expects two tensors", 2)
  end
  if first:dim() ~= second:dim() or
      (first:dim() ~= 2 and first:dim() ~= 3) then
    error("cdist expects two 2-D or two 3-D tensors", 2)
  end
  if first:size(-1) ~= second:size(-1) then
    error("cdist expects matching feature dimensions", 2)
  end
  if first:dim() == 3 and first:size(1) ~= second:size(1) then
    error("cdist expects matching batch sizes", 2)
  end
  p = distance_order(p, "cdist")
  local unbatched = first:dim() == 2
  local a = unbatched and first:unsqueeze(1) or first
  local b = unbatched and second:unsqueeze(1) or second
  local distances = a:unsqueeze(3):sub(b:unsqueeze(2)):abs():pow(p)
    :sum(4):pow(1 / p)
  if unbatched then return distances:squeeze(1) end
  return distances
end

torch.linalg = {
  matmul = function(a, b)
    if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
      error("matmul expects two tensors", 3)
    end
    return a:matmul(b)
  end,
  mm = function(a, b)
    if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
      error("mm expects two tensors", 3)
    end
    return a:mm(b)
  end,
  mv = function(a, b)
    if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
      error("mv expects two tensors", 3)
    end
    return a:mv(b)
  end,
  outer = function(a, b)
    if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
      error("outer expects two tensors", 3)
    end
    return a:outer(b)
  end,
  inv = function(a) return a:inverse() end,
  inv_ex = function(a, opts)
    if not Tensor.is_tensor(a) then
      error("inv_ex expects a tensor", 3)
    end
    return a:inv_ex(opts)
  end,
  tensorinv = function(a, ind) return a:tensorinv(ind) end,
  tensorsolve = function(a, b, dims) return a:tensorsolve(b, dims) end,
  det = function(a) return a:det() end,
  slogdet = function(a) return a:slogdet() end,
  solve = function(a, b, opts) return a:solve(b, opts) end,
  solve_ex = function(a, b, opts)
    if not Tensor.is_tensor(a) then
      error("solve_ex expects a tensor", 3)
    end
    return a:solve_ex(b, opts)
  end,
  solve_triangular = function(a, b, opts)
    return a:solve_triangular(b, opts)
  end,
  lstsq = function(a, b, opts) return a:lstsq(b, opts) end,
  cholesky = function(a, upper) return a:cholesky(upper) end,
  cholesky_inverse = function(a, upper)
    if not Tensor.is_tensor(a) then
      error("cholesky_inverse expects a tensor", 3)
    end
    return a:cholesky_inverse(upper)
  end,
  cholesky_ex = function(a, opts)
    if not Tensor.is_tensor(a) then
      error("cholesky_ex expects a tensor", 3)
    end
    return a:cholesky_ex(opts)
  end,
  eigh = function(a, uplo)
    if not Tensor.is_tensor(a) then
      error("eigh expects a tensor", 3)
    end
    return a:eigh(uplo)
  end,
  eigvalsh = function(a, uplo)
    if not Tensor.is_tensor(a) then
      error("eigvalsh expects a tensor", 3)
    end
    return a:eigvalsh(uplo)
  end,
  svd = function(a, full_matrices) return a:svd(full_matrices) end,
  svdvals = function(a) return a:svdvals() end,
  qr = function(a, mode) return a:qr(mode) end,
  householder_product = function(a, tau)
    return a:householder_product(tau)
  end,
  lu = function(a) return a:lu() end,
  lu_factor = function(a) return a:lu_factor() end,
  lu_factor_ex = function(a, opts)
    if not Tensor.is_tensor(a) then
      error("lu_factor_ex expects a tensor", 3)
    end
    return a:lu_factor_ex(opts)
  end,
  cholesky_solve = function(b, factor, upper)
    return torch.cholesky_solve(b, factor, upper)
  end,
  lu_solve = function(lu, pivots, b, opts)
    return lu:lu_solve(pivots, b, opts)
  end,
  lu_unpack = function(lu, pivots, opts)
    if not Tensor.is_tensor(lu) then
      error("lu_unpack expects a packed LU tensor", 3)
    end
    return lu:lu_unpack(pivots, opts)
  end,
  ldl_factor = function(a, opts)
    if not Tensor.is_tensor(a) then
      error("ldl_factor expects a tensor", 3)
    end
    return a:ldl_factor(opts)
  end,
  ldl_factor_ex = function(a, opts)
    if not Tensor.is_tensor(a) then
      error("ldl_factor_ex expects a tensor", 3)
    end
    return a:ldl_factor_ex(opts)
  end,
  ldl_solve = function(ld, pivots, b, opts)
    return ld:ldl_solve(pivots, b, opts)
  end,
  pinv = function(a, opts) return a:pinv(opts) end,
  matrix_exp = function(a) return a:matrix_exp() end,
  matrix_power = function(a, n) return a:matrix_power(n) end,
  diagonal = function(a, offset, dim1, dim2)
    if not Tensor.is_tensor(a) then
      error("diagonal expects a tensor", 3)
    end
    return a:diagonal(offset, dim1 == nil and -2 or dim1,
      dim2 == nil and -1 or dim2)
  end,
  vander = function(x, N)
    if not Tensor.is_tensor(x) then
      error("vander expects a tensor", 3)
    end
    return x:vander(N, true)
  end,
  cross = function(a, b, dim)
    if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
      error("cross expects two tensors", 3)
    end
    return a:cross(b, dim)
  end,
  vecdot = function(x, y, dim)
    if not Tensor.is_tensor(x) or not Tensor.is_tensor(y) then
      error("vecdot expects two tensors", 3)
    end
    return x:vecdot(y, dim)
  end,
  vector_norm = function(a, ord, dim, keepdim)
    if not Tensor.is_tensor(a) then
      error("vector_norm expects a tensor", 3)
    end
    return vector_norm_tensor(a, ord, dim, keepdim)
  end,
  norm = function(a, ord, dim, keepdim)
    if not Tensor.is_tensor(a) then
      error("norm expects a tensor", 3)
    end
    if dim == nil then
      if ord == nil then
        return vector_norm_tensor(a, 2, nil, keepdim)
      end
      local rank = a:dim()
      if rank == 1 then
        return vector_norm_tensor(a, ord, 1, keepdim)
      elseif rank == 2 then
        return matrix_norm_tensor(a, ord, 1, 2, keepdim)
      end
      error("norm: if dim is not specified but ord is, the input must be " ..
        "1-D or 2-D", 3)
    elseif type(dim) == "number" then
      return vector_norm_tensor(a, ord, dim, keepdim)
    elseif type(dim) == "table" then
      if #dim == 1 then
        return vector_norm_tensor(a, ord, dim[1], keepdim)
      elseif #dim == 2 then
        return matrix_norm_tensor(a, ord, dim[1], dim[2], keepdim)
      end
      error("norm dim must be an integer or a 1- or 2-element table", 3)
    end
    error("norm dim must be an integer or a table of dimensions", 3)
  end,
  cond = function(a, p)
    local result = cond_tensor(a, p)
    -- Preserve the historical Lua-number result for a plain 2-D matrix.
    if result:dim() == 0 then return result:item() end
    return result
  end,
  matrix_rank = function(a, tol, hermitian)
    if type(tol) == "table" then
      if hermitian ~= nil then
        error("matrix_rank options table cannot be combined with the " ..
          "hermitian argument", 3)
      end
      for key in pairs(tol) do
        if key ~= "tol" and key ~= "rtol" and key ~= "hermitian" then
          error("matrix_rank got unknown option '" .. tostring(key) .. "'", 3)
        end
      end
      return matrix_rank_tensor(a, tol.tol, tol.hermitian, tol.rtol)
    end
    return matrix_rank_tensor(a, tol, hermitian)
  end,
  matrix_norm = function(a, ord, dim1, dim2, keepdim)
    if not Tensor.is_tensor(a) then
      error("matrix_norm expects a tensor", 3)
    end
    local default_dims = dim1 == nil and dim2 == nil
    local result = matrix_norm_tensor(a, ord, dim1, dim2, keepdim)
    -- Preserve the historical Lua-number result for a plain 2-D matrix.
    if default_dims and not keepdim and result:dim() == 0 then
      return result:item()
    end
    return result
  end,
  svd_lowrank = function(a, q, niter)
    if not Tensor.is_tensor(a) or a:dim() ~= 2 then
      error("svd_lowrank expects a 2-D matrix", 3)
    end
    local m, n = a:size(1), a:size(2)
    local limit = math.min(m, n)
    q = q or limit
    if type(q) ~= "number" or q < 1 or q > limit or q % 1 ~= 0 then
      error("svd_lowrank rank must be an integer in 1..min(m, n)", 3)
    end
    local u, s, vh = torch.linalg.svd(a)
    return u:narrow(2, 1, q), s:narrow(1, 1, q), vh:narrow(1, 1, q):t()
  end,
  pca_lowrank = function(a, q, center, niter)
    if not Tensor.is_tensor(a) or a:dim() ~= 2 then
      error("pca_lowrank expects a 2-D matrix", 3)
    end
    local centered = a
    if center ~= false then
      centered = a:sub(a:mean(1, true))
    end
    return torch.linalg.svd_lowrank(centered, q, niter)
  end,
  polar = function(a)
    if not Tensor.is_tensor(a) or a:dim() ~= 2 or
        a:size(1) ~= a:size(2) then
      error("polar expects a square matrix", 3)
    end
    local u, s, vh = torch.linalg.svd(a)
    local unitary = u:mm(vh)
    local positive = vh:t():mm(torch.diag(s)):mm(vh)
    return unitary, positive
  end,
}

-- Multiply two or more matrices with an optimal parenthesization. The first
-- and last operands may be 1-D vectors, matching torch.linalg.multi_dot; all
-- middle operands must be 2-D. The dynamic program minimizes scalar
-- multiplications before building the expression, and matmul carries the
-- autograd graph.
local function linalg_define(name, fn)
  if torch.linalg[name] == nil then torch.linalg[name] = fn end
end

linalg_define("svd", function(a, full_matrices)
  if not Tensor.is_tensor(a) then error("torch.linalg.svd expects a tensor", 3) end
  if full_matrices == nil then full_matrices = true end
  return a:svd(full_matrices)
end)

linalg_define("svdvals", function(a)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.svdvals expects a tensor", 3)
  end
  return a:svdvals()
end)

linalg_define("qr", function(a, mode)
  if not Tensor.is_tensor(a) then error("torch.linalg.qr expects a tensor", 3) end
  return a:qr(mode)
end)

linalg_define("cholesky", function(a, upper)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.cholesky expects a tensor", 3)
  end
  return a:cholesky(upper)
end)

linalg_define("solve", function(a, b, options)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.linalg.solve expects two tensors", 3)
  end
  return a:solve(b, options)
end)

linalg_define("det", function(a)
  if not Tensor.is_tensor(a) then error("torch.linalg.det expects a tensor", 3) end
  return a:det()
end)

linalg_define("slogdet", function(a)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.slogdet expects a tensor", 3)
  end
  return a:slogdet()
end)

linalg_define("lstsq", function(a, b, options)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.linalg.lstsq expects two tensors", 3)
  end
  return a:lstsq(b, options)
end)

linalg_define("pinv", function(a, options)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.pinv expects a tensor", 3)
  end
  return a:pinv(options)
end)

linalg_define("inv", function(a)
  if not Tensor.is_tensor(a) then error("torch.linalg.inv expects a tensor", 3) end
  return a:inverse()
end)

linalg_define("matrix_rank", function(a, tol, hermitian)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.matrix_rank expects a tensor", 3)
  end
  if a:dim() ~= 2 then
    error("torch.linalg.matrix_rank currently expects a 2-D matrix", 3)
  end
  local values
  if hermitian then
    values = a:eigvalsh():abs()
  else
    values = a:svdvals()
  end
  if values:numel() == 0 then return 0 end
  if tol == nil then
    local eps = a:dtype() == "float64" and 2.220446049250313e-16 or
      1.1920928955078125e-7
    tol = math.max(a:size(1), a:size(2)) * eps * values:max():item()
  end
  local count = 0
  for index = 1, values:numel() do
    if values:get(index) > tol then count = count + 1 end
  end
  return count
end)

linalg_define("cond", function(a, p)
  if not Tensor.is_tensor(a) then error("torch.linalg.cond expects a tensor", 3) end
  if a:dim() ~= 2 then
    error("torch.linalg.cond currently expects a 2-D matrix", 3)
  end
  p = p or 2
  if p == 2 then
    local values = a:svdvals()
    local largest, smallest = values:max():item(), values:min():item()
    if smallest == 0 then return math.huge end
    return largest / smallest
  elseif p == "fro" then
    local inverse = a:inverse()
    return a:norm("fro"):item() * inverse:norm("fro"):item()
  end
  error("torch.linalg.cond supports p = 2 or 'fro'", 3)
end)

linalg_define("inv_ex", function(a, options)
  if not Tensor.is_tensor(a) then error("torch.linalg.inv_ex expects a tensor", 3) end
  return a:inv_ex(options)
end)

linalg_define("tensorinv", function(a, ind)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.tensorinv expects a tensor", 3)
  end
  return a:tensorinv(ind)
end)

linalg_define("tensorsolve", function(a, b, dims)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.linalg.tensorsolve expects two tensors", 3)
  end
  return a:tensorsolve(b, dims)
end)

linalg_define("cholesky_inverse", function(a, upper)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.cholesky_inverse expects a tensor", 3)
  end
  return a:cholesky_inverse(upper)
end)

linalg_define("cholesky_ex", function(a, options)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.cholesky_ex expects a tensor", 3)
  end
  return a:cholesky_ex(options)
end)

linalg_define("eigh", function(a, uplo)
  if not Tensor.is_tensor(a) then error("torch.linalg.eigh expects a tensor", 3) end
  return a:eigh(uplo)
end)

linalg_define("eigvalsh", function(a, uplo)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.eigvalsh expects a tensor", 3)
  end
  return a:eigvalsh(uplo)
end)

linalg_define("householder_product", function(a, tau)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.householder_product expects a tensor", 3)
  end
  return a:householder_product(tau)
end)

linalg_define("solve_triangular", function(a, b, options)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.linalg.solve_triangular expects two tensors", 3)
  end
  return a:solve_triangular(b, options)
end)

linalg_define("solve_ex", function(a, b, options)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.linalg.solve_ex expects two tensors", 3)
  end
  return a:solve_ex(b, options)
end)

linalg_define("lu", function(a)
  if not Tensor.is_tensor(a) then error("torch.linalg.lu expects a tensor", 3) end
  return a:lu()
end)

linalg_define("lu_factor", function(a)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.lu_factor expects a tensor", 3)
  end
  return a:lu_factor()
end)

linalg_define("lu_factor_ex", function(a, options)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.lu_factor_ex expects a tensor", 3)
  end
  return a:lu_factor_ex(options)
end)

linalg_define("lu_solve", function(lu, pivots, b, options)
  if not Tensor.is_tensor(lu) or not Tensor.is_tensor(pivots) or
      not Tensor.is_tensor(b) then
    error("torch.linalg.lu_solve expects lu, pivots and b tensors", 3)
  end
  return lu:lu_solve(pivots, b, options)
end)

linalg_define("lu_unpack", function(lu, pivots, options)
  if not Tensor.is_tensor(lu) or not Tensor.is_tensor(pivots) then
    error("torch.linalg.lu_unpack expects lu and pivots tensors", 3)
  end
  return lu:lu_unpack(pivots, options)
end)

linalg_define("matrix_power", function(a, n)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.matrix_power expects a tensor", 3)
  end
  return a:matrix_power(n)
end)

linalg_define("ldl_factor", function(a, options)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.ldl_factor expects a tensor", 3)
  end
  return a:ldl_factor(options)
end)

linalg_define("ldl_factor_ex", function(a, options)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.ldl_factor_ex expects a tensor", 3)
  end
  return a:ldl_factor_ex(options)
end)

linalg_define("ldl_solve", function(ld, pivots, b, options)
  if not Tensor.is_tensor(ld) or not Tensor.is_tensor(pivots) or
      not Tensor.is_tensor(b) then
    error("torch.linalg.ldl_solve expects ld, pivots and b tensors", 3)
  end
  return ld:ldl_solve(pivots, b, options)
end)

if torch.linalg.vector_norm == nil then
  torch.linalg.vector_norm = torch.linalg.norm
end
if torch.linalg.matrix_norm == nil then
  torch.linalg.matrix_norm = torch.linalg.norm
end

function torch.linalg.eig(a)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.eig expects a tensor", 3)
  end
  if a:dim() < 2 or a:size(a:dim() - 1) ~= a:size(a:dim()) then
    error("torch.linalg.eig expects square matrices", 3)
  end
  if not a:is_floating_point() then
    error("torch.linalg.eig expects a floating-point tensor", 3)
  end
  local values = ffi.new("lt_tensor*[1]")
  local vectors = ffi.new("lt_tensor*[1]")
  local status = lib.lt_linalg_eig(a.h, values, vectors)
  if status ~= 0 then error(ffi.string(lib.lt_last_error()), 3) end
  return Tensor._wrap_pointer(values[0]), Tensor._wrap_pointer(vectors[0])
end

function torch.linalg.eigvals(a)
  if not Tensor.is_tensor(a) then
    error("torch.linalg.eigvals expects a tensor", 3)
  end
  if a:dim() < 2 or a:size(a:dim() - 1) ~= a:size(a:dim()) then
    error("torch.linalg.eigvals expects square matrices", 3)
  end
  if not a:is_floating_point() then
    error("torch.linalg.eigvals expects a floating-point tensor", 3)
  end
  local pointer = lib.lt_linalg_eigvals(a.h)
  if pointer == nil then error(ffi.string(lib.lt_last_error()), 3) end
  return Tensor._wrap_pointer(pointer)
end

function torch.linalg.multi_dot(tensors)
  if type(tensors) ~= "table" then
    error("multi_dot expects a table of tensors", 3)
  end
  local count = #tensors
  if count < 2 then
    error("multi_dot expects at least two tensors", 3)
  end
  for i = 1, count do
    if not Tensor.is_tensor(tensors[i]) then
      error("multi_dot expects tensors; entry " .. i .. " is " ..
        type(tensors[i]), 3)
    end
  end
  local dtype = tensors[1]:dtype()
  if dtype ~= "float16" and dtype ~= "float32" and dtype ~= "float64" then
    error("multi_dot supports float16, float32, and float64 tensors", 3)
  end
  for i = 2, count do
    if tensors[i]:dtype() ~= dtype then
      error("multi_dot expects all tensors to share one dtype", 3)
    end
  end
  for i = 1, count do
    local rank = tensors[i]:dim()
    if i == 1 or i == count then
      if rank ~= 1 and rank ~= 2 then
        error("multi_dot expects the first and last tensors to be 1-D or 2-D", 3)
      end
    elseif rank ~= 2 then
      error("multi_dot expects middle tensors to be 2-D", 3)
    end
  end

  local matrices = {}
  for i = 1, count do matrices[i] = tensors[i] end
  local first_vector = matrices[1]:dim() == 1
  local last_vector = matrices[count]:dim() == 1
  if first_vector then
    matrices[1] = matrices[1]:reshape(1, matrices[1]:size(1))
  end
  if last_vector then
    matrices[count] = matrices[count]:reshape(matrices[count]:size(1), 1)
  end
  for i = 1, count - 1 do
    if matrices[i]:size(2) ~= matrices[i + 1]:size(1) then
      error(string.format(
        "multi_dot: tensors %d and %d with shapes [%d, %d] and [%d, %d] " ..
        "cannot be multiplied", i, i + 1,
        matrices[i]:size(1), matrices[i]:size(2),
        matrices[i + 1]:size(1), matrices[i + 1]:size(2)), 3)
    end
  end

  local dimensions = { matrices[1]:size(1) }
  for i = 1, count do
    dimensions[i + 1] = matrices[i]:size(2)
  end
  local cost, split = {}, {}
  for i = 1, count do
    cost[i], split[i] = {}, {}
    cost[i][i] = 0
  end
  for length = 2, count do
    for i = 1, count - length + 1 do
      local j = i + length - 1
      local best, best_split
      for k = i, j - 1 do
        local candidate = cost[i][k] + cost[k + 1][j] +
          dimensions[i] * dimensions[k + 1] * dimensions[j + 1]
        if best == nil or candidate < best then
          best, best_split = candidate, k
        end
      end
      cost[i][j], split[i][j] = best, best_split
    end
  end

  local function multiply(i, j)
    if i == j then return matrices[i] end
    local k = split[i][j]
    return multiply(i, k):matmul(multiply(k + 1, j))
  end
  local result = multiply(1, count)
  if first_vector then result = result:squeeze(1) end
  if last_vector then result = result:squeeze(-1) end
  return result
end

-- Contract the last `dims` dimensions of `a` with the first `dims` of `b`,
-- or the dimensions named by a {a_dims, b_dims} pair. Free dimensions keep
-- their order in the result: a's free dimensions followed by b's. The
-- contraction is a permute/reshape/matmul, so autograd works throughout.
function torch.tensordot(a, b, dims)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("tensordot expects two tensors", 3)
  end
  if a:dim() < 1 or b:dim() < 1 then
    error("tensordot expects tensors with at least one dimension", 3)
  end
  if a:dtype_id() ~= b:dtype_id() then
    error("tensordot expects both tensors to share a dtype", 3)
  end
  if dims == nil then dims = 2 end

  local a_dims, b_dims = {}, {}
  if type(dims) == "number" then
    if dims ~= dims or dims % 1 ~= 0 or dims < 0 or dims == math.huge then
      error("tensordot dims must be a non-negative integer", 3)
    end
    dims = math.floor(dims)
    if dims > a:dim() or dims > b:dim() then
      error("tensordot dims exceeds the rank of an input", 3)
    end
    for i = 1, dims do
      a_dims[i] = a:dim() - dims + i
      b_dims[i] = i
    end
  elseif type(dims) == "table" then
    if #dims ~= 2 or type(dims[1]) ~= "table" or
        type(dims[2]) ~= "table" then
      error("tensordot dims must be an integer or a {a_dims, b_dims} pair", 3)
    end
    if #dims[1] ~= #dims[2] then
      error("tensordot dims lists must have the same length", 3)
    end
    for i = 1, #dims[1] do
      a_dims[i] = linalg_dim(dims[1][i], a:dim(), "tensordot")
      b_dims[i] = linalg_dim(dims[2][i], b:dim(), "tensordot")
    end
  else
    error("tensordot dims must be an integer or a table", 3)
  end

  local a_seen, b_seen = {}, {}
  for i = 1, #a_dims do
    if a_seen[a_dims[i]] then
      error("tensordot a_dims must not repeat dimensions", 3)
    end
    if b_seen[b_dims[i]] then
      error("tensordot b_dims must not repeat dimensions", 3)
    end
    a_seen[a_dims[i]] = true
    b_seen[b_dims[i]] = true
  end
  for i = 1, #a_dims do
    local a_size = a:size(a_dims[i])
    local b_size = b:size(b_dims[i])
    if a_size ~= b_size then
      error(string.format(
        "tensordot dimension %d has mismatched sizes: %d vs %d",
        i, a_size, b_size), 3)
    end
  end

  local a_free, b_free = {}, {}
  for i = 1, a:dim() do
    if not a_seen[i] then a_free[#a_free + 1] = i end
  end
  for i = 1, b:dim() do
    if not b_seen[i] then b_free[#b_free + 1] = i end
  end

  local function size_product(tensor, dimensions)
    local product = 1
    for i = 1, #dimensions do
      product = product * tensor:size(dimensions[i])
    end
    return product
  end
  local rows = size_product(a, a_free)
  local inner = size_product(a, a_dims)
  local columns = size_product(b, b_free)

  local a_permutation, b_permutation = {}, {}
  for i = 1, #a_free do a_permutation[#a_permutation + 1] = a_free[i] end
  for i = 1, #a_dims do a_permutation[#a_permutation + 1] = a_dims[i] end
  for i = 1, #b_dims do b_permutation[#b_permutation + 1] = b_dims[i] end
  for i = 1, #b_free do b_permutation[#b_permutation + 1] = b_free[i] end

  local left = a:permute(unpack(a_permutation)):reshape(rows, inner)
  local right = b:permute(unpack(b_permutation)):reshape(inner, columns)
  local out_shape = {}
  for i = 1, #a_free do
    out_shape[#out_shape + 1] = a:size(a_free[i])
  end
  for i = 1, #b_free do
    out_shape[#out_shape + 1] = b:size(b_free[i])
  end
  return left:matmul(right):reshape(out_shape)
end

function torch.cholesky_inverse(a, upper)
  if not Tensor.is_tensor(a) then
    error("torch.cholesky_inverse expects a tensor", 2)
  end
  return a:cholesky_inverse(upper)
end

function torch.cholesky_solve(b, factor, upper)
  if not Tensor.is_tensor(b) then
    error("torch.cholesky_solve expects a right-hand side tensor", 2)
  end
  return b:cholesky_solve(factor, upper)
end

function torch.lu_unpack(lu, pivots, opts)
  if not Tensor.is_tensor(lu) then
    error("torch.lu_unpack expects a packed LU tensor", 2)
  end
  return lu:lu_unpack(pivots, opts)
end

function torch.diagonal(a, offset, dim1, dim2)
  if not Tensor.is_tensor(a) then
    error("torch.diagonal expects a tensor", 2)
  end
  return a:diagonal(offset, dim1, dim2)
end

function torch.tril(a, diagonal)
  if not Tensor.is_tensor(a) then
    error("torch.tril expects a tensor", 2)
  end
  return a:tril(diagonal)
end

function torch.triu(a, diagonal)
  if not Tensor.is_tensor(a) then
    error("torch.triu expects a tensor", 2)
  end
  return a:triu(diagonal)
end

local function triangular_indices(row, col, diagonal, opts, keep_lower, name)
  local function size_argument(value, which)
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or
        value < 0 or value == math.huge then
      error(name .. " " .. which .. " must be a non-negative integer", 3)
    end
    return math.floor(value)
  end
  row = size_argument(row, "row")
  col = size_argument(col, "col")
  diagonal = diagonal == nil and 0 or diagonal
  if type(diagonal) ~= "number" or diagonal ~= diagonal or
      diagonal % 1 ~= 0 or diagonal == math.huge or diagonal == -math.huge then
    error(name .. " diagonal must be an integer", 3)
  end
  diagonal = math.floor(diagonal)

  local dtype
  if opts ~= nil then
    if type(opts) ~= "table" then
      error(name .. " options must be a table", 3)
    end
    for key in pairs(opts) do
      if key ~= "dtype" and key ~= "device" then
        error(name .. " got unknown option '" .. tostring(key) .. "'", 3)
      end
    end
    if opts.device ~= nil and opts.device ~= "cpu" then
      error(name .. " only supports the CPU device", 3)
    end
    dtype = opts.dtype
  end

  local result
  if row == 0 or col == 0 then
    result = torch.zeros(2, 0, { dtype = torch.int64 })
  else
    local rows = torch.arange(row, { dtype = torch.int64 }):reshape(row, 1)
    local columns = torch.arange(col, { dtype = torch.int64 }):reshape(1, col)
    local offsets = columns:sub(rows)
    local mask
    if keep_lower then
      mask = offsets:le(diagonal)
    else
      mask = offsets:ge(diagonal)
    end
    result = mask:nonzero():t():contiguous()
  end
  if dtype ~= nil then
    result = result:to(dtype)
  end
  return result
end

function torch.tril_indices(row, col, diagonal, opts)
  return triangular_indices(row, col, diagonal, opts, true, "tril_indices")
end

function torch.triu_indices(row, col, diagonal, opts)
  return triangular_indices(row, col, diagonal, opts, false, "triu_indices")
end

function torch.trace(a)
  if not Tensor.is_tensor(a) then
    error("torch.trace expects a tensor", 2)
  end
  return a:trace()
end

function torch.diag(a, diagonal)
  if not Tensor.is_tensor(a) then
    error("torch.diag expects a tensor", 2)
  end
  return a:diag(diagonal)
end

function torch.diag_embed(a, diagonal)
  if not Tensor.is_tensor(a) then
    error("torch.diag_embed expects a tensor", 2)
  end
  return a:diag_embed(diagonal)
end

function torch.diagflat(a, diagonal)
  if not Tensor.is_tensor(a) then
    error("torch.diagflat expects a tensor", 2)
  end
  return a:reshape(-1):diag(diagonal)
end

function torch.vander(x, N, increasing)
  if not Tensor.is_tensor(x) then
    error("torch.vander expects a tensor", 2)
  end
  if x:dim() ~= 1 then
    error("torch.vander expects a 1-D tensor", 2)
  end
  if increasing ~= nil and type(increasing) ~= "boolean" then
    error("torch.vander increasing must be a boolean", 2)
  end
  return x:vander(N, increasing == true)
end

function torch.cross(a, b, dim)
  if not Tensor.is_tensor(a) or not Tensor.is_tensor(b) then
    error("torch.cross expects two tensors", 2)
  end
  return a:cross(b, dim)
end

function torch.mv(matrix, vector)
  return matrix:mv(vector)
end

function torch.outer(a, b)
  return a:outer(b)
end

function torch.kron(a, b)
  if not Tensor.is_tensor(a) then
    error("torch.kron expects a tensor as its first argument", 2)
  end
  return a:kron(b)
end

function torch.ger(a, b)
  a = Tensor.is_tensor(a) and a or torch.tensor(a)
  b = Tensor.is_tensor(b) and b or torch.tensor(b)
  if a:dim() ~= 1 or b:dim() ~= 1 then
    error("ger expects two 1-D tensors", 2)
  end
  return a:outer(b)
end

-- Einstein summation ---------------------------------------------------------

-- ATen parses the equation again and remains the authority on rank/shape
-- errors; this pre-pass rejects malformed equations and operand-count
-- mismatches with Lua-level messages before crossing the FFI boundary.
local function check_einsum_subscript(subscript, what)
  local i, ellipses = 1, 0
  while i <= #subscript do
    local ch = subscript:sub(i, i)
    if ch == "." then
      if subscript:sub(i, i + 2) ~= "..." then
        error("einsum: invalid '.' in " .. what ..
          " (use '...' for an ellipsis)", 3)
      end
      ellipses = ellipses + 1
      if ellipses > 1 then
        error("einsum: more than one ellipsis in " .. what, 3)
      end
      i = i + 3
    elseif ch:match("[a-zA-Z]") then
      i = i + 1
    else
      error("einsum: invalid character '" .. ch .. "' in " .. what ..
        " (subscripts must be letters)", 3)
    end
  end
end

local function normalize_einsum(equation, operand_count)
  local compact = equation:gsub("%s+", "")
  local arrow = compact:find("->", 1, true)
  local input, output = compact, nil
  if arrow then
    input = compact:sub(1, arrow - 1)
    output = compact:sub(arrow + 2)
    if output:find("->", 1, true) then
      error("einsum: equation contains more than one '->'", 3)
    end
  end
  local terms = {}
  for term in (input .. ","):gmatch("(.-),") do
    terms[#terms + 1] = term
  end
  if #terms ~= operand_count then
    error(string.format(
      "einsum: equation describes %d operand(s) but %d tensor(s) were given",
      #terms, operand_count), 3)
  end
  local available = {}
  for i, term in ipairs(terms) do
    check_einsum_subscript(term, "operand " .. i)
    for ch in term:gmatch("[a-zA-Z]") do
      available[ch] = true
    end
  end
  if output then
    check_einsum_subscript(output, "the output")
    local seen = {}
    for ch in output:gmatch("[a-zA-Z]") do
      if seen[ch] then
        error("einsum: output subscript '" .. ch ..
          "' appears more than once", 3)
      end
      seen[ch] = true
      if not available[ch] then
        error("einsum: output subscript '" .. ch ..
          "' does not appear in any input operand", 3)
      end
    end
  end
  return compact
end

function torch.einsum(equation, ...)
  if type(equation) ~= "string" then
    error("torch.einsum expects the equation string as its first argument", 2)
  end
  local count = select("#", ...)
  if count == 0 then
    error("torch.einsum expects at least one tensor operand", 2)
  end
  local operands = { ... }
  for i = 1, count do
    if not Tensor.is_tensor(operands[i]) then
      error("einsum expects tensor operands; operand " .. i .. " is " ..
        type(operands[i]), 3)
    end
    if operands[i]:dtype() == "bool" then
      error("einsum does not support bool operands; cast them to a numeric " ..
        "dtype first", 3)
    end
  end
  local first_dtype = operands[1]:dtype()
  for i = 2, count do
    if operands[i]:dtype() ~= first_dtype then
      error(string.format(
        "einsum expects operands with one dtype; operand 1 is %s but " ..
        "operand %d is %s", first_dtype, i, operands[i]:dtype()), 3)
    end
  end
  local normalized = normalize_einsum(equation, count)
  local array = ffi.new("lt_tensor*[?]", count)
  for i = 1, count do
    array[i - 1] = operands[i].h
  end
  return Tensor._wrap(lib.lt_einsum(array, count, normalized))
end

function torch.addmm(input, mat1, mat2, beta, alpha)
  return input:addmm(mat1, mat2, beta, alpha)
end

function torch.baddbmm(input, batch1, batch2, beta, alpha)
  return input:baddbmm(batch1, batch2, beta, alpha)
end

function torch.inner(first, second)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) then
    error("torch.inner expects two tensors", 2)
  end
  if first:size(-1) ~= second:size(-1) then
    error("torch.inner expects matching last dimensions", 2)
  end
  return first:mul(second):sum(-1)
end

function torch.addmv(input, matrix, vector, beta, alpha)
  beta = beta or 1
  alpha = alpha or 1
  return input:mul(beta):add(matrix:mv(vector):mul(alpha))
end

function torch.addbmm(input, batch1, batch2, beta, alpha)
  beta = beta or 1
  alpha = alpha or 1
  return input:mul(beta):add(torch.bmm(batch1, batch2):sum(1):mul(alpha))
end

function torch.addr(input, first, second, beta, alpha)
  beta = beta or 1
  alpha = alpha or 1
  return input:mul(beta):add(first:outer(second):mul(alpha))
end

function torch.bilinear(first, second, weight, bias)
  if not Tensor.is_tensor(first) or not Tensor.is_tensor(second) or
      not Tensor.is_tensor(weight) then
    error("torch.bilinear expects input tensors and a weight tensor", 2)
  end
  if first:dim() ~= 2 or second:dim() ~= 2 or weight:dim() ~= 3 then
    error("torch.bilinear expects 2-D inputs and a 3-D weight", 2)
  end
  local output = torch.einsum("bi,oij,bj->bo", first, weight, second)
  if bias ~= nil then
    if not Tensor.is_tensor(bias) or bias:dim() ~= 1 or
        bias:size(1) ~= weight:size(1) then
      error("torch.bilinear bias must be a 1-D tensor matching the output",
        2)
    end
    output = output:add(bias)
  end
  return output
end

-- threading ------------------------------------------------------------------

function torch.set_num_threads(count)
  if type(count) ~= "number" or count < 1 then
    error("set_num_threads expects a positive integer", 2)
  end
  lib.lt_set_num_threads(count)
end

local flush_denormal_value = false

function torch.set_flush_denormal(enabled)
  local result = lib.lt_set_flush_denormal(enabled and 1 or 0)
  if result == 0 and (enabled and 1 or 0) ~= 0 then
    return false
  end
  flush_denormal_value = enabled and true or false
  return result ~= 0
end

function torch.get_flush_denormal()
  return flush_denormal_value
end

function torch.set_num_interop_threads(count)
  if type(count) ~= "number" or count < 1 or count % 1 ~= 0 then
    error("set_num_interop_threads expects a positive integer", 2)
  end
  if lib.lt_set_num_interop_threads(count) ~= 0 then
    error(ffi.string(lib.lt_last_error()), 2)
  end
end

function torch.get_num_interop_threads()
  return lib.lt_get_num_interop_threads()
end

torch.cpu = torch.cpu or {}

local function proc_memory()
  local file = io.open("/proc/self/status", "r")
  if file == nil then return nil end
  local values = {}
  for line in file:lines() do
    local key, amount = line:match("^(Vm%a+):%s*(%d+)%s*kB")
    if key ~= nil then values[key] = tonumber(amount) * 1024 end
  end
  file:close()
  return values
end

function torch.set_gc_threshold_mb(megabytes)
  if type(megabytes) ~= "number" or megabytes < 0 then
    error("set_gc_threshold_mb expects a non-negative number", 2)
  end
  return Tensor._set_gc_threshold(megabytes * 1024 * 1024)
end

function torch.get_gc_threshold_mb()
  return Tensor._get_gc_threshold() / (1024 * 1024)
end

function torch.memory_allocated()
  return Tensor._memory_stats().allocated_bytes
end

function torch.max_memory_allocated()
  return Tensor._memory_stats().peak_bytes
end

function torch.memory_stats()
  return Tensor._memory_stats()
end

function torch.reset_peak_memory_stats()
  return Tensor._reset_peak_memory_stats()
end

function torch.cpu.memory_info()
  local values = proc_memory()
  if values == nil then
    error("memory_info is only available on Linux /proc systems", 2)
  end
  return {
    rss = values.VmRSS or 0,
    virtual = values.VmSize or 0,
    data = values.VmData or 0,
  }
end

function torch.cpu.memory_summary()
  local info = torch.cpu.memory_info()
  local tensor_bytes = torch.memory_allocated()
  local overhead = math.max(info.rss - tensor_bytes, 0)
  return {
    rss = info.rss,
    tensor_bytes = tensor_bytes,
    overhead = overhead,
    overhead_ratio = info.rss > 0 and overhead / info.rss or 0,
    tensor_count = torch.memory_stats().tensor_count,
    gc_threshold = torch.get_gc_threshold_mb(),
  }
end

function torch.cpu.synchronize()
  return true
end

function torch.cpu.empty_cache()
  local before = torch.memory_allocated()
  collectgarbage("collect")
  collectgarbage("collect")
  return math.max(before - torch.memory_allocated(), 0)
end

function torch.cpu.memory_usage()
  return torch.cpu.memory_info().rss
end

function torch.get_cpu_capability()
  return ffi.string(lib.lt_get_cpu_capability())
end

function torch.show_config()
  return ffi.string(lib.lt_show_config())
end

function torch.parallel_info()
  return ffi.string(lib.lt_parallel_info())
end

function torch.get_num_threads()
  return lib.lt_get_num_threads()
end

-- utilities ------------------------------------------------------------------

local initial_seed_value = 0

function torch.manual_seed(seed)
  lib.lt_manual_seed(seed)
  initial_seed_value = seed
  return seed
end

function torch.initial_seed()
  return initial_seed_value
end

function torch.seed()
  local out = ffi.new("uint64_t[1]")
  if lib.lt_seed(out) ~= 0 then
    error(ffi.string(lib.lt_last_error()), 2)
  end
  return tonumber(out[0])
end

function torch.get_rng_state()
  local pointer = lib.lt_get_rng_state()
  if pointer == nil then
    error(ffi.string(lib.lt_last_error()), 2)
  end
  return Tensor._wrap(pointer)
end

function torch.set_rng_state(state)
  if not Tensor.is_tensor(state) then
    error("torch.set_rng_state expects a tensor", 2)
  end
  if lib.lt_set_rng_state(state.h) ~= 0 then
    error(ffi.string(lib.lt_last_error()), 2)
  end
end

torch.random = {
  manual_seed = torch.manual_seed,
  seed = torch.seed,
  get_rng_state = torch.get_rng_state,
  set_rng_state = torch.set_rng_state,
  initial_seed = torch.initial_seed,
}

function torch.set_default_dtype(dtype)
  default_dtype = Tensor.resolve_dtype(dtype)
end

function torch.get_default_dtype()
  return default_dtype
end

function torch.save(t, path)
  if not Tensor.is_tensor(t) then
    error("torch.save expects a tensor", 2)
  end
  return t:save(path)
end

function torch.load(path)
  return Tensor._wrap(lib.lt_load(path))
end

function torch.print(t)
  if not Tensor.is_tensor(t) then
    error("torch.print expects a tensor", 2)
  end
  print(t:format())
end

function torch.is_signed(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_signed expects a tensor", 2)
  end
  return tensor:is_signed()
end

function torch.complex(real, imag)
  if not Tensor.is_tensor(real) or not Tensor.is_tensor(imag) then
    error("torch.complex expects two tensors", 3)
  end
  if not torch.is_same_size(real, imag) then
    error("torch.complex real and imag must have the same shape", 3)
  end
  if not real:is_floating_point() or not imag:is_floating_point() then
    error("torch.complex expects floating-point parts", 3)
  end
  if real:dtype() ~= imag:dtype() then
    error("torch.complex parts must share a dtype", 3)
  end
  local complex = Tensor._wrap_pointer(lib.lt_complex(real.h, imag.h))
  local expected = real:dtype_id() == 1 and torch.complex128 or torch.complex64
  if complex:dtype_id() ~= expected then
    error("torch.complex unsupported dtype combination", 3)
  end
  return complex
end

function torch.real(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.real expects a tensor", 2)
  end
  return tensor:real()
end

function torch.view_as_complex(tensor)
  if not Tensor.is_tensor(tensor) or tensor:dim() < 1 or
      tensor:size(tensor:dim()) ~= 2 then
    error("torch.view_as_complex expects a tensor with last dimension 2", 2)
  end
  local dim = tensor:dim()
  return torch.complex(tensor:select(dim, 1), tensor:select(dim, 2))
end

function torch.conj(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.conj expects a tensor", 2)
  end
  return tensor:conj()
end

function torch.conj_physical(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.conj_physical expects a tensor", 2)
  end
  return tensor:conj()
end

function torch.resolve_conj(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.resolve_conj expects a tensor", 2)
  end
  return tensor
end

function torch.resolve_neg(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.resolve_neg expects a tensor", 2)
  end
  return tensor
end

function torch.angle(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.angle expects a tensor", 2)
  end
  if tensor:is_complex() then
    return torch.atan2(torch.imag(tensor), torch.real(tensor))
  end
  return tensor:lt(0):to(tensor:dtype()):mul(math.pi)
end

function torch.polar(abs, angle)
  if not Tensor.is_tensor(abs) or not Tensor.is_tensor(angle) then
    error("torch.polar expects abs and angle tensors", 2)
  end
  return torch.complex(abs:mul(angle:cos()), abs:mul(angle:sin()))
end

function torch.imag(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.imag expects a tensor", 2)
  end
  return tensor:imag()
end

function torch.adjoint(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.adjoint expects a tensor", 2)
  end
  return tensor:adjoint()
end

function torch.view_as_real(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.view_as_real expects a tensor", 2)
  end
  return tensor:view_as_real()
end

torch.pi = math.pi

function torch.is_same_size(left, right)
  if not Tensor.is_tensor(left) or not Tensor.is_tensor(right) then
    error("torch.is_same_size expects two tensors", 2)
  end
  local first, second = left:sizes(), right:sizes()
  if #first ~= #second then return false end
  for dimension = 1, #first do
    if first[dimension] ~= second[dimension] then return false end
  end
  return true
end

function torch.is_floating_point(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_floating_point expects a tensor", 2)
  end
  return tensor:is_floating_point()
end

function torch.is_complex(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_complex expects a tensor", 2)
  end
  return tensor:is_complex()
end

function torch.is_conj(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_conj expects a tensor", 2)
  end
  return tensor:is_conj()
end

function torch.is_neg(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_neg expects a tensor", 2)
  end
  return tensor:is_neg()
end

function torch.numel(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.numel expects a tensor", 2)
  end
  return tensor:numel()
end

function torch.is_nonzero(tensor)
  if not Tensor.is_tensor(tensor) then
    error("torch.is_nonzero expects a tensor", 2)
  end
  if tensor:numel() ~= 1 then
    error("torch.is_nonzero expects a single-element tensor", 2)
  end
  local value = tensor:item()
  if type(value) == "boolean" then
    return value
  end
  return value ~= 0
end

function torch.dtype_name(dtype)
  return Tensor.dtype_names[Tensor.resolve_dtype(dtype)]
end

-- Lazily attach the higher-level packages.  Lazy loading avoids a require
-- cycle when the user starts with `require("torch.nn")`.
setmetatable(torch, {
  __index = function(self, key)
    if key == "nn" or key == "optim" or key == "utils" then
      local package = require("torch." .. key)
      rawset(self, key, package)
      return package
    end
    return nil
  end,
})

local function polynomial_degree(n, name)
  if type(n) ~= "number" or n < 0 or n % 1 ~= 0 then
    error(name .. " degree must be a non-negative integer", 2)
  end
  return n
end

local function polynomial_input(input, name)
  if not Tensor.is_tensor(input) then
    error(name .. " expects a tensor", 2)
  end
  return input
end

local function chebyshev_recurrence(input, n, second_kind)
  if n == 0 then return torch.ones_like(input) end
  if n == 1 then
    return second_kind and input:mul(2) or input:clone()
  end
  local previous = torch.ones_like(input)
  local current = second_kind and input:mul(2) or input:clone()
  for k = 2, n do
    local next_value = input:mul(current):mul(2):sub(previous)
    previous, current = current, next_value
  end
  return current
end

local function chebyshev_third_kind(input, n, positive)
  if n == 0 then return torch.ones_like(input) end
  if n == 1 then
    return positive and input:mul(2):add(1) or input:mul(2):sub(1)
  end
  local previous = torch.ones_like(input)
  local current = positive and input:mul(2):add(1) or input:mul(2):sub(1)
  for k = 2, n do
    local next_value = input:mul(current):mul(2):sub(previous)
    previous, current = current, next_value
  end
  return current
end

function torch.chebyshev_polynomial_t(input, n)
  polynomial_input(input, "chebyshev_polynomial_t")
  return chebyshev_recurrence(input, polynomial_degree(n,
    "chebyshev_polynomial_t"), false)
end

function torch.chebyshev_polynomial_u(input, n)
  polynomial_input(input, "chebyshev_polynomial_u")
  return chebyshev_recurrence(input, polynomial_degree(n,
    "chebyshev_polynomial_u"), true)
end

function torch.chebyshev_polynomial_v(input, n)
  polynomial_input(input, "chebyshev_polynomial_v")
  return chebyshev_third_kind(input, polynomial_degree(n,
    "chebyshev_polynomial_v"), false)
end

function torch.chebyshev_polynomial_w(input, n)
  polynomial_input(input, "chebyshev_polynomial_w")
  return chebyshev_third_kind(input, polynomial_degree(n,
    "chebyshev_polynomial_w"), true)
end

function torch.hermite_polynomial_h(input, n)
  polynomial_input(input, "hermite_polynomial_h")
  n = polynomial_degree(n, "hermite_polynomial_h")
  if n == 0 then return torch.ones_like(input) end
  if n == 1 then return input:mul(2) end
  local previous = torch.ones_like(input)
  local current = input:mul(2)
  for k = 2, n do
    local next_value = input:mul(current):mul(2):sub(
      previous:mul(2 * (k - 1)))
    previous, current = current, next_value
  end
  return current
end

function torch.legendre_polynomial_p(input, n)
  polynomial_input(input, "legendre_polynomial_p")
  n = polynomial_degree(n, "legendre_polynomial_p")
  if n == 0 then return torch.ones_like(input) end
  if n == 1 then return input:clone() end
  local previous = torch.ones_like(input)
  local current = input:clone()
  for k = 2, n do
    local next_value = input:mul(current):mul(2 * k - 1)
      :sub(previous:mul(k - 1)):div(k)
    previous, current = current, next_value
  end
  return current
end

function torch.laguerre_polynomial_l(input, n)
  polynomial_input(input, "laguerre_polynomial_l")
  n = polynomial_degree(n, "laguerre_polynomial_l")
  if n == 0 then return torch.ones_like(input) end
  if n == 1 then return torch.ones_like(input):sub(input) end
  local previous = torch.ones_like(input)
  local current = torch.ones_like(input):sub(input)
  for k = 2, n do
    local factor = input:neg():add(2 * k - 1)
    local next_value = factor:mul(current):sub(previous:mul(k - 1)):div(k)
    previous, current = current, next_value
  end
  return current
end

local function shifted_polynomial(input, n, operation, name)
  polynomial_input(input, name)
  return operation(input:mul(2):sub(1), n)
end

function torch.shifted_chebyshev_polynomial_t(input, n)
  return shifted_polynomial(input, n, torch.chebyshev_polynomial_t,
    "shifted_chebyshev_polynomial_t")
end

function torch.shifted_chebyshev_polynomial_u(input, n)
  return shifted_polynomial(input, n, torch.chebyshev_polynomial_u,
    "shifted_chebyshev_polynomial_u")
end

function torch.shifted_chebyshev_polynomial_v(input, n)
  return shifted_polynomial(input, n, torch.chebyshev_polynomial_v,
    "shifted_chebyshev_polynomial_v")
end

function torch.shifted_chebyshev_polynomial_w(input, n)
  return shifted_polynomial(input, n, torch.chebyshev_polynomial_w,
    "shifted_chebyshev_polynomial_w")
end

local function special_zeta(left, right)
  if not Tensor.is_tensor(left) or not Tensor.is_tensor(right) then
    error("torch.special.zeta expects two tensors", 2)
  end
  return Tensor._wrap(lib.lt_zeta(left.h, right.h))
end

local function special_gammainc(left, right)
  if not Tensor.is_tensor(left) or not Tensor.is_tensor(right) then
    error("torch.special.gammainc expects two tensors", 2)
  end
  return Tensor._wrap(lib.lt_gammainc(left.h, right.h))
end

local function special_gammaincc(left, right)
  if not Tensor.is_tensor(left) or not Tensor.is_tensor(right) then
    error("torch.special.gammaincc expects two tensors", 2)
  end
  return Tensor._wrap(lib.lt_gammaincc(left.h, right.h))
end

local function special_multigammaln(t, p)
  if not Tensor.is_tensor(t) then
    error("torch.special.multigammaln expects a tensor", 2)
  end
  if type(p) ~= "number" or p ~= math.floor(p) then
    error("torch.special.multigammaln p must be an integer", 2)
  end
  return Tensor._wrap(lib.lt_multigammaln(t.h, p))
end

local function special_scalar_lgamma(x)
  return torch.lgamma(torch.tensor(x, { dtype = torch.float64 })):item()
end

local function betacf_scalar(a, b, x)
  local max_iterations, eps, tiny = 200, 3e-14, 1e-300
  local qab, qap, qam = a + b, a + 1, a - 1
  local c = 1
  local d = 1 - qab * x / qap
  if math.abs(d) < tiny then d = tiny end
  d = 1 / d
  local h = d
  for m = 1, max_iterations do
    local m2 = 2 * m
    local aa = m * (b - m) * x / ((qam + m2) * (a + m2))
    d = 1 + aa * d
    if math.abs(d) < tiny then d = tiny end
    c = 1 + aa / c
    if math.abs(c) < tiny then c = tiny end
    d = 1 / d
    h = h * d * c
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
    d = 1 + aa * d
    if math.abs(d) < tiny then d = tiny end
    c = 1 + aa / c
    if math.abs(c) < tiny then c = tiny end
    d = 1 / d
    local delta = d * c
    h = h * delta
    if math.abs(delta - 1) < eps then break end
  end
  return h
end

local function betainc_scalar(a, b, x)
  if x <= 0 then return 0 end
  if x >= 1 then return 1 end
  local front = math.exp(special_scalar_lgamma(a + b) -
    special_scalar_lgamma(a) - special_scalar_lgamma(b) +
    a * math.log(x) + b * math.log(1 - x))
  if x < (a + 1) / (a + b + 2) then
    return front * betacf_scalar(a, b, x) / a
  end
  return 1 - front * betacf_scalar(b, a, 1 - x) / b
end

local function betainc_tensor(a, b, x)
  a, b, x = torch.broadcast_tensors(a, b, x)
  local result = torch.zeros_like(x)
  local flat_a, flat_b, flat_x = a:flatten(), b:flatten(), x:flatten()
  local flat_out = result:flatten()
  for i = 1, flat_x:numel() do
    flat_out:set(i, betainc_scalar(flat_a:get(i), flat_b:get(i),
      flat_x:get(i)))
  end
  return result
end

function torch.betainc(a, b, x)
  return betainc_tensor(a, b, x)
end

function torch.betaincinv(a, b, p)
  a, b, p = torch.broadcast_tensors(a, b, p)
  local result = torch.zeros_like(p)
  local flat_a, flat_b, flat_p = a:flatten(), b:flatten(), p:flatten()
  local flat_out = result:flatten()
  for i = 1, flat_p:numel() do
    local av, bv, q = flat_a:get(i), flat_b:get(i), flat_p:get(i)
    local lo, hi = 0, 1
    for _ = 1, 120 do
      local mid = (lo + hi) / 2
      if betainc_scalar(av, bv, mid) < q then lo = mid else hi = mid end
      if hi - lo < 1e-12 then break end
    end
    flat_out:set(i, (lo + hi) / 2)
  end
  return result
end

function torch.betaln(a, b)
  a, b = torch.broadcast_tensors(
    Tensor.is_tensor(a) and a or torch.tensor(a),
    Tensor.is_tensor(b) and b or torch.tensor(b))
  return torch.lgamma(a):add(torch.lgamma(b)):sub(torch.lgamma(a:add(b)))
end

torch.special = {
  erf = torch.erf,
  erfc = torch.erfc,
  erfcx = torch.erfcx,
  erfinv = torch.erfinv,
  i0 = torch.i0,
  i0e = torch.i0e,
  i1 = torch.i1,
  i1e = torch.i1e,
  bessel_j0 = torch.bessel_j0,
  bessel_j1 = torch.bessel_j1,
  bessel_y0 = torch.bessel_y0,
  bessel_y1 = torch.bessel_y1,
  modified_bessel_k0 = torch.modified_bessel_k0,
  modified_bessel_k1 = torch.modified_bessel_k1,
  modified_bessel_i0 = function (t)
    if not Tensor.is_tensor(t) then
      error("torch.special.modified_bessel_i0 expects a tensor", 2)
    end
    return Tensor._wrap(lib.lt_modified_bessel_i0(t.h))
  end,
  modified_bessel_i1 = function (t)
    if not Tensor.is_tensor(t) then
      error("torch.special.modified_bessel_i1 expects a tensor", 2)
    end
    return Tensor._wrap(lib.lt_modified_bessel_i1(t.h))
  end,
  scaled_modified_bessel_k0 = function (t)
    if not Tensor.is_tensor(t) then
      error("torch.special.scaled_modified_bessel_k0 expects a tensor", 2)
    end
    return Tensor._wrap(lib.lt_scaled_modified_bessel_k0(t.h))
  end,
  scaled_modified_bessel_k1 = function (t)
    if not Tensor.is_tensor(t) then
      error("torch.special.scaled_modified_bessel_k1 expects a tensor", 2)
    end
    return Tensor._wrap(lib.lt_scaled_modified_bessel_k1(t.h))
  end,
  spherical_bessel_j0 = torch.spherical_bessel_j0,
  betainc = torch.betainc,
  betaincinv = torch.betaincinv,
  betaln = torch.betaln,
  lgamma = torch.lgamma,
  gammaln = torch.lgamma,
  digamma = torch.digamma,
  psi = torch.digamma,
  polygamma = torch.polygamma,
  mvlgamma = torch.mvlgamma,
  igamma = torch.igamma,
  igammac = torch.igammac,
  ndtr = torch.ndtr,
  log_ndtr = torch.log_ndtr,
  ndtri = torch.ndtri,
  entr = torch.entr,
  xlogy = torch.xlogy,
  xlog1py = torch.xlog1py,
  airy_ai = function (t)
    if not Tensor.is_tensor(t) then
      error("torch.special.airy_ai expects a tensor", 2)
    end
    return Tensor._wrap(lib.lt_airy_ai(t.h))
  end,
  zeta = special_zeta,
  gammainc = special_gammainc,
  gammaincc = special_gammaincc,
  multigammaln = special_multigammaln,
  expit = torch.sigmoid,
  logit = torch.logit,
  exp2 = torch.exp2,
  expm1 = torch.expm1,
  log1p = torch.log1p,
  round = torch.round,
  logsumexp = torch.logsumexp,
  sinc = torch.sinc,
  softmax = torch.softmax,
  log_softmax = torch.log_softmax,
  chebyshev_polynomial_t = torch.chebyshev_polynomial_t,
  chebyshev_polynomial_u = torch.chebyshev_polynomial_u,
  chebyshev_polynomial_v = torch.chebyshev_polynomial_v,
  chebyshev_polynomial_w = torch.chebyshev_polynomial_w,
  hermite_polynomial_h = torch.hermite_polynomial_h,
  laguerre_polynomial_l = torch.laguerre_polynomial_l,
  legendre_polynomial_p = torch.legendre_polynomial_p,
  shifted_chebyshev_polynomial_t = torch.shifted_chebyshev_polynomial_t,
  shifted_chebyshev_polynomial_u = torch.shifted_chebyshev_polynomial_u,
  shifted_chebyshev_polynomial_v = torch.shifted_chebyshev_polynomial_v,
  shifted_chebyshev_polynomial_w = torch.shifted_chebyshev_polynomial_w,
}

-- Torch7-style global import: `require("torch")()` installs `torch`,
-- `tensor` and `Tensor` in the global environment and returns the module.
function torch.install_globals()
  _G.torch = torch
  _G.tensor = torch.tensor
  _G.Tensor = torch.Tensor
  return torch
end

local torch_mt = getmetatable(torch)
if torch_mt == nil then
  torch_mt = {}
  setmetatable(torch, torch_mt)
end
if torch_mt.__call == nil then
  torch_mt.__call = function(_, ...)
    return torch.install_globals(...)
  end
end

return torch
