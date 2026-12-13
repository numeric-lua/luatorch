--
-- torch.nn.linear, activations, and containers.
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")

local function class(name)
  return Module.class(name)
end

-- Linear ---------------------------------------------------------------------

local Linear = class("Linear")

function Linear.new(in_features, out_features, bias)
  if type(in_features) ~= "number" or type(out_features) ~= "number" then
    error("Linear(in_features, out_features, bias?)", 3)
  end
  if bias == nil then
    bias = true
  end
  local self = setmetatable(Module.new(), Linear)
  self.in_features = in_features
  self.out_features = out_features

  local bound = 1 / math.sqrt(in_features)
  local weight = torch.rand(out_features, in_features):mul(2 * bound):sub(bound)
  self:register_parameter("weight", weight)
  self["weight"] = self._parameters["weight"]

  if bias then
    local bias_tensor = torch.rand(out_features):mul(2 * bound):sub(bound)
    self:register_parameter("bias", bias_tensor)
    self["bias"] = self._parameters["bias"]
  else
    self["bias"] = nil
  end
  return self
end

-- The transposed weight is a pure view of the parameter. Rebuilding it on
-- every forward adds an ATen op and a wrapper allocation, so keep it while the
-- view is still a valid stand-in. Dtype conversion replaces the parameter
-- object and `requires_grad_` / no_grad toggles change whether the view has to
-- participate in autograd, so both are part of the cache identity.
function Linear:_weight_transpose()
  local weight = self.weight
  local tracks = torch.is_grad_enabled() and weight:requires_grad()
  if self._weight_t ~= nil and self._weight_t_source == weight and
      self._weight_t_tracks == tracks then
    return self._weight_t
  end
  local transposed = weight:t()
  self._weight_t = transposed
  self._weight_t_source = weight
  self._weight_t_tracks = tracks
  return transposed
end

function Linear:forward(input)
  local weight_t = self:_weight_transpose()
  if self.bias then
    if input:dim() == 2 then
      -- One addmm kernel instead of matmul + separate bias add.
      return self.bias:addmm(input, weight_t)
    elseif input:dim() > 2 then
      local sizes = input:sizes()
      local flattened = input:reshape(-1, self.in_features)
      local output = self.bias:addmm(flattened, weight_t)
      local output_sizes = {}
      for index = 1, #sizes - 1 do
        output_sizes[index] = sizes[index]
      end
      output_sizes[#output_sizes + 1] = self.out_features
      return output:reshape(output_sizes)
    end
    return input:matmul(weight_t):add(self.bias)
  end
  return input:matmul(weight_t)
end

function Linear:_refresh_aliases()
  self["weight"] = self._parameters["weight"]
  self["bias"] = self._parameters["bias"]
  -- `to(dtype)` replaces the parameter objects; drop the transpose view so it
  -- cannot keep the old tensors alive.
  self._weight_t = nil
  self._weight_t_source = nil
end

function Linear:format()
  return string.format("Linear(%d -> %d, bias=%s)",
    self.in_features, self.out_features, tostring(self.bias ~= nil))
end

-- Activations ----------------------------------------------------------------

local ReLU = class("ReLU")

function ReLU.new(inplace)
  local self = setmetatable(Module.new(), ReLU)
  self.inplace = inplace and true or false
  return self
end

function ReLU:forward(input)
  if self.inplace then
    return input:relu_()
  end
  return input:relu()
end

local LeakyReLU = class("LeakyReLU")

function LeakyReLU.new(negative_slope, inplace)
  local self = setmetatable(Module.new(), LeakyReLU)
  self.negative_slope = negative_slope or 0.01
  self.inplace = inplace and true or false
  return self
end

function LeakyReLU:forward(input)
  local negative = input:mul(self.negative_slope)
  local output = input:maximum(negative)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Sigmoid = class("Sigmoid")

function Sigmoid.new()
  return setmetatable(Module.new(), Sigmoid)
end

function Sigmoid:forward(input)
  return input:sigmoid()
end

local Tanh = class("Tanh")

function Tanh.new()
  return setmetatable(Module.new(), Tanh)
end

function Tanh:forward(input)
  return input:tanh()
end

local Softplus = class("Softplus")

function Softplus.new(beta, threshold)
  local self = setmetatable(Module.new(), Softplus)
  self.beta = beta or 1
  self.threshold = threshold or 20
  return self
end

function Softplus:forward(input)
  return input:softplus(self.beta, self.threshold)
end

function Softplus:format()
  return string.format("Softplus(beta=%g, threshold=%g)",
    self.beta, self.threshold)
end

local ELU = class("ELU")

function ELU.new(alpha, inplace)
  local self = setmetatable(Module.new(), ELU)
  self.alpha = alpha or 1
  self.inplace = inplace and true or false
  return self
end

function ELU:forward(input)
  local output = input:elu(self.alpha)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

function ELU:format()
  return string.format("ELU(alpha=%g, inplace=%s)", self.alpha,
    tostring(self.inplace))
end

local SELU = class("SELU")

function SELU.new(inplace)
  local self = setmetatable(Module.new(), SELU)
  self.inplace = inplace and true or false
  return self
end

function SELU:forward(input)
  local output = input:selu()
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local SiLU = class("SiLU")

function SiLU.new(inplace)
  local self = setmetatable(Module.new(), SiLU)
  self.inplace = inplace and true or false
  return self
end

function SiLU:forward(input)
  local output = input:silu()
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local GELU = class("GELU")

function GELU.new(approximate)
  local self = setmetatable(Module.new(), GELU)
  self.approximate = approximate or "none"
  return self
end

function GELU:forward(input)
  return input:gelu(self.approximate)
end

function GELU:format()
  return string.format("GELU(approximate=%q)", self.approximate)
end

local Hardsigmoid = class("Hardsigmoid")

function Hardsigmoid.new(inplace)
  local self = setmetatable(Module.new(), Hardsigmoid)
  self.inplace = inplace and true or false
  return self
end

function Hardsigmoid:forward(input)
  local output = input:hardsigmoid()
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Hardswish = class("Hardswish")

function Hardswish.new(inplace)
  local self = setmetatable(Module.new(), Hardswish)
  self.inplace = inplace and true or false
  return self
end

function Hardswish:forward(input)
  local output = input:hardswish()
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Softsign = class("Softsign")

function Softsign.new()
  return setmetatable(Module.new(), Softsign)
end

function Softsign:forward(input)
  return input:softsign()
end

local ReLU6 = class("ReLU6")

function ReLU6.new(inplace)
  local self = setmetatable(Module.new(), ReLU6)
  self.inplace = inplace and true or false
  return self
end

function ReLU6:forward(input)
  local output = input:clamp(0, 6)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Mish = class("Mish")

function Mish.new(inplace)
  local self = setmetatable(Module.new(), Mish)
  self.inplace = inplace and true or false
  return self
end

function Mish:forward(input)
  local output = input:mul(input:softplus():tanh())
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Hardtanh = class("Hardtanh")

function Hardtanh.new(min_val, max_val, inplace)
  local self = setmetatable(Module.new(), Hardtanh)
  self.min_val = min_val == nil and -1 or min_val
  self.max_val = max_val == nil and 1 or max_val
  if self.min_val > self.max_val then
    error("Hardtanh requires min_val <= max_val", 3)
  end
  self.inplace = inplace and true or false
  return self
end

function Hardtanh:forward(input)
  local output = input:clamp(self.min_val, self.max_val)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local CELU = class("CELU")

function CELU.new(alpha, inplace)
  local self = setmetatable(Module.new(), CELU)
  self.alpha = alpha or 1.0
  if self.alpha <= 0 then
    error("CELU alpha must be positive", 3)
  end
  self.inplace = inplace and true or false
  return self
end

function CELU:forward(input)
  local negative = input:div(self.alpha):exp():sub(1):mul(self.alpha)
  local output = torch.where(input:gt(0), input, negative)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Softmin = class("Softmin")

function Softmin.new(dim)
  local self = setmetatable(Module.new(), Softmin)
  self.dim = dim
  return self
end

function Softmin:forward(input)
  return input:neg():softmax(self.dim)
end

local LogSigmoid = class("LogSigmoid")

function LogSigmoid.new()
  return setmetatable(Module.new(), LogSigmoid)
end

function LogSigmoid:forward(input)
  return input:neg():softplus():neg()
end

local Threshold = class("Threshold")

function Threshold.new(threshold, value, inplace)
  local self = setmetatable(Module.new(), Threshold)
  self.threshold = threshold or 0
  self.value = value or 0
  self.inplace = inplace and true or false
  return self
end

function Threshold:forward(input)
  local replacement = torch.full_like(input, self.value)
  local output = torch.where(input:gt(self.threshold), input, replacement)
  if self.inplace then
    input:copy_(output)
    return input
  end
  return output
end

local Softmax = class("Softmax")

function Softmax.new(dim)
  local self = setmetatable(Module.new(), Softmax)
  self.dim = dim
  return self
end

function Softmax:forward(input)
  return input:softmax(self.dim)
end

local LogSoftmax = class("LogSoftmax")

function LogSoftmax.new(dim)
  local self = setmetatable(Module.new(), LogSoftmax)
  self.dim = dim
  return self
end

function LogSoftmax:forward(input)
  return input:log_softmax(self.dim)
end

local Softmax2d = class("Softmax2d")

function Softmax2d.new()
  return setmetatable(Module.new(), Softmax2d)
end

function Softmax2d:forward(input)
  if input:dim() ~= 3 and input:dim() ~= 4 then
    error("Softmax2d expects a CHW or NCHW tensor", 3)
  end
  return input:softmax(2)
end

local Bilinear = class("Bilinear")

function Bilinear.new(in1_features, in2_features, out_features, bias)
  if type(in1_features) ~= "number" or type(in2_features) ~= "number" or
      type(out_features) ~= "number" then
    error("Bilinear(in1, in2, out, bias?)", 3)
  end
  local self = setmetatable(Module.new(), Bilinear)
  self.in1_features = in1_features
  self.in2_features = in2_features
  self.out_features = out_features
  local bound = 1 / math.sqrt(in1_features)
  local weight = torch.empty(out_features, in1_features, in2_features)
    :uniform_(-bound, bound)
  self:register_parameter("weight", weight)
  self["weight"] = self._parameters["weight"]
  if bias ~= false then
    local bias_tensor = torch.empty(out_features):uniform_(-bound, bound)
    self:register_parameter("bias", bias_tensor)
    self["bias"] = self._parameters["bias"]
  end
  return self
end

function Bilinear:forward(first, second)
  return torch.bilinear(first, second, self.weight, self.bias)
end

function Bilinear:format()
  return string.format("Bilinear(%d, %d -> %d)",
    self.in1_features, self.in2_features, self.out_features)
end

local Identity = class("Identity")

function Identity.new()
  return setmetatable(Module.new(), Identity)
end

function Identity:forward(input)
  return input
end

local CosineSimilarity = class("CosineSimilarity")

function CosineSimilarity.new(dim, eps)
  local self = setmetatable(Module.new(), CosineSimilarity)
  self.dim = dim or 1
  self.eps = eps or 1e-8
  return self
end

function CosineSimilarity:forward(first, second)
  return torch.cosine_similarity(first, second, self.dim, self.eps)
end

local PairwiseDistance = class("PairwiseDistance")

function PairwiseDistance.new(p, eps, keepdim)
  local self = setmetatable(Module.new(), PairwiseDistance)
  self.p = p or 2
  self.eps = eps or 1e-6
  self.keepdim = keepdim and true or false
  return self
end

function PairwiseDistance:forward(first, second)
  return torch.pairwise_distance(first, second, self.p, self.eps,
    self.keepdim)
end

local PReLU = class("PReLU")

function PReLU.new(num_parameters, initial)
  num_parameters = num_parameters or 1
  initial = initial or 0.25
  if type(num_parameters) ~= "number" or num_parameters % 1 ~= 0 or
      num_parameters < 1 then
    error("PReLU: num_parameters must be a positive integer", 3)
  end
  local self = setmetatable(Module.new(), PReLU)
  self.num_parameters = num_parameters
  self:register_parameter("weight", torch.full(num_parameters, initial))
  self["weight"] = self._parameters["weight"]
  return self
end

function PReLU:_refresh_aliases()
  self["weight"] = self._parameters["weight"]
end

-- Slope shape: (1) or (C). Channel mode applies the slopes to dim 2 (1-based),
-- which is how PyTorch treats NCHW inputs; the last dimension works when the
-- tensor has no NCHW layout.
function PReLU:forward(input)
  if self.num_parameters == 1 then
    return torch.where(input:gt(0), input, input:mul(self.weight))
  end
  local sizes = input:sizes()
  local rank = #sizes
  local channels = sizes[2]
  local on_last = false
  if channels ~= self.num_parameters then
    on_last = sizes[rank] == self.num_parameters
    if not on_last then
      error(string.format(
        "PReLU: num_parameters=%d does not match channel dim %d or last dim %d",
        self.num_parameters, channels, sizes[rank]), 2)
    end
  end
  local axis = on_last and rank or 2
  local shape = {}
  for i = 1, rank do shape[i] = 1 end
  shape[axis] = self.num_parameters
  local slope = self.weight:reshape(shape)
  return torch.where(input:gt(0), input, input:mul(slope))
end

function PReLU:format()
  return string.format("PReLU(num_parameters=%d)", self.num_parameters)
end

local GLU = class("GLU")

function GLU.new(dim)
  local self = setmetatable(Module.new(), GLU)
  self.dim = dim == nil and -1 or dim
  return self
end

function GLU:forward(input)
  local rank = input:dim()
  local axis = self.dim
  if axis < 0 then axis = axis + rank + 1 end
  if axis < 1 or axis > rank then
    error(string.format("GLU dimension %d out of range for a %d-D input",
      self.dim, rank), 2)
  end
  local length = input:size(axis)
  if length % 2 ~= 0 then
    error(string.format(
      "GLU expects an even dimension size, got %d along dim %d",
      length, self.dim), 2)
  end
  local half = math.floor(length / 2)
  local first = input:narrow(axis, 1, half)
  local second = input:narrow(axis, half + 1, half)
  return first:mul(second:sigmoid())
end

function GLU:format()
  return string.format("GLU(dim=%d)", self.dim)
end

-- Flatten --------------------------------------------------------------------

local Flatten = class("Flatten")

function Flatten.new(start_dim, end_dim)
  local self = setmetatable(Module.new(), Flatten)
  self.start_dim = start_dim or 2
  self.end_dim = end_dim or -1
  return self
end

function Flatten:forward(input)
  return input:flatten(self.start_dim, self.end_dim)
end

-- Shape utilities ------------------------------------------------------------

local Unflatten = class("Unflatten")

function Unflatten.new(dim, sizes)
  if type(dim) ~= "number" then
    error("Unflatten(dim, sizes) expects a dimension", 3)
  end
  if type(sizes) ~= "table" or #sizes == 0 then
    error("Unflatten(dim, sizes) expects a non-empty size table", 3)
  end
  local self = setmetatable(Module.new(), Unflatten)
  self.dim = dim
  self.sizes = sizes
  return self
end

function Unflatten:forward(input)
  local rank = input:dim()
  local axis = self.dim < 0 and self.dim + rank + 1 or self.dim
  if axis < 1 or axis > rank then
    error("Unflatten dimension out of range", 3)
  end
  local expected = input:size(axis)
  local inferred = nil
  local product = 1
  for i = 1, #self.sizes do
    local value = self.sizes[i]
    if type(value) ~= "number" or value % 1 ~= 0 or
        (value < 0 and value ~= -1) then
      error("Unflatten sizes must be positive integers or -1", 3)
    end
    if value == -1 then
      if inferred ~= nil then
        error("Unflatten accepts at most one -1 size", 3)
      end
      inferred = i
    else
      product = product * value
    end
  end
  if inferred ~= nil then
    if product == 0 or expected % product ~= 0 then
      error("Unflatten cannot infer the remaining dimension", 3)
    end
  elseif product ~= expected then
    error("Unflatten sizes must multiply to the selected dimension", 3)
  end
  local shape = {}
  for i = 1, axis - 1 do shape[#shape + 1] = input:size(i) end
  for i = 1, #self.sizes do
    shape[#shape + 1] = self.sizes[i] == -1 and math.floor(expected / product) or
      self.sizes[i]
  end
  for i = axis + 1, rank do shape[#shape + 1] = input:size(i) end
  return input:reshape(shape)
end

local function pixel_factor(value, name)
  if type(value) ~= "number" or value < 1 or value % 1 ~= 0 then
    error(name .. " factor must be a positive integer", 3)
  end
  return value
end

local PixelShuffle = class("PixelShuffle")

function PixelShuffle.new(upscale_factor)
  local self = setmetatable(Module.new(), PixelShuffle)
  self.upscale_factor = pixel_factor(upscale_factor, "PixelShuffle")
  return self
end

function PixelShuffle:forward(input)
  if input:dim() ~= 4 then
    error("PixelShuffle expects an NCHW tensor", 3)
  end
  local n, c, h, w = input:size(1), input:size(2), input:size(3),
    input:size(4)
  local factor = self.upscale_factor
  if c % (factor * factor) ~= 0 then
    error("PixelShuffle channels must be divisible by factor^2", 3)
  end
  local channels = math.floor(c / (factor * factor))
  return input:reshape({ n, channels, factor, factor, h, w })
    :permute(1, 2, 5, 3, 6, 4)
    :reshape({ n, channels, h * factor, w * factor })
end

local PixelUnshuffle = class("PixelUnshuffle")

function PixelUnshuffle.new(downscale_factor)
  local self = setmetatable(Module.new(), PixelUnshuffle)
  self.downscale_factor = pixel_factor(downscale_factor, "PixelUnshuffle")
  return self
end

function PixelUnshuffle:forward(input)
  if input:dim() ~= 4 then
    error("PixelUnshuffle expects an NCHW tensor", 3)
  end
  local n, c, h, w = input:size(1), input:size(2), input:size(3),
    input:size(4)
  local factor = self.downscale_factor
  if h % factor ~= 0 or w % factor ~= 0 then
    error("PixelUnshuffle spatial sizes must be divisible by factor", 3)
  end
  local out_h, out_w = math.floor(h / factor), math.floor(w / factor)
  return input:reshape({ n, c, out_h, factor, out_w, factor })
    :permute(1, 2, 4, 6, 3, 5)
    :reshape({ n, c * factor * factor, out_h, out_w })
end

local ChannelShuffle = class("ChannelShuffle")

function ChannelShuffle.new(groups)
  if type(groups) ~= "number" or groups < 1 or groups % 1 ~= 0 then
    error("ChannelShuffle groups must be a positive integer", 3)
  end
  local self = setmetatable(Module.new(), ChannelShuffle)
  self.groups = groups
  return self
end

function ChannelShuffle:forward(input)
  if input:dim() ~= 4 then
    error("ChannelShuffle expects an NCHW tensor", 3)
  end
  local n, c, h, w = input:size(1), input:size(2), input:size(3),
    input:size(4)
  if c % self.groups ~= 0 then
    error("ChannelShuffle channels must be divisible by groups", 3)
  end
  return input:reshape({ n, self.groups, math.floor(c / self.groups), h, w })
    :permute(1, 3, 2, 4, 5)
    :reshape({ n, c, h, w })
end

local Upsample = class("Upsample")

function Upsample.new(opts)
  opts = opts or {}
  local self = setmetatable(Module.new(), Upsample)
  self.size = opts.size
  self.scale_factor = opts.scale_factor
  self.mode = opts.mode or "nearest"
  self.align_corners = opts.align_corners
  self.recompute_scale_factor = opts.recompute_scale_factor
  return self
end

function Upsample:forward(input)
  return F.interpolate(input, {
    size = self.size,
    scale_factor = self.scale_factor,
    mode = self.mode,
    align_corners = self.align_corners,
    recompute_scale_factor = self.recompute_scale_factor,
  })
end

local ZeroPad2d = class("ZeroPad2d")

function ZeroPad2d.new(padding)
  if type(padding) == "number" then
    padding = { padding, padding, padding, padding }
  end
  if type(padding) ~= "table" or (#padding ~= 1 and #padding ~= 4) then
    error("ZeroPad2d expects a number or a table of 1 or 4 values", 3)
  end
  if #padding == 1 then
    padding = { padding[1], padding[1], padding[1], padding[1] }
  end
  for i = 1, 4 do
    local value = padding[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error("ZeroPad2d padding values must be non-negative integers", 3)
    end
  end
  local self = setmetatable(Module.new(), ZeroPad2d)
  self.left, self.right = padding[1], padding[2]
  self.top, self.bottom = padding[3], padding[4]
  return self
end

function ZeroPad2d:forward(input)
  if input:dim() ~= 4 then
    error("ZeroPad2d expects an NCHW tensor", 3)
  end
  return F.pad(input, { self.left, self.right, self.top, self.bottom },
    "constant", 0)
end

local function pad_pair(padding, name)
  if type(padding) == "number" then
    padding = { padding, padding }
  end
  if type(padding) ~= "table" or #padding ~= 2 then
    error(name .. " expects a number or a table of two values", 3)
  end
  for i = 1, 2 do
    local value = padding[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error(name .. " padding values must be non-negative integers", 3)
    end
  end
  return padding[1], padding[2]
end

local function pad_4(padding, name)
  if type(padding) == "number" then
    padding = { padding, padding, padding, padding }
  end
  if type(padding) ~= "table" or #padding ~= 4 then
    error(name .. " expects a number or a table of four values", 3)
  end
  for i = 1, 4 do
    local value = padding[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error(name .. " padding values must be non-negative integers", 3)
    end
  end
  return padding[1], padding[2], padding[3], padding[4]
end

local function reflect_pad_dim(input, dim, before, after, name)
  local size = input:size(dim)
  if before >= size or after >= size then
    error(name .. " reflection padding must be smaller than the dimension", 3)
  end
  local parts = {}
  for i = 1, before do
    parts[#parts + 1] = input:narrow(dim, before - i + 2, 1)
  end
  parts[#parts + 1] = input
  for i = 1, after do
    parts[#parts + 1] = input:narrow(dim, size - i, 1)
  end
  return torch.cat(parts, dim)
end

local function replicate_pad_dim(input, dim, before, after)
  local parts = {}
  if before > 0 then
    local edge = input:narrow(dim, 1, 1)
    for _ = 1, before do parts[#parts + 1] = edge end
  end
  parts[#parts + 1] = input
  if after > 0 then
    local edge = input:narrow(dim, input:size(dim), 1)
    for _ = 1, after do parts[#parts + 1] = edge end
  end
  return torch.cat(parts, dim)
end

local ConstantPad1d = class("ConstantPad1d")

function ConstantPad1d.new(padding, value)
  local left, right = pad_pair(padding, "ConstantPad1d")
  local self = setmetatable(Module.new(), ConstantPad1d)
  self.left, self.right = left, right
  self.value = value or 0
  return self
end

function ConstantPad1d:forward(input)
  if input:dim() < 1 then
    error("ConstantPad1d expects a tensor with at least one dimension", 3)
  end
  return F.pad(input, { self.left, self.right }, "constant", self.value)
end

local ConstantPad2d = class("ConstantPad2d")

function ConstantPad2d.new(padding, value)
  local left, right, top, bottom = pad_4(padding, "ConstantPad2d")
  local self = setmetatable(Module.new(), ConstantPad2d)
  self.left, self.right, self.top, self.bottom = left, right, top, bottom
  self.value = value or 0
  return self
end

function ConstantPad2d:forward(input)
  if input:dim() < 2 then
    error("ConstantPad2d expects a tensor with at least two dimensions", 3)
  end
  return F.pad(input, { self.left, self.right, self.top, self.bottom },
    "constant", self.value)
end

local ReflectionPad1d = class("ReflectionPad1d")

function ReflectionPad1d.new(padding)
  local left, right = pad_pair(padding, "ReflectionPad1d")
  local self = setmetatable(Module.new(), ReflectionPad1d)
  self.left, self.right = left, right
  return self
end

function ReflectionPad1d:forward(input)
  if input:dim() < 1 then
    error("ReflectionPad1d expects a tensor with at least one dimension", 3)
  end
  return reflect_pad_dim(input, input:dim(), self.left, self.right,
    "ReflectionPad1d")
end

local ReflectionPad2d = class("ReflectionPad2d")

function ReflectionPad2d.new(padding)
  local left, right, top, bottom = pad_4(padding, "ReflectionPad2d")
  local self = setmetatable(Module.new(), ReflectionPad2d)
  self.left, self.right, self.top, self.bottom = left, right, top, bottom
  return self
end

function ReflectionPad2d:forward(input)
  if input:dim() < 2 then
    error("ReflectionPad2d expects a tensor with at least two dimensions", 3)
  end
  local output = reflect_pad_dim(input, input:dim(), self.left, self.right,
    "ReflectionPad2d")
  return reflect_pad_dim(output, output:dim() - 1, self.top, self.bottom,
    "ReflectionPad2d")
end

local ReplicationPad2d = class("ReplicationPad2d")

function ReplicationPad2d.new(padding)
  local left, right, top, bottom = pad_4(padding, "ReplicationPad2d")
  local self = setmetatable(Module.new(), ReplicationPad2d)
  self.left, self.right, self.top, self.bottom = left, right, top, bottom
  return self
end

function ReplicationPad2d:forward(input)
  if input:dim() < 2 then
    error("ReplicationPad2d expects a tensor with at least two dimensions", 3)
  end
  local output = replicate_pad_dim(input, input:dim(), self.left, self.right)
  return replicate_pad_dim(output, output:dim() - 1, self.top, self.bottom)
end

local function pad_6(padding, name)
  if type(padding) == "number" then
    padding = { padding, padding, padding, padding, padding, padding }
  end
  if type(padding) ~= "table" or #padding ~= 6 then
    error(name .. " expects a number or a table of six values", 3)
  end
  for i = 1, 6 do
    local value = padding[i]
    if type(value) ~= "number" or value < 0 or value % 1 ~= 0 then
      error(name .. " padding values must be non-negative integers", 3)
    end
  end
  return padding[1], padding[2], padding[3], padding[4], padding[5],
    padding[6]
end

local function circular_pad_dim(input, dim, before, after, name)
  local size = input:size(dim)
  if before > size or after > size then
    error(name .. " circular padding cannot exceed the dimension", 3)
  end
  local parts = {}
  if before > 0 then
    parts[#parts + 1] = input:narrow(dim, size - before + 1, before)
  end
  parts[#parts + 1] = input
  if after > 0 then
    parts[#parts + 1] = input:narrow(dim, 1, after)
  end
  return torch.cat(parts, dim)
end

local ReplicationPad1d = class("ReplicationPad1d")

function ReplicationPad1d.new(padding)
  local left, right = pad_pair(padding, "ReplicationPad1d")
  local self = setmetatable(Module.new(), ReplicationPad1d)
  self.left, self.right = left, right
  return self
end

function ReplicationPad1d:forward(input)
  if input:dim() < 1 then
    error("ReplicationPad1d expects a tensor with at least one dimension", 3)
  end
  return replicate_pad_dim(input, input:dim(), self.left, self.right)
end

local CircularPad1d = class("CircularPad1d")

function CircularPad1d.new(padding)
  local left, right = pad_pair(padding, "CircularPad1d")
  local self = setmetatable(Module.new(), CircularPad1d)
  self.left, self.right = left, right
  return self
end

function CircularPad1d:forward(input)
  if input:dim() < 1 then
    error("CircularPad1d expects a tensor with at least one dimension", 3)
  end
  return circular_pad_dim(input, input:dim(), self.left, self.right,
    "CircularPad1d")
end

local Hardshrink = class("Hardshrink")

function Hardshrink.new(lambd)
  local self = setmetatable(Module.new(), Hardshrink)
  self.lambd = lambd or 0.5
  return self
end

function Hardshrink:forward(input)
  return F.hardshrink(input, self.lambd)
end

local Softshrink = class("Softshrink")

function Softshrink.new(lambd)
  local self = setmetatable(Module.new(), Softshrink)
  self.lambd = lambd or 0.5
  return self
end

function Softshrink:forward(input)
  return F.softshrink(input, self.lambd)
end

local Tanhshrink = class("Tanhshrink")

function Tanhshrink.new()
  return setmetatable(Module.new(), Tanhshrink)
end

function Tanhshrink:forward(input)
  return F.tanhshrink(input)
end

local ZeroPad1d = class("ZeroPad1d")

function ZeroPad1d.new(padding)
  local left, right = pad_pair(padding, "ZeroPad1d")
  local self = setmetatable(Module.new(), ZeroPad1d)
  self.left, self.right = left, right
  return self
end

function ZeroPad1d:forward(input)
  if input:dim() < 2 then
    error("ZeroPad1d expects a tensor with at least two dimensions", 3)
  end
  return F.pad(input, { self.left, self.right }, "constant", 0)
end

local ZeroPad3d = class("ZeroPad3d")

function ZeroPad3d.new(padding)
  local left, right, top, bottom, front, back = pad_6(padding, "ZeroPad3d")
  local self = setmetatable(Module.new(), ZeroPad3d)
  self.padding = { left, right, top, bottom, front, back }
  return self
end

function ZeroPad3d:forward(input)
  if input:dim() < 3 then
    error("ZeroPad3d expects a tensor with at least three dimensions", 3)
  end
  return F.pad(input, self.padding, "constant", 0)
end

local ReflectionPad3d = class("ReflectionPad3d")

function ReflectionPad3d.new(padding)
  local left, right, top, bottom, front, back = pad_6(padding,
    "ReflectionPad3d")
  local self = setmetatable(Module.new(), ReflectionPad3d)
  self.padding = { left, right, top, bottom, front, back }
  return self
end

function ReflectionPad3d:forward(input)
  if input:dim() < 3 then
    error("ReflectionPad3d expects a tensor with at least three dimensions", 3)
  end
  local output = reflect_pad_dim(input, input:dim(), self.padding[1],
    self.padding[2], "ReflectionPad3d")
  output = reflect_pad_dim(output, output:dim() - 1, self.padding[3],
    self.padding[4], "ReflectionPad3d")
  return reflect_pad_dim(output, output:dim() - 2, self.padding[5],
    self.padding[6], "ReflectionPad3d")
end

local CircularPad3d = class("CircularPad3d")

function CircularPad3d.new(padding)
  local left, right, top, bottom, front, back = pad_6(padding,
    "CircularPad3d")
  local self = setmetatable(Module.new(), CircularPad3d)
  self.padding = { left, right, top, bottom, front, back }
  return self
end

function CircularPad3d:forward(input)
  if input:dim() < 3 then
    error("CircularPad3d expects a tensor with at least three dimensions", 3)
  end
  local output = circular_pad_dim(input, input:dim(), self.padding[1],
    self.padding[2], "CircularPad3d")
  output = circular_pad_dim(output, output:dim() - 1, self.padding[3],
    self.padding[4], "CircularPad3d")
  return circular_pad_dim(output, output:dim() - 2, self.padding[5],
    self.padding[6], "CircularPad3d")
end


local CircularPad2d = class("CircularPad2d")

function CircularPad2d.new(padding)
  local left, right, top, bottom = pad_4(padding, "CircularPad2d")
  local self = setmetatable(Module.new(), CircularPad2d)
  self.left, self.right, self.top, self.bottom = left, right, top, bottom
  return self
end

function CircularPad2d:forward(input)
  if input:dim() < 2 then
    error("CircularPad2d expects a tensor with at least two dimensions", 3)
  end
  local output = circular_pad_dim(input, input:dim(), self.left, self.right,
    "CircularPad2d")
  return circular_pad_dim(output, output:dim() - 1, self.top, self.bottom,
    "CircularPad2d")
end

local ConstantPad3d = class("ConstantPad3d")

function ConstantPad3d.new(padding, value)
  local left, right, top, bottom, front, back =
    pad_6(padding, "ConstantPad3d")
  local self = setmetatable(Module.new(), ConstantPad3d)
  self.left, self.right = left, right
  self.top, self.bottom = top, bottom
  self.front, self.back = front, back
  self.value = value or 0
  return self
end

function ConstantPad3d:forward(input)
  if input:dim() < 3 then
    error("ConstantPad3d expects a tensor with at least three dimensions", 3)
  end
  return F.pad(input,
    { self.left, self.right, self.top, self.bottom, self.front, self.back },
    "constant", self.value)
end

local ReplicationPad3d = class("ReplicationPad3d")

function ReplicationPad3d.new(padding)
  local left, right, top, bottom, front, back =
    pad_6(padding, "ReplicationPad3d")
  local self = setmetatable(Module.new(), ReplicationPad3d)
  self.left, self.right = left, right
  self.top, self.bottom = top, bottom
  self.front, self.back = front, back
  return self
end

function ReplicationPad3d:forward(input)
  if input:dim() < 3 then
    error("ReplicationPad3d expects a tensor with at least three dimensions", 3)
  end
  local output = replicate_pad_dim(input, input:dim(), self.left, self.right)
  output = replicate_pad_dim(output, output:dim() - 1, self.top, self.bottom)
  return replicate_pad_dim(output, output:dim() - 2, self.front, self.back)
end

-- Sequential -----------------------------------------------------------------

local Sequential = class("Sequential")

function Sequential.new(...)
  local self = setmetatable(Module.new(), Sequential)
  local modules = { ... }
  if #modules == 1 and type(modules[1]) == "table" and modules[1].forward == nil then
    modules = modules[1]
  end
  for _, module in ipairs(modules) do
    self:add(module)
  end
  return self
end

function Sequential:add(module)
  if not (type(module) == "table" and module.forward) then
    error("Sequential:add expects a Module", 3)
  end
  local name = tostring(#self._module_order + 1)
  self._modules[name] = module
  self._module_order[#self._module_order + 1] = name
  return self
end

function Sequential:forward(input)
  local output = input
  for _, name in ipairs(self._module_order) do
    output = self._modules[name](output)
  end
  return output
end

function Sequential:format()
  local parts = {}
  for _, name in ipairs(self._module_order) do
    parts[#parts + 1] = tostring(self._modules[name])
  end
  return "Sequential(" .. table.concat(parts, ", ") .. ")"
end

-- ModuleList -----------------------------------------------------------------

local ModuleList = class("ModuleList")

function ModuleList.new(modules)
  local self = setmetatable(Module.new(), ModuleList)
  self:add(modules)
  return self
end

function ModuleList:add(module)
  if type(module) == "table" and module.forward == nil then
    for _, item in ipairs(module) do
      self:add(item)
    end
    return self
  end
  local name = tostring(#self._module_order + 1)
  self._modules[name] = module
  self._module_order[#self._module_order + 1] = name
  return self
end

function ModuleList:get(index)
  return self._modules[tostring(index)]
end

function ModuleList:forward(input)
  error("ModuleList is a container, not a network; iterate over it", 2)
end

local Parameter = {}

function Parameter.new(data, requires_grad)
  local value
  if torch.is_tensor(data) then
    value = data:clone()
  else
    value = torch.tensor(data)
  end
  if requires_grad ~= false then
    value:requires_grad_(true)
  end
  return value
end

setmetatable(Parameter, {
  __call = function(_, data, requires_grad)
    return Parameter.new(data, requires_grad)
  end,
})

local UninitializedParameter = {}

function UninitializedParameter.new()
  return setmetatable({ uninitialized = true }, {
    __index = UninitializedParameter,
    __call = function(_, ...) return UninitializedParameter.new(...) end,
  })
end
setmetatable(UninitializedParameter, {
  __call = function(_, ...) return UninitializedParameter.new(...) end,
})

function UninitializedParameter:materialize(shape, opts)
  local torch = require("torch")
  local value = torch.empty(shape, opts)
  value:requires_grad_(true)
  return value
end

local UninitializedBuffer = {}

function UninitializedBuffer.new()
  return setmetatable({ uninitialized = true }, {
    __index = UninitializedBuffer,
    __call = function(_, ...) return UninitializedBuffer.new(...) end,
  })
end
setmetatable(UninitializedBuffer, {
  __call = function(_, ...) return UninitializedBuffer.new(...) end,
})

function UninitializedBuffer:materialize(shape, opts)
  local torch = require("torch")
  return torch.empty(shape, opts)
end

local ModuleDict = class("ModuleDict")

function ModuleDict.new(modules)
  local self = setmetatable(Module.new(), ModuleDict)
  self:add(modules)
  return self
end

function ModuleDict:add(modules)
  if modules == nil then return self end
  if type(modules) ~= "table" then
    error("ModuleDict expects a table of modules", 3)
  end
  for key, module in pairs(modules) do
    self:set(key, module)
  end
  return self
end

function ModuleDict:set(key, module)
  if type(key) ~= "string" then
    error("ModuleDict keys must be strings", 3)
  end
  if torch.is_tensor(module) or type(module) ~= "table" or
      module.forward == nil then
    error("ModuleDict values must be modules", 3)
  end
  if self._modules[key] == nil then
    self._module_order[#self._module_order + 1] = key
  end
  self._modules[key] = module
  return self
end

function ModuleDict:get(key)
  return self._modules[key]
end

function ModuleDict:keys()
  return self._module_order
end

function ModuleDict:forward(input)
  error("ModuleDict is a container, not a network; iterate over it", 2)
end

-- Parameter containers -------------------------------------------------------
--
-- ParameterList and ParameterDict register bare tensors under synthetic child
-- modules named `"1"`, `"2"`, ... so parameters()/named_parameters()/to()/
-- state_dict() see them (PyTorch names them `0`, `1`, ...). A single wrapper
-- module holds both the like-named values and the original keys (`_keys`).

local ParameterWrapper = class("ParameterWrapper")

function ParameterWrapper.new()
  return setmetatable(Module.new(), ParameterWrapper)
end

function ParameterWrapper:forward(input)
  error("Parameter containers are not networks; iterate over them", 2)
end

-- Filled by ParameterList/ParameterDict: tensors in registration order plus
-- the ParameterDict keys (position -> key).
function ParameterWrapper:_fill(values)
  self._keys = {}
  for _, value in ipairs(values) do
    self:_append(value)
  end
  return self
end

function ParameterWrapper:_append(value, key)
  if not torch.is_tensor(value) then
    error("expected a Tensor, got " .. type(value), 3)
  end
  if value:requires_grad() and not value:is_floating_point() then
    error("only floating point Tensors can require gradients", 3)
  end
  local index = #self._parameter_order + 1
  self._keys[index] = key
  self:register_parameter(tostring(index), value)
end

function ParameterWrapper:_value_at(position)
  local name = self._parameter_order[position]
  if name == nil then
    error("parameter position " .. tostring(position) .. " not found", 2)
  end
  return self._parameters[name]
end

local ParameterList = class("ParameterList")

-- Values live on the wrapper; the list exposes them through `size()`, 1-based
-- `get` (negatives count from the end) and `items()`.
function ParameterList.new(parameters)
  parameters = parameters or {}
  local wrapper = ParameterWrapper.new():_fill(parameters, nil)
  local self = setmetatable(Module.new(), ParameterList)
  self._wrapper = wrapper
  self:register_module("1", wrapper)
  return self
end

-- Append one or more parameters (a table appends each entry).
function ParameterList:append(parameters)
  if torch.is_tensor(parameters) then
    parameters = { parameters }
  end
  for _, value in ipairs(parameters) do
    self._wrapper:_append(value)
  end
  return self
end

function ParameterList:size()
  return #self._wrapper._parameter_order
end

-- 1-based; negative indices count from the end.
function ParameterList:get(index)
  if type(index) ~= "number" or index % 1 ~= 0 then
    error("ParameterList:get expects an integer index", 3)
  end
  if index < 0 then index = #self._wrapper._parameter_order + index + 1 end
  if index < 1 or self._wrapper._parameter_order[index] == nil then
    error(string.format("ParameterList index %d is out of range", index), 3)
  end
  return self._wrapper:_value_at(index)
end

-- In registration order, like Python's `list(parameter_list)`.
function ParameterList:items()
  local list = {}
  for index = 1, #self._wrapper._parameter_order do
    list[index] = self:get(index)
  end
  return list
end

function ParameterList:format()
  return string.format("ParameterList(%d parameters)", #self._wrapper._parameter_order)
end

local ParameterDict = class("ParameterDict")

function ParameterDict.new(parameters)
  local self = setmetatable(Module.new(), ParameterDict)
  self._wrapper = ParameterWrapper.new():_fill({})
  self:register_module("1", self._wrapper)
  for key, value in pairs(parameters or {}) do
    self:set(key, value)
  end
  return self
end

-- Replaces the tensor for an existing key; otherwise appends a new parameter.
function ParameterDict:set(key, value)
  if type(key) ~= "string" then
    error("ParameterDict keys must be strings", 3)
  end
  if not torch.is_tensor(value) then
    error("ParameterDict values must be Tensors", 3)
  end
  local wrapper = self._wrapper
  for index, name in ipairs(wrapper._parameter_order) do
    if wrapper._keys[index] == key then
      wrapper._parameters[name] = value
      return self
    end
  end
  wrapper:_append(value, key)
  return self
end

-- `get(key?)` returns one tensor (nil for an unknown key) or, without a key, a
-- table of all of them in insertion order.
function ParameterDict:get(key)
  if key == nil then
    local result = {}
    local names = self._wrapper._parameter_order
    for index = 1, #names do
      result[index] = self._wrapper._parameters[names[index]]
    end
    return result
  end
  local names = self._wrapper._parameter_order
  for index = 1, #names do
    if self._wrapper._keys[index] == key then
      return self._wrapper._parameters[names[index]]
    end
  end
  return nil
end

function ParameterDict:size()
  return #self._wrapper._parameter_order
end

function ParameterDict:keys()
  return self._wrapper._keys
end

-- Key/value pairs in insertion order.
function ParameterDict:items()
  local result = {}
  for index, name in ipairs(self:keys()) do
    result[index] = { name, self:get(name) }
  end
  return result
end

function ParameterDict:format()
  return string.format("ParameterDict(%d parameters)",
    #self._wrapper._parameter_order)
end

return {
  Linear = Linear,
  ReLU = ReLU,
  LeakyReLU = LeakyReLU,
  Sigmoid = Sigmoid,
  Tanh = Tanh,
  Softplus = Softplus,
  ELU = ELU,
  SELU = SELU,
  SiLU = SiLU,
  GELU = GELU,
  Hardsigmoid = Hardsigmoid,
  Hardswish = Hardswish,
  Softsign = Softsign,
  ReLU6 = ReLU6,
  Mish = Mish,
  Hardtanh = Hardtanh,
  CELU = CELU,
  Softmin = Softmin,
  LogSigmoid = LogSigmoid,
  Threshold = Threshold,
  Softmax = Softmax,
  Softmax2d = Softmax2d,
  LogSoftmax = LogSoftmax,
  Bilinear = Bilinear,
  Identity = Identity,
  CosineSimilarity = CosineSimilarity,
  PairwiseDistance = PairwiseDistance,
  PReLU = PReLU,
  GLU = GLU,
  Flatten = Flatten,
  Unflatten = Unflatten,
  PixelShuffle = PixelShuffle,
  PixelUnshuffle = PixelUnshuffle,
  ChannelShuffle = ChannelShuffle,
  Upsample = Upsample,
  ZeroPad2d = ZeroPad2d,
  ConstantPad1d = ConstantPad1d,
  ConstantPad2d = ConstantPad2d,
  ReflectionPad1d = ReflectionPad1d,
  ReflectionPad2d = ReflectionPad2d,
  ReplicationPad2d = ReplicationPad2d,
  ReplicationPad1d = ReplicationPad1d,
  CircularPad1d = CircularPad1d,
  Hardshrink = Hardshrink,
  Softshrink = Softshrink,
  Tanhshrink = Tanhshrink,
  CircularPad2d = CircularPad2d,
  ZeroPad1d = ZeroPad1d,
  ZeroPad3d = ZeroPad3d,
  ReflectionPad3d = ReflectionPad3d,
  CircularPad3d = CircularPad3d,
  ConstantPad3d = ConstantPad3d,
  ReplicationPad3d = ReplicationPad3d,
  Sequential = Sequential,
  ModuleList = ModuleList,
  ModuleDict = ModuleDict,
  UninitializedParameter = UninitializedParameter,
  UninitializedBuffer = UninitializedBuffer,
  Parameter = Parameter,
  ParameterList = ParameterList,
  ParameterDict = ParameterDict,
}
