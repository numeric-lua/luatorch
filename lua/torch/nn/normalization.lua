--
-- torch.nn.normalization
--
local torch = require("torch")
local Module = require("torch.nn.module")

local BatchNorm2d = Module.class("BatchNorm2d")

function BatchNorm2d.new(num_features, options)
  options = options or {}
  local self = setmetatable(Module.new(), BatchNorm2d)
  self.num_features = num_features
  self.eps = options.eps or 1e-5
  self.momentum = options.momentum or 0.1
  self.affine = options.affine ~= false
  self.track_running_stats = options.track_running_stats ~= false

  if self.affine then
    self:register_parameter("weight", torch.ones(num_features))
    self:register_parameter("bias", torch.zeros(num_features))
  end
  if self.track_running_stats then
    self:register_buffer("running_mean", torch.zeros(num_features))
    self:register_buffer("running_var", torch.ones(num_features))
  end
  self:_refresh_aliases()
  return self
end

function BatchNorm2d:_refresh_aliases()
  self.weight = self._parameters.weight
  self.bias = self._parameters.bias
  self.running_mean = self._buffers.running_mean
  self.running_var = self._buffers.running_var
end

function BatchNorm2d:forward(input)
  local shape = input:sizes()
  if #shape ~= 4 then
    error("BatchNorm2d expects an NCHW tensor", 2)
  end
  local batch, channels, height, width = shape[1], shape[2], shape[3], shape[4]
  if channels ~= self.num_features then
    error(string.format("BatchNorm2d: expected %d channels, got %d",
      self.num_features, channels), 2)
  end

  local use_batch_statistics = self.training or not self.track_running_stats
  local mean, variance
  if use_batch_statistics then
    -- Mean and E[x^2] over N, H, W (dimensions 1, 3 and 4).
    mean = input:mean(4, true):mean(3, true):mean(1, true)
    local second_moment = input:pow(2):mean(4, true):mean(3, true):mean(1, true)
    -- clamp(0) guards against tiny negative values from float cancellation
    variance = second_moment:sub(mean:pow(2)):clamp(0, math.huge)
  else
    mean = self.running_mean:reshape(1, channels, 1, 1)
    variance = self.running_var:reshape(1, channels, 1, 1)
  end

  local normalized = input:sub(mean):div(variance:add(self.eps):sqrt())
  if self.weight then
    normalized = normalized:mul(self.weight:reshape(1, channels, 1, 1))
  end
  if self.bias then
    normalized = normalized:add(self.bias:reshape(1, channels, 1, 1))
  end

  if self.training and self.track_running_stats then
    local count = batch * height * width
    if count <= 1 then
      error("BatchNorm2d: expected more than one value per channel while training", 2)
    end
    -- Running variance uses the unbiased estimate, as PyTorch does.
    local unbiased = variance:mul(count / (count - 1)):reshape(channels)
    local batch_mean = mean:reshape(channels)
    torch.no_grad(function()
      self.running_mean:mul_(1 - self.momentum):add_(batch_mean:mul(self.momentum))
      self.running_var:mul_(1 - self.momentum):add_(unbiased:mul(self.momentum))
    end)
  end

  return normalized
end

function BatchNorm2d:format()
  return string.format("BatchNorm2d(%d, eps=%g, momentum=%g)",
    self.num_features, self.eps, self.momentum)
end

local function init_batch_norm(self, num_features, options)
  options = options or {}
  self.num_features = num_features
  self.eps = options.eps or 1e-5
  self.momentum = options.momentum or 0.1
  self.affine = options.affine ~= false
  self.track_running_stats = options.track_running_stats ~= false
  if self.affine then
    self:register_parameter("weight", torch.ones(num_features))
    self:register_parameter("bias", torch.zeros(num_features))
  end
  if self.track_running_stats then
    self:register_buffer("running_mean", torch.zeros(num_features))
    self:register_buffer("running_var", torch.ones(num_features))
  end
  self:_refresh_aliases()
  return self
end

local function broadcast_channel(tensor, channels, rank)
  local shape = { 1, channels }
  for i = 3, rank do shape[i] = 1 end
  return tensor:reshape(shape)
end

local function batch_norm_forward(self, input, name, rank)
  local shape = input:sizes()
  if #shape ~= rank then
    error(name .. " received an unexpected number of dimensions", 2)
  end
  local batch, channels = shape[1], shape[2]
  if channels ~= self.num_features then
    error(string.format("%s: expected %d channels, got %d",
      name, self.num_features, channels), 2)
  end
  local mean = input
  for d = rank, 3, -1 do mean = mean:mean(d, true) end
  mean = mean:mean(1, true)
  local second = input:pow(2)
  for d = rank, 3, -1 do second = second:mean(d, true) end
  second = second:mean(1, true)
  local variance = second:sub(mean:pow(2)):clamp(0, math.huge)

  local count = batch
  for i = 3, rank do count = count * shape[i] end
  local use_batch = self.training or not self.track_running_stats
  if not use_batch then
    mean = broadcast_channel(self.running_mean, channels, rank)
    variance = broadcast_channel(self.running_var, channels, rank)
  end
  local normalized = input:sub(mean):div(variance:add(self.eps):sqrt())
  if self.weight then
    normalized = normalized:mul(broadcast_channel(self.weight, channels, rank))
  end
  if self.bias then
    normalized = normalized:add(broadcast_channel(self.bias, channels, rank))
  end

  if self.training and self.track_running_stats then
    if count <= 1 then
      error(name .. ": expected more than one value per channel", 2)
    end
    local unbiased = variance:mul(count / (count - 1)):reshape(channels)
    local batch_mean = mean:reshape(channels)
    torch.no_grad(function()
      self.running_mean:mul_(1 - self.momentum):add_(
        batch_mean:mul(self.momentum))
      self.running_var:mul_(1 - self.momentum):add_(
        unbiased:mul(self.momentum))
    end)
  end
  return normalized
end

local BatchNorm1d = Module.class("BatchNorm1d")

function BatchNorm1d.new(num_features, options)
  return init_batch_norm(setmetatable(Module.new(), BatchNorm1d),
    num_features, options)
end

function BatchNorm1d:_refresh_aliases()
  self.weight = self._parameters.weight
  self.bias = self._parameters.bias
  self.running_mean = self._buffers.running_mean
  self.running_var = self._buffers.running_var
end

function BatchNorm1d:forward(input)
  local rank = input:dim()
  if rank ~= 2 and rank ~= 3 then
    error("BatchNorm1d expects an NC or NCL tensor", 2)
  end
  return batch_norm_forward(self, input, "BatchNorm1d", rank)
end

function BatchNorm1d:format()
  return string.format("BatchNorm1d(%d, eps=%g, momentum=%g)",
    self.num_features, self.eps, self.momentum)
end

local BatchNorm3d = Module.class("BatchNorm3d")

function BatchNorm3d.new(num_features, options)
  return init_batch_norm(setmetatable(Module.new(), BatchNorm3d),
    num_features, options)
end

function BatchNorm3d:_refresh_aliases()
  self.weight = self._parameters.weight
  self.bias = self._parameters.bias
  self.running_mean = self._buffers.running_mean
  self.running_var = self._buffers.running_var
end

function BatchNorm3d:forward(input)
  if input:dim() ~= 5 then
    error("BatchNorm3d expects an NCDHW tensor", 2)
  end
  return batch_norm_forward(self, input, "BatchNorm3d", 5)
end

function BatchNorm3d:format()
  return string.format("BatchNorm3d(%d, eps=%g, momentum=%g)",
    self.num_features, self.eps, self.momentum)
end

-- InstanceNorm --------------------------------------------------------------
--
-- Statistics are per sample and channel, over the trailing spatial dims only.
-- Each class R must see [N, C, *spatial] (at least one spatial dim), or the
-- unbatched [C, *spatial] form that PyTorch accepts in _check_input_dim.

local instance_norm_rank = {
  InstanceNorm1d = 3,
  InstanceNorm2d = 4,
  InstanceNorm3d = 5,
}

local function instance_norm_class(name, cls, expected)
  local expected = instance_norm_rank[name]

  function cls.new(num_features, options)
    options = options or {}
    if type(num_features) ~= "number" or num_features % 1 ~= 0 or
        num_features < 1 then
      error(name .. ": num_features must be a positive integer", 3)
    end
    local self = setmetatable(Module.new(), cls)
    self.num_features = num_features
    self.eps = options.eps or 1e-5
    self.affine = options.affine and true or false
    if self.affine then
      self:register_parameter("weight", torch.ones(num_features))
      self:register_parameter("bias", torch.zeros(num_features))
    end
    self:_refresh_aliases()
    return self
  end

  function cls:_refresh_aliases()
    self.weight = self._parameters.weight
    self.bias = self._parameters.bias
  end

  function cls:forward(input)
    local rank = input:dim()
    local batched = rank == expected
    if not batched and rank ~= expected - 1 then
      error(string.format("%s expects a %d-D or %d-D tensor",
        name, expected - 1, expected), 2)
    end
    local channels = batched and input:size(2) or input:size(1)
    if channels ~= self.num_features then
      error(string.format("%s: expected %d channels, got %d",
        name, self.num_features, channels), 2)
    end
    -- Reduce over the trailing spatial dims only, so each sample keeps its own
    -- statistics; the batch dim is never part of the reduction.
    local mean, second = input, input:pow(2)
    for d = rank, batched and 3 or 2, -1 do
      mean = mean:mean(d, true)
      second = second:mean(d, true)
    end
    local variance = second:sub(mean:pow(2)):clamp(0, math.huge)
    local normalized = input:sub(mean):div(variance:add(self.eps):sqrt())
    -- weight and bias hold one value per channel, so they broadcast over the
    -- spatial dims but not over the channel dim in the unbatched case.
    local shape = {}
    for i = 1, rank do shape[i] = 1 end
    shape[batched and 2 or 1] = channels
    local function broadcast(values)
      return values:reshape(shape)
    end
    if self.weight then
      normalized = normalized:mul(broadcast(self.weight))
    end
    if self.bias then
      normalized = normalized:add(broadcast(self.bias))
    end
    return normalized
  end

  function cls:format()
    return string.format("%s(%d, eps=%g, affine=%s)", name, self.num_features,
      self.eps, tostring(self.affine))
  end

  return cls
end

local InstanceNorm1d = instance_norm_class("InstanceNorm1d",
  Module.class("InstanceNorm1d"), 3)
local InstanceNorm2d = instance_norm_class("InstanceNorm2d",
  Module.class("InstanceNorm2d"), 4)
local InstanceNorm3d = instance_norm_class("InstanceNorm3d",
  Module.class("InstanceNorm3d"), 5)

-- RMSNorm ----------------------------------------------------------------------
--
-- x / sqrt(mean(x^2) + eps) over the trailing dims; no mean subtraction and no
-- bias. PyTorch upcasts and computes the inverse RMS eagerly; this layer keeps
-- the explicit ops so the regular autograd graph supplies the backward.

local RMSNorm = Module.class("RMSNorm")

function RMSNorm.new(normalized_shape, options)
  options = options or {}
  local shape
  if type(normalized_shape) == "number" then
    shape = { normalized_shape }
  elseif type(normalized_shape) == "table" and #normalized_shape > 0 then
    shape = normalized_shape
  else
    error("RMSNorm expects a number or a non-empty shape table", 3)
  end
  for i = 1, #shape do
    if type(shape[i]) ~= "number" or shape[i] % 1 ~= 0 or shape[i] <= 0 then
      error("RMSNorm: invalid normalized shape", 3)
    end
  end
  local self = setmetatable(Module.new(), RMSNorm)
  self.normalized_shape = shape
  self.eps = options.eps or 1e-6
  self.elementwise_affine = options.elementwise_affine ~= false
  if self.elementwise_affine then
    self:register_parameter("weight", torch.ones(shape))
  end
  self:_refresh_aliases()
  return self
end

function RMSNorm:_refresh_aliases()
  self.weight = self._parameters.weight
end

function RMSNorm:check_input(input)
  local shape = self.normalized_shape
  local rank = input:dim()
  if rank < #shape then
    error("RMSNorm: input has fewer dimensions than normalized_shape", 3)
  end
  for i = 1, #shape do
    local expected = shape[i]
    local actual = input:size(rank - #shape + i)
    if expected ~= actual then
      error(string.format(
        "RMSNorm: input trailing shape does not match normalized_shape " ..
        "(%d vs %d at position %d)", actual, expected, i), 3)
    end
  end
  return rank - #shape + 1, rank
end

function RMSNorm:forward(input)
  local first, last = self:check_input(input)
  local squares = input:pow(2)
  for d = last, first, -1 do squares = squares:mean(d, true) end
  local normalized = input:div(squares:add(self.eps):sqrt())
  if self.weight then normalized = normalized:mul(self.weight) end
  return normalized
end

function RMSNorm:format()
  local parts = {}
  for i = 1, #self.normalized_shape do
    parts[i] = tostring(self.normalized_shape[i])
  end
  return "RMSNorm(" .. table.concat(parts, ", ") .. ")"
end

local LocalResponseNorm = Module.class("LocalResponseNorm")

function LocalResponseNorm.new(size, alpha, beta, k)
  size = size or 5
  alpha = alpha or 1e-4
  beta = beta or 0.75
  k = k or 1.0
  if type(size) ~= "number" or size < 1 or size % 1 ~= 0 then
    error("LocalResponseNorm size must be a positive integer", 3)
  end
  local self = setmetatable(Module.new(), LocalResponseNorm)
  self.size = size
  self.alpha = alpha
  self.beta = beta
  self.k = k
  return self
end

function LocalResponseNorm:forward(input)
  if input:dim() ~= 4 then
    error("LocalResponseNorm expects an NCHW tensor", 2)
  end
  local channels = input:size(2)
  local before = math.floor((self.size - 1) / 2)
  local after = self.size - 1 - before
  local squares = input:pow(2)
  local parts = {}
  for c = 1, channels do
    local first = math.max(1, c - before)
    local last = math.min(channels, c + after)
    parts[c] = squares:narrow(2, first, last - first + 1):sum(2, true)
  end
  local scale = torch.cat(parts, 2):mul(self.alpha / self.size)
    :add(self.k):pow(self.beta)
  return input:div(scale)
end

local CrossMapLRN2d = Module.class("CrossMapLRN2d")

function CrossMapLRN2d.new(size, alpha, beta, k)
  return setmetatable(LocalResponseNorm.new(size, alpha, beta, k),
    CrossMapLRN2d)
end

CrossMapLRN2d.forward = LocalResponseNorm.forward

local GroupNorm = Module.class("GroupNorm")

function GroupNorm.new(num_groups, num_channels, options)
  options = options or {}
  if type(num_groups) ~= "number" or num_groups < 1 or num_groups % 1 ~= 0 then
    error("GroupNorm: num_groups must be a positive integer", 3)
  end
  if type(num_channels) ~= "number" or num_channels < 1 or
     num_channels % 1 ~= 0 then
    error("GroupNorm: num_channels must be a positive integer", 3)
  end
  if num_channels % num_groups ~= 0 then
    error("GroupNorm: num_channels must be divisible by num_groups", 3)
  end
  local self = setmetatable(Module.new(), GroupNorm)
  self.num_groups = num_groups
  self.num_channels = num_channels
  self.eps = options.eps or 1e-5
  self.affine = options.affine ~= false
  if self.affine then
    self:register_parameter("weight", torch.ones(num_channels))
    self:register_parameter("bias", torch.zeros(num_channels))
  end
  self:_refresh_aliases()
  return self
end

function GroupNorm:_refresh_aliases()
  self.weight = self._parameters.weight
  self.bias = self._parameters.bias
end

function GroupNorm:forward(input)
  local shape = input:sizes()
  if #shape ~= 4 then
    error("GroupNorm expects an NCHW tensor", 2)
  end
  local batch, channels, height, width = shape[1], shape[2], shape[3], shape[4]
  if channels ~= self.num_channels then
    error(string.format("GroupNorm: expected %d channels, got %d",
      self.num_channels, channels), 2)
  end
  local per_group = math.floor(channels / self.num_groups)
  local group_size = per_group * height * width
  local grouped = input:contiguous():view(batch, self.num_groups, group_size)
  local mean = grouped:mean(3, true)
  local second = grouped:pow(2):mean(3, true)
  local variance = second:sub(mean:pow(2)):clamp(0, math.huge)
  local normalized = grouped:sub(mean):div(variance:add(self.eps):sqrt())
  normalized = normalized:view(batch, channels, height, width)
  if self.weight then
    normalized = normalized:mul(self.weight:reshape(1, channels, 1, 1))
  end
  if self.bias then
    normalized = normalized:add(self.bias:reshape(1, channels, 1, 1))
  end
  return normalized
end

function GroupNorm:format()
  return string.format("GroupNorm(%d, %d, eps=%g, affine=%s)",
    self.num_groups, self.num_channels, self.eps, tostring(self.affine))
end

local LayerNorm = Module.class("LayerNorm")

function LayerNorm.new(normalized_shape, options)
  options = options or {}
  local shape
  if type(normalized_shape) == "number" then
    shape = { normalized_shape }
  elseif type(normalized_shape) == "table" then
    shape = normalized_shape
  else
    error("LayerNorm expects a number or a shape table", 3)
  end
  for i = 1, #shape do
    if type(shape[i]) ~= "number" or shape[i] % 1 ~= 0 or shape[i] <= 0 then
      error("LayerNorm: invalid normalized shape", 3)
    end
  end

  local self = setmetatable(Module.new(), LayerNorm)
  self.normalized_shape = shape
  self.eps = options.eps or 1e-5
  self.elementwise_affine = options.elementwise_affine ~= false
  if self.elementwise_affine then
    self:register_parameter("weight", torch.ones(shape))
    self:register_parameter("bias", torch.zeros(shape))
  end
  self:_refresh_aliases()
  return self
end

function LayerNorm:_refresh_aliases()
  self.weight = self._parameters.weight
  self.bias = self._parameters.bias
end

function LayerNorm:forward(input)
  return torch.layer_norm(
    input, self.normalized_shape, self.weight, self.bias, self.eps)
end

function LayerNorm:format()
  local parts = {}
  for i = 1, #self.normalized_shape do
    parts[i] = tostring(self.normalized_shape[i])
  end
  return "LayerNorm(" .. table.concat(parts, ", ") .. ")"
end

return {
  BatchNorm2d = BatchNorm2d,
  BatchNorm1d = BatchNorm1d,
  BatchNorm3d = BatchNorm3d,
  InstanceNorm1d = InstanceNorm1d,
  InstanceNorm2d = InstanceNorm2d,
  InstanceNorm3d = InstanceNorm3d,
  RMSNorm = RMSNorm,
  LocalResponseNorm = LocalResponseNorm,
  CrossMapLRN2d = CrossMapLRN2d,
  GroupNorm = GroupNorm,
  LayerNorm = LayerNorm,
}
