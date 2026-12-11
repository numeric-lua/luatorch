--
-- Lazy modules: infer feature/channel counts on the first forward.
--
local Module = require("torch.nn.module")
local basic = require("torch.nn.basic")
local conv = require("torch.nn.conv")
local normalization = require("torch.nn.normalization")

local function build_forward(self, input)
  if self._impl == nil then
    local impl = self:_build(input)
    self:add_module("_impl", impl)
    self._impl = impl
  end
  return self._impl(input)
end

local LazyLinear = Module.class("LazyLinear")

function LazyLinear.new(out_features, bias)
  local self = setmetatable(Module.new(), LazyLinear)
  self.out_features = out_features
  self.bias = bias
  return self
end

function LazyLinear:_build(input)
  return basic.Linear.new(input:size(input:dim()), self.out_features,
    self.bias)
end

function LazyLinear:forward(input)
  return build_forward(self, input)
end

local LazyConv2d = Module.class("LazyConv2d")

function LazyConv2d.new(out_channels, kernel_size, stride, padding, dilation,
    groups, bias)
  local self = setmetatable(Module.new(), LazyConv2d)
  self.out_channels = out_channels
  self.kernel_size = kernel_size
  self.stride = stride
  self.padding = padding
  self.dilation = dilation
  self.groups = groups
  self.bias = bias
  return self
end

function LazyConv2d:_build(input)
  return conv.Conv2d.new(input:size(2), self.out_channels, self.kernel_size,
    self.stride, self.padding, self.dilation, self.groups, self.bias)
end

function LazyConv2d:forward(input)
  return build_forward(self, input)
end

local function make_batch_norm(name, concrete)
  local cls = Module.class(name)
  function cls.new(options)
    local self = setmetatable(Module.new(), cls)
    self.options = options
    return self
  end
  function cls:_build(input)
    return concrete.new(input:size(2), self.options)
  end
  function cls:forward(input)
    return build_forward(self, input)
  end
  return cls
end

local LazyBatchNorm1d = make_batch_norm("LazyBatchNorm1d",
  normalization.BatchNorm1d)
local LazyBatchNorm2d = make_batch_norm("LazyBatchNorm2d",
  normalization.BatchNorm2d)
local LazyBatchNorm3d = make_batch_norm("LazyBatchNorm3d",
  normalization.BatchNorm3d)

return {
  LazyLinear = LazyLinear,
  LazyConv2d = LazyConv2d,
  LazyBatchNorm1d = LazyBatchNorm1d,
  LazyBatchNorm2d = LazyBatchNorm2d,
  LazyBatchNorm3d = LazyBatchNorm3d,
}
