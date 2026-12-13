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

local LazyConv1d = Module.class("LazyConv1d")

function LazyConv1d.new(out_channels, kernel_size, stride, padding, dilation,
    groups, bias)
  local self = setmetatable(Module.new(), LazyConv1d)
  self.out_channels = out_channels
  self.kernel_size = kernel_size
  self.stride = stride
  self.padding = padding
  self.dilation = dilation
  self.groups = groups
  self.bias = bias
  return self
end

function LazyConv1d:_build(input)
  return conv.Conv1d.new(input:size(2), self.out_channels, self.kernel_size,
    self.stride, self.padding, self.dilation, self.groups, self.bias)
end

function LazyConv1d:forward(input)
  return build_forward(self, input)
end

local LazyConv3d = Module.class("LazyConv3d")

function LazyConv3d.new(out_channels, kernel_size, stride, padding, dilation,
    groups, bias)
  local self = setmetatable(Module.new(), LazyConv3d)
  self.out_channels = out_channels
  self.kernel_size = kernel_size
  self.stride = stride
  self.padding = padding
  self.dilation = dilation
  self.groups = groups
  self.bias = bias
  return self
end

function LazyConv3d:_build(input)
  return conv.Conv3d.new(input:size(2), self.out_channels, self.kernel_size,
    self.stride, self.padding, self.dilation, self.groups, self.bias)
end

function LazyConv3d:forward(input)
  return build_forward(self, input)
end

local function make_lazy_transpose(name, concrete)
  local cls = Module.class(name)
  function cls.new(out_channels, kernel_size, stride, padding, output_padding,
      groups, bias, dilation)
    local self = setmetatable(Module.new(), cls)
    self.out_channels = out_channels
    self.kernel_size = kernel_size
    self.stride = stride
    self.padding = padding
    self.output_padding = output_padding
    self.groups = groups
    self.bias = bias
    self.dilation = dilation
    return self
  end
  function cls:_build(input)
    return concrete.new(input:size(2), self.out_channels, self.kernel_size,
      self.stride, self.padding, self.output_padding, self.groups, self.bias,
      self.dilation)
  end
  function cls:forward(input)
    return build_forward(self, input)
  end
  return cls
end

local LazyConvTranspose1d = make_lazy_transpose("LazyConvTranspose1d",
  conv.ConvTranspose1d)
local LazyConvTranspose2d = make_lazy_transpose("LazyConvTranspose2d",
  conv.ConvTranspose2d)
local LazyConvTranspose3d = make_lazy_transpose("LazyConvTranspose3d",
  conv.ConvTranspose3d)

local LazyInstanceNorm1d = make_batch_norm("LazyInstanceNorm1d",
  normalization.InstanceNorm1d)
local LazyInstanceNorm2d = make_batch_norm("LazyInstanceNorm2d",
  normalization.InstanceNorm2d)
local LazyInstanceNorm3d = make_batch_norm("LazyInstanceNorm3d",
  normalization.InstanceNorm3d)

local LazyBatchNorm1d = make_batch_norm("LazyBatchNorm1d",
  normalization.BatchNorm1d)
local LazyBatchNorm2d = make_batch_norm("LazyBatchNorm2d",
  normalization.BatchNorm2d)
local LazyBatchNorm3d = make_batch_norm("LazyBatchNorm3d",
  normalization.BatchNorm3d)

return {
  LazyLinear = LazyLinear,
  LazyConv2d = LazyConv2d,
  LazyConv1d = LazyConv1d,
  LazyConv3d = LazyConv3d,
  LazyConvTranspose1d = LazyConvTranspose1d,
  LazyConvTranspose2d = LazyConvTranspose2d,
  LazyConvTranspose3d = LazyConvTranspose3d,
  LazyInstanceNorm1d = LazyInstanceNorm1d,
  LazyInstanceNorm2d = LazyInstanceNorm2d,
  LazyInstanceNorm3d = LazyInstanceNorm3d,
  LazyBatchNorm1d = LazyBatchNorm1d,
  LazyBatchNorm2d = LazyBatchNorm2d,
  LazyBatchNorm3d = LazyBatchNorm3d,
}
