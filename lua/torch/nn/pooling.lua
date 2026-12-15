--
-- torch.nn.pooling
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")

local MaxPool2d = Module.class("MaxPool2d")

local function pair(value, default, name)
  if value == nil then
    return default, default
  end
  if type(value) == "number" then
    return value, value
  end
  if type(value) == "table" and #value == 2 then
    return value[1], value[2]
  end
  error(name .. " must be a number or a {height, width} table", 3)
end

function MaxPool2d.new(kernel_size, stride, padding, dilation, ceil_mode,
    return_indices)
  if type(stride) == "table" and
    (stride.stride or stride.padding or stride.dilation or stride.ceil_mode ~= nil
      or stride.return_indices ~= nil) then
    local options = stride
    stride = options.stride
    padding = options.padding
    dilation = options.dilation
    ceil_mode = options.ceil_mode
    return_indices = options.return_indices
  end

  local kernel_h, kernel_w = pair(kernel_size, nil, "kernel_size")
  local stride_h, stride_w = pair(stride, nil, "stride")
  if stride_h == nil then
    stride_h, stride_w = kernel_h, kernel_w
  end
  local pad_h, pad_w = pair(padding, 0, "padding")
  local dilation_h, dilation_w = pair(dilation, 1, "dilation")

  local self = setmetatable(Module.new(), MaxPool2d)
  self.kernel_size = { kernel_h, kernel_w }
  self.stride = { stride_h, stride_w }
  self.padding = { pad_h, pad_w }
  self.dilation = { dilation_h, dilation_w }
  self.ceil_mode = ceil_mode and true or false
  self.return_indices = return_indices and true or false
  return self
end

function MaxPool2d:forward(input)
  return F.max_pool2d(input, self.kernel_size, self.stride,
    self.padding, self.dilation, self.ceil_mode, self.return_indices)
end

function MaxPool2d:format()
  return string.format("MaxPool2d(kernel=%dx%d, stride=%dx%d)",
    self.kernel_size[1], self.kernel_size[2],
    self.stride[1], self.stride[2])
end

local AvgPool2d = Module.class("AvgPool2d")

function AvgPool2d.new(kernel_size, stride, padding, ceil_mode, count_include_pad)
  if type(stride) == "table" and
    (stride.stride or stride.padding or stride.ceil_mode ~= nil or
      stride.count_include_pad ~= nil) then
    local options = stride
    stride = options.stride
    padding = options.padding
    ceil_mode = options.ceil_mode
    count_include_pad = options.count_include_pad
  end

  local kernel_h, kernel_w = pair(kernel_size, nil, "kernel_size")
  local stride_h, stride_w = pair(stride, nil, "stride")
  if stride_h == nil then
    stride_h, stride_w = kernel_h, kernel_w
  end
  local pad_h, pad_w = pair(padding, 0, "padding")
  if count_include_pad == nil then
    count_include_pad = true
  end

  local self = setmetatable(Module.new(), AvgPool2d)
  self.kernel_size = { kernel_h, kernel_w }
  self.stride = { stride_h, stride_w }
  self.padding = { pad_h, pad_w }
  self.ceil_mode = ceil_mode and true or false
  self.count_include_pad = count_include_pad and true or false
  return self
end

function AvgPool2d:forward(input)
  return torch.avg_pool2d(
    input, self.kernel_size, self.stride, self.padding,
    self.ceil_mode, self.count_include_pad)
end

function AvgPool2d:format()
  return string.format("AvgPool2d(kernel=%dx%d, stride=%dx%d)",
    self.kernel_size[1], self.kernel_size[2],
    self.stride[1], self.stride[2])
end

-- Global average pooling over the spatial dimensions.
local AdaptiveAvgPool2d = Module.class("AdaptiveAvgPool2d")

function AdaptiveAvgPool2d.new(output_size)
  local self = setmetatable(Module.new(), AdaptiveAvgPool2d)
  self.output_size = output_size
  return self
end

function AdaptiveAvgPool2d:forward(input)
  return input:mean(3, true):mean(4, true)
end

local MaxPool1d = Module.class("MaxPool1d")

function MaxPool1d.new(kernel_size, stride, padding, dilation, ceil_mode,
    return_indices)
  local self = setmetatable(Module.new(), MaxPool1d)
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.dilation = dilation or 1
  self.ceil_mode = ceil_mode and true or false
  self.return_indices = return_indices and true or false
  return self
end

function MaxPool1d:forward(input)
  return F.max_pool1d(input, self.kernel_size, self.stride, self.padding,
    self.dilation, self.ceil_mode, self.return_indices)
end

local AvgPool1d = Module.class("AvgPool1d")

function AvgPool1d.new(kernel_size, stride, padding, ceil_mode,
    count_include_pad)
  local self = setmetatable(Module.new(), AvgPool1d)
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.ceil_mode = ceil_mode and true or false
  self.count_include_pad = count_include_pad ~= false
  return self
end

function AvgPool1d:forward(input)
  if input:dim() ~= 3 then
    error("AvgPool1d expects an NCL tensor", 3)
  end
  local output = torch.avg_pool2d(input:unsqueeze(3),
    { 1, self.kernel_size }, { 1, self.stride }, { 0, self.padding },
    self.ceil_mode, self.count_include_pad)
  return output:squeeze(3)
end

local AdaptiveAvgPool1d = Module.class("AdaptiveAvgPool1d")

function AdaptiveAvgPool1d.new(output_size)
  if type(output_size) ~= "number" or output_size < 1 or
      output_size % 1 ~= 0 then
    error("AdaptiveAvgPool1d output_size must be a positive integer", 3)
  end
  local self = setmetatable(Module.new(), AdaptiveAvgPool1d)
  self.output_size = output_size
  return self
end

function AdaptiveAvgPool1d:forward(input)
  if input:dim() < 2 then
    error("AdaptiveAvgPool1d expects a tensor with at least 2 dimensions", 3)
  end
  local dim = input:dim()
  local length = input:size(dim)
  local output_size = self.output_size
  local parts = {}
  for i = 1, output_size do
    local start = math.floor((i - 1) * length / output_size) + 1
    local stop = math.ceil(i * length / output_size)
    parts[i] = input:narrow(dim, start, stop - start + 1)
      :mean(dim, true)
  end
  return torch.cat(parts, dim)
end

local AdaptiveMaxPool2d = Module.class("AdaptiveMaxPool2d")

function AdaptiveMaxPool2d.new(output_size)
  local out_h, out_w = pair(output_size, nil, "output_size")
  if out_h == nil or out_h < 1 or out_w < 1 or out_h % 1 ~= 0 or
      out_w % 1 ~= 0 then
    error("AdaptiveMaxPool2d output_size must contain positive integers", 3)
  end
  local self = setmetatable(Module.new(), AdaptiveMaxPool2d)
  self.output_size = { out_h, out_w }
  return self
end

function AdaptiveMaxPool2d:forward(input)
  if input:dim() ~= 4 then
    error("AdaptiveMaxPool2d expects an NCHW tensor", 3)
  end
  local h, w = input:size(3), input:size(4)
  local out_h, out_w = self.output_size[1], self.output_size[2]
  local rows = {}
  for i = 1, out_h do
    local start_h = math.floor((i - 1) * h / out_h) + 1
    local stop_h = math.ceil(i * h / out_h)
    local columns = {}
    for j = 1, out_w do
      local start_w = math.floor((j - 1) * w / out_w) + 1
      local stop_w = math.ceil(j * w / out_w)
      local block = input:narrow(3, start_h, stop_h - start_h + 1)
        :narrow(4, start_w, stop_w - start_w + 1)
      columns[j] = block:max(3, true):max(4, true)
    end
    rows[i] = torch.cat(columns, 4)
  end
  return torch.cat(rows, 3)
end

local AdaptiveAvgPool3d = Module.class("AdaptiveAvgPool3d")

function AdaptiveAvgPool3d.new(output_size)
  local self = setmetatable(Module.new(), AdaptiveAvgPool3d)
  self.output_size = output_size
  return self
end

function AdaptiveAvgPool3d:forward(input)
  return F.adaptive_avg_pool3d(input, self.output_size)
end

local AdaptiveMaxPool3d = Module.class("AdaptiveMaxPool3d")

function AdaptiveMaxPool3d.new(output_size)
  local self = setmetatable(Module.new(), AdaptiveMaxPool3d)
  self.output_size = output_size
  return self
end

function AdaptiveMaxPool3d:forward(input)
  return F.adaptive_max_pool3d(input, self.output_size)
end

local AdaptiveMaxPool1d = Module.class("AdaptiveMaxPool1d")

function AdaptiveMaxPool1d.new(output_size)
  if type(output_size) ~= "number" or output_size < 1 or
      output_size % 1 ~= 0 then
    error("AdaptiveMaxPool1d output_size must be a positive integer", 3)
  end
  local self = setmetatable(Module.new(), AdaptiveMaxPool1d)
  self.output_size = output_size
  return self
end

function AdaptiveMaxPool1d:forward(input)
  if input:dim() < 2 then
    error("AdaptiveMaxPool1d expects a tensor with at least 2 dimensions", 3)
  end
  local dim = input:dim()
  local length = input:size(dim)
  local output_size = self.output_size
  local parts = {}
  for i = 1, output_size do
    local start = math.floor((i - 1) * length / output_size) + 1
    local stop = math.ceil(i * length / output_size)
    parts[i] = input:narrow(dim, start, stop - start + 1)
      :max(dim, true)
  end
  return torch.cat(parts, dim)
end

local LPPool1d = Module.class("LPPool1d")

function LPPool1d.new(norm_type, kernel_size, stride, padding, ceil_mode)
  if type(norm_type) ~= "number" or norm_type <= 0 or
      norm_type == math.huge then
    error("LPPool1d norm_type must be positive and finite", 3)
  end
  local self = setmetatable(Module.new(), LPPool1d)
  self.norm_type = norm_type
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.ceil_mode = ceil_mode and true or false
  return self
end

function LPPool1d:forward(input)
  if input:dim() ~= 3 then
    error("LPPool1d expects an NCL tensor", 3)
  end
  local powered = input:abs():pow(self.norm_type)
  local pooled = torch.avg_pool2d(powered:unsqueeze(3),
    { 1, self.kernel_size }, { 1, self.stride }, { 0, self.padding },
    self.ceil_mode, true)
  return pooled:squeeze(3):mul(self.kernel_size):pow(1 / self.norm_type)
end

local MaxPool3d = Module.class("MaxPool3d")

function MaxPool3d.new(kernel_size, stride, padding, dilation, ceil_mode,
    return_indices)
  local self = setmetatable(Module.new(), MaxPool3d)
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.dilation = dilation or 1
  self.ceil_mode = ceil_mode and true or false
  self.return_indices = return_indices and true or false
  return self
end

function MaxPool3d:forward(input)
  return F.max_pool3d(input, self.kernel_size, self.stride, self.padding,
    self.dilation, self.ceil_mode, self.return_indices)
end

local AvgPool3d = Module.class("AvgPool3d")

function AvgPool3d.new(kernel_size, stride, padding, ceil_mode,
    count_include_pad)
  local self = setmetatable(Module.new(), AvgPool3d)
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.ceil_mode = ceil_mode and true or false
  self.count_include_pad = count_include_pad ~= false
  return self
end

function AvgPool3d:forward(input)
  return F.avg_pool3d(input, self.kernel_size, self.stride, self.padding,
    self.ceil_mode, self.count_include_pad)
end

local LPPool3d = Module.class("LPPool3d")

function LPPool3d.new(norm_type, kernel_size, stride, padding, ceil_mode)
  local self = setmetatable(Module.new(), LPPool3d)
  self.norm_type = norm_type
  self.kernel_size = kernel_size
  self.stride = stride or kernel_size
  self.padding = padding or 0
  self.ceil_mode = ceil_mode and true or false
  return self
end

function LPPool3d:forward(input)
  return F.lp_pool3d(input, self.norm_type, self.kernel_size, self.stride,
    self.padding, self.ceil_mode)
end

local LPPool2d = Module.class("LPPool2d")

function LPPool2d.new(norm_type, kernel_size, stride, padding, ceil_mode)
  if type(norm_type) ~= "number" or norm_type <= 0 or
      norm_type == math.huge then
    error("LPPool2d norm_type must be positive and finite", 3)
  end
  local kernel_h, kernel_w = pair(kernel_size, nil, "kernel_size")
  local stride_h, stride_w = pair(stride, nil, "stride")
  if stride_h == nil then stride_h, stride_w = kernel_h, kernel_w end
  local pad_h, pad_w = pair(padding, 0, "padding")
  local self = setmetatable(Module.new(), LPPool2d)
  self.norm_type = norm_type
  self.kernel_size = { kernel_h, kernel_w }
  self.stride = { stride_h, stride_w }
  self.padding = { pad_h, pad_w }
  self.ceil_mode = ceil_mode and true or false
  return self
end

function LPPool2d:forward(input)
  local powered = input:abs():pow(self.norm_type)
  local pooled = torch.avg_pool2d(powered, self.kernel_size, self.stride,
    self.padding, self.ceil_mode, true)
  local area = self.kernel_size[1] * self.kernel_size[2]
  return pooled:mul(area):pow(1 / self.norm_type)
end

local Unfold = Module.class("Unfold")

function Unfold.new(kernel_size, dilation, padding, stride)
  local self = setmetatable(Module.new(), Unfold)
  self.kernel_size = kernel_size
  self.dilation = dilation or 1
  self.padding = padding or 0
  self.stride = stride or 1
  return self
end

function Unfold:forward(input)
  return F.unfold(input, self.kernel_size, self.dilation, self.padding,
    self.stride)
end

local Fold = Module.class("Fold")

function Fold.new(output_size, kernel_size, dilation, padding, stride)
  local self = setmetatable(Module.new(), Fold)
  self.output_size = output_size
  self.kernel_size = kernel_size
  self.dilation = dilation or 1
  self.padding = padding or 0
  self.stride = stride or 1
  return self
end

function Fold:forward(input)
  return F.fold(input, self.output_size, self.kernel_size, self.dilation,
    self.padding, self.stride)
end

local function make_unpool(name, rank)
  local cls = Module.class(name)
  function cls.new(kernel_size, stride, padding)
    local self = setmetatable(Module.new(), cls)
    self.kernel_size = kernel_size
    self.stride = stride or kernel_size
    self.padding = padding or 0
    return self
  end
  function cls:forward(input, indices, output_size)
    local fn = rank == 1 and F.max_unpool1d or
      (rank == 2 and F.max_unpool2d or F.max_unpool3d)
    return fn(input, indices, output_size, self.kernel_size, self.stride,
      self.padding)
  end
  return cls
end

local MaxUnpool1d = make_unpool("MaxUnpool1d", 1)
local MaxUnpool2d = make_unpool("MaxUnpool2d", 2)
local MaxUnpool3d = make_unpool("MaxUnpool3d", 3)

local function make_fractional_pool(name, rank, fn)
  local cls = Module.class(name)
  function cls.new(kernel_size, output_size, return_indices, random_samples)
    if type(output_size) ~= "table" then
      error(name .. ": output_size must be a table", 3)
    end
    local self = setmetatable(Module.new(), cls)
    self.kernel_size = kernel_size
    self.output_size = output_size
    self.return_indices = return_indices and true or false
    self.random_samples = random_samples
    return self
  end
  function cls:forward(input)
    local output, indices = fn(input, self.output_size, self.random_samples)
    if self.return_indices then return output, indices end
    return output
  end
  return cls
end

local FractionalMaxPool2d = make_fractional_pool("FractionalMaxPool2d", 2,
  F.fractional_max_pool2d)
local FractionalMaxPool3d = make_fractional_pool("FractionalMaxPool3d", 3,
  F.fractional_max_pool3d)

return {
  FractionalMaxPool2d = FractionalMaxPool2d,
  FractionalMaxPool3d = FractionalMaxPool3d,
  MaxPool2d = MaxPool2d,
  AvgPool2d = AvgPool2d,
  AdaptiveAvgPool2d = AdaptiveAvgPool2d,
  MaxPool1d = MaxPool1d,
  AvgPool1d = AvgPool1d,
  AdaptiveAvgPool1d = AdaptiveAvgPool1d,
  AdaptiveMaxPool1d = AdaptiveMaxPool1d,
  AdaptiveMaxPool2d = AdaptiveMaxPool2d,
  AdaptiveAvgPool3d = AdaptiveAvgPool3d,
  AdaptiveMaxPool3d = AdaptiveMaxPool3d,
  LPPool1d = LPPool1d,
  LPPool2d = LPPool2d,
  MaxPool3d = MaxPool3d,
  AvgPool3d = AvgPool3d,
  LPPool3d = LPPool3d,
  Unfold = Unfold,
  Fold = Fold,
  MaxUnpool1d = MaxUnpool1d,
  MaxUnpool2d = MaxUnpool2d,
  MaxUnpool3d = MaxUnpool3d,
}
