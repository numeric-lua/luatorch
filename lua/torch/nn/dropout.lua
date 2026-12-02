--
-- torch.nn.dropout
--
local torch = require("torch")
local Module = require("torch.nn.module")
local F = require("torch.nn.functional")

local function probability(p, name)
  p = p or 0.5
  if type(p) ~= "number" or p < 0 or p > 1 or p ~= p then
    error(name .. " probability must be in [0, 1]", 3)
  end
  return p
end

local function channel_mask(input, p)
  local shape
  if input:dim() == 2 then
    shape = { input:size(1), 1 }
  else
    shape = { input:size(1), input:size(2) }
    for i = 3, input:dim() do shape[i] = 1 end
  end
  return torch.bernoulli(1 - p, shape, { dtype = input:dtype() })
end

local function channel_dropout(input, p, training, inplace)
  if not training or p == 0 then return input end
  if p == 1 then return torch.zeros_like(input) end
  local mask = channel_mask(input, p):div_(1 - p)
  local output = input:mul(mask)
  if inplace then
    torch.no_grad(function() input:copy_(output) end)
    return input
  end
  return output
end

local function alpha_dropout(input, p, training, inplace, channelwise)
  if not training or p == 0 then return input end
  local alpha_prime = -1.7580993408473766
  local scale = 1.0507009873554805
  if p == 1 then
    return torch.full_like(input, alpha_prime * scale)
  end
  local mask
  if channelwise then
    mask = channel_mask(input, p)
  else
    mask = torch.bernoulli(1 - p, input:sizes(), { dtype = input:dtype() })
  end
  local output = input:mul(mask):add(mask:neg():add(1):mul(alpha_prime))
    :mul(scale)
  if inplace then
    torch.no_grad(function() input:copy_(output) end)
    return input
  end
  return output
end

local Dropout = Module.class("Dropout")

function Dropout.new(p, inplace)
  local self = setmetatable(Module.new(), Dropout)
  self.p = probability(p, "Dropout")
  self.inplace = inplace and true or false
  return self
end

function Dropout:forward(input)
  return F.dropout(input, self.p, self.training, self.inplace)
end

function Dropout:format()
  return string.format("Dropout(p=%g, inplace=%s)", self.p,
    tostring(self.inplace))
end

local Dropout1d = Module.class("Dropout1d")

function Dropout1d.new(p, inplace)
  local self = setmetatable(Module.new(), Dropout1d)
  self.p = probability(p, "Dropout1d")
  self.inplace = inplace and true or false
  return self
end

function Dropout1d:forward(input)
  if input:dim() ~= 2 and input:dim() ~= 3 then
    error("Dropout1d expects a CL or NCL tensor", 3)
  end
  return channel_dropout(input, self.p, self.training, self.inplace)
end

local Dropout2d = Module.class("Dropout2d")

function Dropout2d.new(p, inplace)
  local self = setmetatable(Module.new(), Dropout2d)
  self.p = probability(p, "Dropout2d")
  self.inplace = inplace and true or false
  return self
end

function Dropout2d:forward(input)
  if input:dim() ~= 3 and input:dim() ~= 4 then
    error("Dropout2d expects a CHW or NCHW tensor", 3)
  end
  return channel_dropout(input, self.p, self.training, self.inplace)
end

local Dropout3d = Module.class("Dropout3d")

function Dropout3d.new(p, inplace)
  local self = setmetatable(Module.new(), Dropout3d)
  self.p = probability(p, "Dropout3d")
  self.inplace = inplace and true or false
  return self
end

function Dropout3d:forward(input)
  if input:dim() ~= 4 and input:dim() ~= 5 then
    error("Dropout3d expects a CDHW or NCDHW tensor", 3)
  end
  return channel_dropout(input, self.p, self.training, self.inplace)
end

local AlphaDropout = Module.class("AlphaDropout")

function AlphaDropout.new(p, inplace)
  local self = setmetatable(Module.new(), AlphaDropout)
  self.p = probability(p, "AlphaDropout")
  self.inplace = inplace and true or false
  return self
end

function AlphaDropout:forward(input)
  return alpha_dropout(input, self.p, self.training, self.inplace, false)
end

local FeatureAlphaDropout = Module.class("FeatureAlphaDropout")

function FeatureAlphaDropout.new(p, inplace)
  local self = setmetatable(Module.new(), FeatureAlphaDropout)
  self.p = probability(p, "FeatureAlphaDropout")
  self.inplace = inplace and true or false
  return self
end

function FeatureAlphaDropout:forward(input)
  return alpha_dropout(input, self.p, self.training, self.inplace, true)
end

return {
  Dropout = Dropout,
  Dropout1d = Dropout1d,
  Dropout2d = Dropout2d,
  Dropout3d = Dropout3d,
  AlphaDropout = AlphaDropout,
  FeatureAlphaDropout = FeatureAlphaDropout,
}
