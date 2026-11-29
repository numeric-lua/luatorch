--
-- torch.nn
--
--   local nn = require("torch.nn")
--   local model = nn.Sequential(
--     nn.Linear(2, 16), nn.ReLU(),
--     nn.Linear(16, 2))
--
-- Modules implement forward() only; training uses Tensor autograd:
--
--   local loss = nn.CrossEntropyLoss()(model(x), y)
--   optimizer:zero_grad()
--   loss:backward()
--   optimizer:step()
--
local torch = require("torch")
local Module = require("torch.nn.module")
local functional = require("torch.nn.functional")
local serialization = require("torch.nn.serialization")
local safetensors = require("torch.nn.safetensors")

local nn = {
  Module = Module,
  functional = functional,
}

local groups = {
  require("torch.nn.basic"),
  require("torch.nn.loss"),
  require("torch.nn.conv"),
  require("torch.nn.pooling"),
  require("torch.nn.normalization"),
  require("torch.nn.embedding"),
  require("torch.nn.dropout"),
  require("torch.nn.rnn"),
}

for _, group in ipairs(groups) do
  for name, value in pairs(group) do
    if nn[name] ~= nil then
      error("duplicate nn export: " .. name)
    end
    nn[name] = value
  end
end

-- Weight initialisation helpers ---------------------------------------------

nn.save = serialization.save
nn.load = serialization.load
nn.safetensors = safetensors

local function init_fans(tensor, name)
  if not torch.is_tensor(tensor) then
    error(name .. " expects a tensor", 3)
  end
  if tensor:dim() < 2 then
    error(name .. " expects a tensor with at least 2 dimensions", 3)
  end
  if not tensor:is_floating_point() then
    error(name .. " expects a floating-point tensor", 3)
  end
  local sizes = tensor:sizes()
  local receptive_field = 1
  for i = 3, #sizes do receptive_field = receptive_field * sizes[i] end
  return sizes[2] * receptive_field, sizes[1] * receptive_field
end

local function calculate_gain(nonlinearity, param)
  nonlinearity = nonlinearity or "leaky_relu"
  if nonlinearity == "linear" or nonlinearity == "conv1d" or
      nonlinearity == "conv2d" or nonlinearity == "conv3d" or
      nonlinearity == "sigmoid" then
    return 1
  elseif nonlinearity == "tanh" then
    return 5 / 3
  elseif nonlinearity == "relu" then
    return math.sqrt(2)
  elseif nonlinearity == "leaky_relu" then
    param = param or 0.01
    return math.sqrt(2 / (1 + param * param))
  elseif nonlinearity == "selu" then
    return 3 / 4
  end
  error("calculate_gain: unsupported nonlinearity '" ..
    tostring(nonlinearity) .. "'", 3)
end

local function xavier(tensor, gain, normal)
  local fan_in, fan_out = init_fans(tensor, "xavier")
  if fan_in + fan_out == 0 then
    error("xavier initialization requires a non-empty tensor", 3)
  end
  gain = gain or 1
  torch.no_grad(function()
    if normal then
      tensor:normal_(0, gain * math.sqrt(2 / (fan_in + fan_out)))
    else
      local bound = gain * math.sqrt(6 / (fan_in + fan_out))
      tensor:uniform_(-bound, bound)
    end
  end)
  return tensor
end

local function kaiming(tensor, a, mode, nonlinearity, normal)
  local fan_in, fan_out = init_fans(tensor, "kaiming")
  mode = mode or "fan_in"
  if mode ~= "fan_in" and mode ~= "fan_out" then
    error("kaiming mode must be 'fan_in' or 'fan_out'", 3)
  end
  local fan = mode == "fan_in" and fan_in or fan_out
  if fan == 0 then
    error("kaiming initialization requires a non-empty fan", 3)
  end
  local std = calculate_gain(nonlinearity, a) / math.sqrt(fan)
  torch.no_grad(function()
    if normal then
      tensor:normal_(0, std)
    else
      local bound = math.sqrt(3) * std
      tensor:uniform_(-bound, bound)
    end
  end)
  return tensor
end

local function orthogonal(tensor, gain)
  local sizes = tensor:sizes()
  init_fans(tensor, "orthogonal")
  gain = gain or 1
  local rows = sizes[1]
  local columns = 1
  for i = 2, #sizes do columns = columns * sizes[i] end
  if rows == 0 or columns == 0 then
    error("orthogonal initialization requires a non-empty tensor", 3)
  end
  torch.no_grad(function()
    local flat = torch.randn(rows, columns, { dtype = tensor:dtype() })
    local transposed = rows < columns
    if transposed then flat = flat:t() end
    local q, r = torch.linalg.qr(flat, "reduced")
    local diagonal = r:diag()
    local signs = diagonal:sign()
    signs = torch.where(signs:eq(0), torch.ones_like(signs), signs)
    q = q:mul(signs:reshape({ 1, signs:numel() }))
    if transposed then q = q:t() end
    tensor:copy_(q:mul(gain):reshape(sizes))
  end)
  return tensor
end

nn.init = {
  uniform_ = function(tensor, low, high)
    low = low or 0
    high = high or 1
    torch.no_grad(function()
      tensor:uniform_(low, high)
    end)
    return tensor
  end,
  constant_ = function(tensor, value)
    torch.no_grad(function()
      tensor:fill_(value)
    end)
    return tensor
  end,
  zeros_ = function(tensor)
    return nn.init.constant_(tensor, 0)
  end,
  ones_ = function(tensor)
    return nn.init.constant_(tensor, 1)
  end,
  calculate_gain = calculate_gain,
  xavier_uniform_ = function(tensor, gain)
    return xavier(tensor, gain, false)
  end,
  xavier_normal_ = function(tensor, gain)
    return xavier(tensor, gain, true)
  end,
  kaiming_uniform_ = function(tensor, a, mode, nonlinearity)
    return kaiming(tensor, a, mode, nonlinearity, false)
  end,
  kaiming_normal_ = function(tensor, a, mode, nonlinearity)
    return kaiming(tensor, a, mode, nonlinearity, true)
  end,
  orthogonal_ = function(tensor, gain)
    return orthogonal(tensor, gain)
  end,
}

return nn
