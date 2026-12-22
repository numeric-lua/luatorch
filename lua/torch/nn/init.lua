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
local utils = require("torch.nn.utils")

local nn = {
  Module = Module,
  functional = functional,
  utils = utils,
  register_module_forward_pre_hook = Module.register_module_forward_pre_hook,
  register_module_forward_hook = Module.register_module_forward_hook,
  register_module_full_backward_hook = Module.register_module_full_backward_hook,
  register_module_full_backward_pre_hook =
    Module.register_module_full_backward_pre_hook,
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
  require("torch.nn.attention"),
  require("torch.nn.transformer"),
  require("torch.nn.adaptive"),
}

for _, group in ipairs(groups) do
  for name, value in pairs(group) do
    if nn[name] ~= nil then
      error("duplicate nn export: " .. name)
    end
    nn[name] = value
  end
end

for name, value in pairs(require("torch.nn.sync")) do
  if nn[name] ~= nil then
    error("duplicate nn export: " .. name)
  end
  nn[name] = value
end

for name, value in pairs(require("torch.nn.lazy")) do
  if nn[name] ~= nil then
    error("duplicate nn export: " .. name)
  end
  nn[name] = value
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

-- trunc_normal_: N(mean, std) draws restricted to [a, b]. Defaults are
-- mean 0, std 1, a = -2, b = 2, as in PyTorch. Clamping is used instead of
-- rejection sampling; it is only materially different when [a, b] is far
-- from the mean, which PyTorch also warns about.
local function trunc_normal(tensor, mean, std, a, b)
  mean = mean or 0
  std = std or 1
  if not torch.is_tensor(tensor) then
    error("trunc_normal_ expects a tensor", 3)
  end
  if not tensor:is_floating_point() then
    error("trunc_normal_ expects a floating-point tensor", 3)
  end
  if std < 0 then
    error("trunc_normal_ std must be non-negative", 3)
  end
  a = a or -2
  b = b or 2
  if a > b then
    error("trunc_normal_ lower bound must not exceed the upper bound", 3)
  end
  torch.no_grad(function()
    tensor:normal_(mean, std)
    tensor:clamp_(a, b)
  end)
  return tensor
end

-- dirac_: identity-like filters. The layout follows PyTorch: a 3-D weight is
-- (C, in, K), a 4-D weight is (C, in, kH, kW), and a 5-D weight is
-- (C, in, kD, kH, kW). Every center position of the first
-- min(C / groups, in) channels of each group is set to one.
local function dirac(tensor, groups)
  if not torch.is_tensor(tensor) then
    error("dirac_ expects a tensor", 3)
  end
  local sizes = tensor:sizes()
  local rank = tensor:dim()
  if rank < 3 or rank > 5 then
    error("dirac_ expects a tensor with 3, 4, or 5 dimensions", 3)
  end
  groups = groups or 1
  if type(groups) ~= "number" or groups % 1 ~= 0 or groups < 1 then
    error("dirac_ groups must be a positive integer", 3)
  end
  local out_channels = sizes[1]
  if out_channels % groups ~= 0 then
    error("dirac_: the output channels must be divisible by groups", 3)
  end
  local per_group = out_channels / groups
  local paired = math.min(per_group, sizes[2])
  torch.no_grad(function()
    tensor:zero_()
    for group = 0, groups - 1 do
      for d = 0, paired - 1 do
        local out = group * per_group + d + 1
        local input = d + 1
        local filter = tensor:select(1, out):select(1, input)
        for axis = 1, rank - 2 do
          filter = filter:select(1, math.floor(sizes[axis + 2] / 2) + 1)
        end
        filter:fill_(1)
      end
    end
  end)
  return tensor
end

-- sparse_: zeroes a fraction of each column of a 2-D tensor. The values are
-- drawn from N(0, std^2) first, then ceil(sparsity * rows) random rows per
-- column are zeroed, as in PyTorch.
local function sparse(tensor, sparsity, std)
  if not torch.is_tensor(tensor) then
    error("sparse_ expects a tensor", 3)
  end
  local sizes = tensor:sizes()
  if #sizes ~= 2 then
    error("sparse_ expects a 2-D tensor", 3)
  end
  sparsity = sparsity or 0.5
  std = std or 0.01
  if type(sparsity) ~= "number" or sparsity < 0 or sparsity > 1 then
    error("sparse_ sparsity must be between 0 and 1", 3)
  end
  local rows, columns = sizes[1], sizes[2]
  local zeros = math.ceil(sparsity * rows)
  torch.no_grad(function()
    tensor:normal_(0, std)
    if zeros == 0 then return end
    -- A partial Fisher-Yates shuffle picks the zeroed rows per column.
    -- index_put_ needs a pair of index tensors (a column is a view), so the
    -- zeroed positions are marked in a mask and applied with one multiply.
    local mask = torch.ones(sizes, { dtype = tensor:dtype() })
    local order = {}
    for row = 1, rows do order[row] = row end
    for column = 1, columns do
      for i = 1, zeros do
        local j = i + math.random(0, rows - i)
        order[i], order[j] = order[j], order[i]
      end
      local picked = {}
      for i = 1, zeros do picked[i] = { order[i] } end
      mask:index_put_({
        torch.tensor(picked, { dtype = torch.int64 }),
        torch.tensor({ column }, { dtype = torch.int64 }),
      }, 0)
    end
    tensor:mul_(mask)
  end)
  return tensor
end

local function eye(tensor)
  if not torch.is_tensor(tensor) then
    error("eye_ expects a tensor", 3)
  end
  local sizes = tensor:sizes()
  if #sizes ~= 2 then
    error("eye_ expects a 2-D tensor", 3)
  end
  local diagonal = torch.eye(sizes[1], sizes[2], { dtype = tensor:dtype() })
  torch.no_grad(function()
    tensor:copy_(diagonal)
  end)
  return tensor
end

nn.init = {
  normal_ = function(tensor, mean, std)
    if not torch.is_tensor(tensor) then
      error("normal_ expects a tensor", 3)
    end
    mean = mean or 0
    std = std or 1
    if type(mean) ~= "number" or type(std) ~= "number" or std < 0 then
      error("normal_ expects numeric mean and non-negative std", 3)
    end
    torch.no_grad(function()
      tensor:normal_(mean, std)
    end)
    return tensor
  end,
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
  trunc_normal_ = function(tensor, mean, std, a, b)
    return trunc_normal(tensor, mean, std, a, b)
  end,
  dirac_ = function(tensor, groups)
    return dirac(tensor, groups)
  end,
  sparse_ = function(tensor, sparsity, std)
    return sparse(tensor, sparsity, std)
  end,
  eye_ = function(tensor)
    return eye(tensor)
  end,
}

return nn
