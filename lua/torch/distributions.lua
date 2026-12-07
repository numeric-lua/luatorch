--
-- torch.distributions: small, tensor-native probability distributions.
--
-- Loaded from torch/init.lua, so torch itself is required lazily at call time.
local function get_torch() return require("torch") end

local M = {}

local function as_tensor(value, name)
  local torch = get_torch()
  if torch.is_tensor(value) then return value end
  if type(value) == "number" then
    return torch.tensor(value)
  end
  error(name .. " must be a Tensor or a number", 3)
end

local function sample_shape_tensor(value, shape)
  local torch = get_torch()
  if shape == nil then return value end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("sample shape must be a number or table", 3)
  end
  local full = {}
  for i = 1, #shape do full[#full + 1] = shape[i] end
  for _, dimension in ipairs(value:sizes()) do full[#full + 1] = dimension end
  return value:reshape(1):expand(full)
end

-- Normal ---------------------------------------------------------------------

local Normal = {}
Normal.__index = Normal
Normal.__name = "Normal"

function Normal.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "Normal loc")
  scale = as_tensor(scale, "Normal scale")
  if scale:min():item() <= 0 then
    error("Normal scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale }, Normal)
end

function Normal:sample(shape)
  local torch = get_torch()
  if shape == nil then
    return torch.randn_like(self.loc):mul(self.scale):add(self.loc)
  end
  local target = {}
  if type(shape) == "number" then shape = { shape } end
  for i = 1, #shape do target[i] = shape[i] end
  for _, dimension in ipairs(self.loc:sizes()) do
    target[#target + 1] = dimension
  end
  return torch.randn(unpack(target)):mul(self.scale):add(self.loc)
end

function Normal:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Normal value")
  local z = value:sub(self.loc):div(self.scale)
  return z:mul(z):mul(-0.5):sub(self.scale:log())
    :sub(0.5 * math.log(2 * math.pi))
end

function Normal:mean() return self.loc end
function Normal:stddev() return self.scale end

function Normal:entropy()
  return self.scale:log():add(0.5 * math.log(2 * math.pi * math.exp(1)))
end

function Normal:rsample(shape) return self:sample(shape) end

function Normal:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Normal value")
  local z = value:sub(self.loc):div(self.scale:mul(math.sqrt(2)))
  return torch.special.erf(z):add(1):mul(0.5)
end

-- Bernoulli ------------------------------------------------------------------
-- Bernoulli ------------------------------------------------------------------

local Bernoulli = {}
Bernoulli.__index = Bernoulli
Bernoulli.__name = "Bernoulli"

function Bernoulli.new(probs)
  local torch = get_torch()
  probs = as_tensor(probs, "Bernoulli probs")
  if probs:min():item() < 0 or probs:max():item() > 1 then
    error("Bernoulli probs must be in [0, 1]", 3)
  end
  return setmetatable({ probs = probs }, Bernoulli)
end

function Bernoulli:sample(shape)
  local torch = get_torch()
  local probs = sample_shape_tensor(self.probs, shape)
  return torch.rand_like(probs):lt(probs):to(torch.float32)
end

function Bernoulli:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Bernoulli value")
  local eps = 1e-12
  local p = self.probs:clamp(eps, 1 - eps)
  return value:mul(p:log()):add(value:neg():add(1):mul(p:neg():add(1):log()))
end

function Bernoulli:entropy()
  local eps = 1e-12
  local p = self.probs:clamp(eps, 1 - eps)
  return p:mul(p:log()):add(p:neg():add(1):mul(p:neg():add(1):log())):mul(-1)
end

function Bernoulli:mean() return self.probs end
function Bernoulli:mean() return self.probs end

-- Uniform --------------------------------------------------------------------

local Uniform = {}
Uniform.__index = Uniform
Uniform.__name = "Uniform"

function Uniform.new(low, high)
  low = as_tensor(low, "Uniform low")
  high = as_tensor(high, "Uniform high")
  if high:le(low):any():item() then
    error("Uniform high must exceed low", 3)
  end
  return setmetatable({ low = low, high = high }, Uniform)
end

function Uniform:sample(shape)
  local torch = get_torch()
  local low = sample_shape_tensor(self.low, shape)
  local high = sample_shape_tensor(self.high, shape)
  return torch.rand_like(high):mul(high:sub(low)):add(low)
end

function Uniform:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Uniform value")
  return self.high:sub(self.low):log():mul(-1):expand(value:sizes())
end

function Uniform:entropy()
  return self.high:sub(self.low):log()
end

-- Categorical ----------------------------------------------------------------
-- Categorical ----------------------------------------------------------------

local Categorical = {}
Categorical.__index = Categorical
Categorical.__name = "Categorical"

function Categorical.new(probs)
  local torch = get_torch()
  probs = as_tensor(probs, "Categorical probs")
  if probs:dim() ~= 1 and probs:dim() ~= 2 then
    error("Categorical probs must be 1-D or 2-D", 3)
  end
  if probs:min():item() < 0 then
    error("Categorical probs must be non-negative", 3)
  end
  local sums = probs:sum(probs:dim())
  if sums:min():item() <= 0 then
    error("Categorical probs must have positive rows", 3)
  end
  return setmetatable({ probs = probs }, Categorical)
end

function Categorical:_row(row)
  local torch = get_torch()
  local probs = self.probs
  if probs:dim() == 1 then return probs end
  return probs:select(1, row)
end

function Categorical:sample(shape)
  local torch = get_torch()
  local probs = self.probs
  if probs:dim() == 1 then
    local value = torch.rand(1):item()
    local cumulative = 0
    for index = 1, probs:numel() do
      cumulative = cumulative + probs:get(index) / probs:sum():item()
      if value <= cumulative then return torch.tensor(index, { dtype = torch.int64 }) end
    end
    return torch.tensor(probs:numel(), { dtype = torch.int64 })
  end
  local results = {}
  for row = 1, probs:size(1) do
    local distribution = Categorical.new(probs:select(1, row))
    results[row] = distribution:sample():item()
  end
  return torch.tensor(results, { dtype = torch.int64 })
end

function Categorical:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Categorical value")
  local probs = self.probs
  local normalized = probs:div(probs:sum(probs:dim(), true))
  if probs:dim() == 1 then
    return normalized:select(1, value:item()):log()
  end
  local logs = {}
  for row = 1, probs:size(1) do
    logs[row] = normalized:get(row, value:get(row)):log()
  end
  return torch.tensor(logs)
end

function Categorical:entropy()
  local normalized = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local terms = normalized:mul(normalized:clamp_min(1e-12):log())
  if normalized:dim() == 1 then return terms:sum():mul(-1) end
  return terms:sum(2):mul(-1)
end

local function kl_divergence(p, q)
  local name = getmetatable(p) and getmetatable(p).__name
  if name ~= (getmetatable(q) and getmetatable(q).__name) then
    error("kl_divergence expects distributions of the same family", 3)
  end
  if name == "Normal" then
    local variance_ratio = p.scale:pow(2):div(q.scale:pow(2):mul(2))
    local mean_term = q.loc:sub(p.loc):pow(2):div(q.scale:pow(2):mul(2))
    return variance_ratio:add(mean_term):sub(0.5)
      :add(q.scale:log():sub(p.scale:log()))
  elseif name == "Bernoulli" then
    local eps = 1e-12
    local pprob = p.probs:clamp(eps, 1 - eps)
    local qprob = q.probs:clamp(eps, 1 - eps)
    return pprob:mul(pprob:div(qprob):log())
      :add(pprob:neg():add(1):mul(pprob:neg():add(1):div(qprob:neg():add(1)):log()))
  elseif name == "Categorical" then
    local eps = 1e-12
    local pprob = p.probs:div(p.probs:sum(p.probs:dim(), true))
    local qprob = q.probs:div(q.probs:sum(q.probs:dim(), true))
    local terms = pprob:mul(pprob:clamp_min(eps):div(qprob:clamp_min(eps)):log())
    return terms:sum(p.probs:dim())
  end
  error("kl_divergence does not support " .. tostring(name), 3)
end

local Independent = {}
Independent.__index = Independent
Independent.__name = "Independent"

function Independent.new(base, reinterpreted_batch_ndims)
  if type(base) ~= "table" or base.log_prob == nil then
    error("Independent expects a distribution", 3)
  end
  if type(reinterpreted_batch_ndims) ~= "number" or
      reinterpreted_batch_ndims < 1 or reinterpreted_batch_ndims % 1 ~= 0 then
    error("Independent reinterpreted_batch_ndims must be positive", 3)
  end
  return setmetatable({
    base = base,
    reinterpreted_batch_ndims = reinterpreted_batch_ndims,
  }, Independent)
end

local function reduce_last(value, count, method)
  local result = value
  for _ = 1, count do result = result[method](result, -1) end
  return result
end

function Independent:sample(shape) return self.base:sample(shape) end

function Independent:log_prob(value)
  return reduce_last(self.base:log_prob(value),
    self.reinterpreted_batch_ndims, "sum")
end

function Independent:entropy()
  return reduce_last(self.base:entropy(),
    self.reinterpreted_batch_ndims, "sum")
end

function Independent:mean() return self.base:mean() end
function Independent:stddev()
  return self.base.stddev and self.base:stddev() or nil
end

M.Normal = function(loc, scale) return Normal.new(loc, scale) end
M.Bernoulli = function(probs) return Bernoulli.new(probs) end
M.Uniform = function(low, high) return Uniform.new(low, high) end
M.Categorical = function(probs) return Categorical.new(probs) end
M.Independent = function(base, n) return Independent.new(base, n) end
M.kl_divergence = kl_divergence

return M
