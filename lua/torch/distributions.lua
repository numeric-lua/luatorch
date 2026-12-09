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

local Exponential = {}
Exponential.__index = Exponential
Exponential.__name = "Exponential"

function Exponential.new(rate)
  local torch = get_torch()
  rate = as_tensor(rate, "Exponential rate")
  if rate:min():item() <= 0 then
    error("Exponential rate must be positive", 3)
  end
  return setmetatable({ rate = rate }, Exponential)
end

function Exponential:sample(shape)
  local torch = get_torch()
  local base = torch.rand_like(self.rate):clamp_min(1e-20)
    :log():neg():div(self.rate)
  if shape == nil then return base end
  local target = shape
  if type(target) == "number" then target = { target } end
  for _, dimension in ipairs(self.rate:sizes()) do
    target[#target + 1] = dimension
  end
  return torch.rand(unpack(target), { dtype = self.rate:dtype() })
    :clamp_min(1e-20):log():neg():div(self.rate)
end

function Exponential:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Exponential value")
  return self.rate:log():sub(self.rate:mul(value))
end

function Exponential:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Exponential value")
  return self.rate:mul(value):neg():exp():neg():add(1)
end

function Exponential:mean() return self.rate:reciprocal() end
function Exponential:variance() return self.rate:pow(2):reciprocal() end
function Exponential:stddev() return self.rate:reciprocal():sqrt() end
function Exponential:entropy() return self.rate:log():neg():add(1) end

local Poisson = {}
Poisson.__index = Poisson
Poisson.__name = "Poisson"

function Poisson.new(rate)
  local torch = get_torch()
  rate = as_tensor(rate, "Poisson rate")
  if rate:min():item() < 0 then
    error("Poisson rate must be non-negative", 3)
  end
  return setmetatable({ rate = rate }, Poisson)
end

function Poisson:sample(shape)
  local torch = get_torch()
  if shape ~= nil then
    error("Poisson sample shape is not supported", 3)
  end
  local flat = self.rate:flatten()
  local values = {}
  for i = 1, flat:numel() do
    local limit = math.exp(-flat:get(i))
    local product = 1
    local k = 0
    repeat
      k = k + 1
      product = product * torch.rand(1):item()
    until product <= limit
    values[i] = k - 1
  end
  return torch.tensor(values, { dtype = self.rate:dtype() })
    :reshape(self.rate:sizes())
end

function Poisson:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Poisson value")
  return value:mul(self.rate:log()):sub(self.rate)
    :sub(torch.lgamma(value:add(1)))
end

function Poisson:mean() return self.rate end
function Poisson:variance() return self.rate end
function Poisson:stddev() return self.rate:sqrt() end
function Poisson:entropy()
  local torch = get_torch()
  return self.rate:mul(1 - self.rate:log())
    :add(torch.lgamma(self.rate:add(1)))
end

local Laplace = {}
Laplace.__index = Laplace
Laplace.__name = "Laplace"

function Laplace.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "Laplace loc")
  scale = as_tensor(scale, "Laplace scale")
  if scale:min():item() <= 0 then
    error("Laplace scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale }, Laplace)
end

function Laplace:sample(shape)
  local torch = get_torch()
  local base_shape = self.loc:sizes()
  local target = {}
  if shape ~= nil then
    if type(shape) == "number" then shape = { shape } end
    for i = 1, #shape do target[i] = shape[i] end
  end
  for i = 1, #base_shape do target[#target + 1] = base_shape[i] end
  local first = torch.rand(unpack(target), { dtype = self.loc:dtype() })
    :clamp_min(1e-20)
  local second = torch.rand(unpack(target), { dtype = self.loc:dtype() })
    :clamp_min(1e-20)
  return self.loc:add(self.scale:mul(first:log():neg()
    :sub(second:log():neg())))
end

function Laplace:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Laplace value")
  return value:sub(self.loc):abs():div(self.scale):neg()
    :sub(self.scale:mul(2):log())
end

function Laplace:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Laplace value")
  local z = value:sub(self.loc):div(self.scale)
  local lower = z:lt(0):to(z:dtype())
  local positive = z:neg():exp():mul(0.5)
  local upper = z:neg():exp():mul(-0.5):add(1)
  return torch.where(lower:gt(0), positive, upper)
end

function Laplace:mean() return self.loc end
function Laplace:variance() return self.scale:pow(2):mul(2) end
function Laplace:stddev() return self.scale:mul(math.sqrt(2)) end
function Laplace:entropy() return self.scale:log():add(1 + math.log(2)) end

local Cauchy = {}
Cauchy.__index = Cauchy
Cauchy.__name = "Cauchy"

function Cauchy.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "Cauchy loc")
  scale = as_tensor(scale, "Cauchy scale")
  if scale:min():item() <= 0 then
    error("Cauchy scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale }, Cauchy)
end

function Cauchy:sample(shape)
  local torch = get_torch()
  local base_shape = self.loc:sizes()
  local target = {}
  if shape ~= nil then
    if type(shape) == "number" then shape = { shape } end
    for i = 1, #shape do target[i] = shape[i] end
  end
  for i = 1, #base_shape do target[#target + 1] = base_shape[i] end
  local uniform = torch.rand(unpack(target), { dtype = self.loc:dtype() })
    :sub(0.5):mul(math.pi)
  return self.loc:add(self.scale:mul(uniform:tan()))
end

function Cauchy:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Cauchy value")
  local z = value:sub(self.loc):div(self.scale)
  return z:pow(2):add(1):log():neg()
    :sub(self.scale:mul(math.pi):log())
end

function Cauchy:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Cauchy value")
  local z = value:sub(self.loc):div(self.scale)
  return z:atan():div(math.pi):add(0.5)
end

function Cauchy:mean() return self.loc:mul(0 / 0) end
function Cauchy:variance() return self.scale:mul(0 / 0) end

local Geometric = {}
Geometric.__index = Geometric
Geometric.__name = "Geometric"

function Geometric.new(probs)
  local torch = get_torch()
  probs = as_tensor(probs, "Geometric probs")
  if probs:min():item() <= 0 or probs:max():item() >= 1 then
    error("Geometric probs must be in (0, 1)", 3)
  end
  return setmetatable({ probs = probs }, Geometric)
end

function Geometric:sample(shape)
  local torch = get_torch()
  local base_shape = self.probs:sizes()
  local target = {}
  if shape ~= nil then
    if type(shape) == "number" then shape = { shape } end
    for i = 1, #shape do target[i] = shape[i] end
  end
  for i = 1, #base_shape do target[#target + 1] = base_shape[i] end
  local uniform = torch.rand(unpack(target), { dtype = self.probs:dtype() })
    :clamp_min(1e-20)
  local one_minus = self.probs:neg():add(1)
  return uniform:log():div(one_minus:log()):floor()
end

function Geometric:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Geometric value")
  local one_minus = self.probs:neg():add(1)
  return value:mul(one_minus:log()):add(self.probs:log())
end

function Geometric:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Geometric value")
  local one_minus = self.probs:neg():add(1)
  return one_minus:pow(value:add(1)):neg():add(1)
end

function Geometric:mean() return self.probs:neg():add(1):div(self.probs) end
function Geometric:variance()
  return self.probs:neg():add(1):div(self.probs:pow(2))
end

local function distribution_sample_shape(shape, base_sizes)
  local target = {}
  if shape ~= nil then
    if type(shape) == "number" then shape = { shape } end
    for i = 1, #shape do target[i] = shape[i] end
  end
  for i = 1, #base_sizes do target[#target + 1] = base_sizes[i] end
  return target
end

local LogNormal = {}
LogNormal.__index = LogNormal
LogNormal.__name = "LogNormal"

function LogNormal.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "LogNormal loc")
  scale = as_tensor(scale, "LogNormal scale")
  if scale:min():item() <= 0 then
    error("LogNormal scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale }, LogNormal)
end

function LogNormal:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.loc:sizes())
  return torch.randn(unpack(target), { dtype = self.loc:dtype() })
    :mul(self.scale):add(self.loc):exp()
end

function LogNormal:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "LogNormal value")
  local z = value:log():sub(self.loc):div(self.scale)
  return z:mul(z):mul(-0.5):sub(self.scale:log())
    :sub(value:log()):sub(0.5 * math.log(2 * math.pi))
end

function LogNormal:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "LogNormal value")
  local z = value:log():sub(self.loc):div(self.scale:mul(math.sqrt(2)))
  return torch.special.erf(z):add(1):mul(0.5)
end

function LogNormal:mean()
  return self.loc:add(self.scale:pow(2):mul(0.5)):exp()
end
function LogNormal:variance()
  local variance = self.scale:pow(2):exp():sub(1)
  return variance:mul(self.loc:mul(2):add(self.scale:pow(2)):exp())
end

function LogNormal:entropy()
  return self.loc:add(0.5):add(self.scale:mul(math.sqrt(2 * math.pi)):log())
end

local HalfNormal = {}
HalfNormal.__index = HalfNormal
HalfNormal.__name = "HalfNormal"

function HalfNormal.new(scale)
  local torch = get_torch()
  scale = as_tensor(scale, "HalfNormal scale")
  if scale:min():item() <= 0 then
    error("HalfNormal scale must be positive", 3)
  end
  return setmetatable({ scale = scale }, HalfNormal)
end

function HalfNormal:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.scale:sizes())
  return torch.randn(unpack(target), { dtype = self.scale:dtype() })
    :abs():mul(self.scale)
end

function HalfNormal:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfNormal value")
  local z = value:div(self.scale)
  return z:pow(2):mul(-0.5):sub(self.scale:log())
    :sub(0.5 * math.log(math.pi / 2))
end

function HalfNormal:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfNormal value")
  return torch.special.erf(value:div(self.scale:mul(math.sqrt(2))))
end

function HalfNormal:mean() return self.scale:mul(math.sqrt(2 / math.pi)) end
function HalfNormal:variance()
  return self.scale:pow(2):mul(1 - 2 / math.pi)
end

function HalfNormal:entropy()
  return self.scale:mul(math.sqrt(math.pi / 2)):log():add(0.5)
end

local Weibull = {}
Weibull.__index = Weibull
Weibull.__name = "Weibull"

function Weibull.new(scale, concentration)
  local torch = get_torch()
  scale = as_tensor(scale, "Weibull scale")
  concentration = as_tensor(concentration, "Weibull concentration")
  if scale:min():item() <= 0 or concentration:min():item() <= 0 then
    error("Weibull scale and concentration must be positive", 3)
  end
  return setmetatable({ scale = scale, concentration = concentration },
    Weibull)
end

function Weibull:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.scale:sizes())
  local uniform = torch.rand(unpack(target), { dtype = self.scale:dtype() })
    :clamp_min(1e-20)
  return uniform:log():neg():pow(self.concentration:reciprocal())
    :mul(self.scale)
end

function Weibull:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Weibull value")
  local z = value:div(self.scale)
  return self.concentration:log():sub(self.scale:log())
    :add(self.concentration:sub(1):mul(z:log()))
    :sub(z:pow(self.concentration))
end

function Weibull:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Weibull value")
  local z = value:div(self.scale):pow(self.concentration)
  return z:neg():exp():neg():add(1)
end

function Weibull:mean()
  local torch = get_torch()
  return self.scale:mul(torch.lgamma(
    self.concentration:reciprocal():add(1)):exp())
end

function Weibull:variance()
  local torch = get_torch()
  local k = self.concentration
  local second = torch.lgamma(k:reciprocal():mul(2):add(1)):exp()
  local first = torch.lgamma(k:reciprocal():add(1)):exp():pow(2)
  return self.scale:pow(2):mul(second:sub(first))
end

function Weibull:entropy()
  local euler = 0.5772156649015329
  return self.scale:div(self.concentration):log()
    :add(self.concentration:reciprocal():neg():add(1):mul(euler):add(1))
end

local Gumbel = {}
Gumbel.__index = Gumbel
Gumbel.__name = "Gumbel"

function Gumbel.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "Gumbel loc")
  scale = as_tensor(scale, "Gumbel scale")
  if scale:min():item() <= 0 then
    error("Gumbel scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale }, Gumbel)
end

function Gumbel:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.loc:sizes())
  local uniform = torch.rand(unpack(target), { dtype = self.loc:dtype() })
    :clamp_min(1e-20)
  return uniform:log():neg():log():neg():mul(self.scale):add(self.loc)
end

function Gumbel:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Gumbel value")
  local z = value:sub(self.loc):div(self.scale)
  return z:add(z:neg():exp()):neg():sub(self.scale:log())
end

function Gumbel:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Gumbel value")
  local z = value:sub(self.loc):div(self.scale)
  return z:neg():exp():neg():exp()
end

function Gumbel:mean()
  return self.loc:add(self.scale:mul(0.5772156649015329))
end

function Gumbel:variance()
  return self.scale:pow(2):mul(math.pi * math.pi / 6)
end

function Gumbel:entropy()
  return self.scale:log():add(0.5772156649015329 + 1)
end

local Pareto = {}
Pareto.__index = Pareto
Pareto.__name = "Pareto"

function Pareto.new(scale, alpha)
  local torch = get_torch()
  scale = as_tensor(scale, "Pareto scale")
  alpha = as_tensor(alpha, "Pareto alpha")
  if scale:min():item() <= 0 or alpha:min():item() <= 0 then
    error("Pareto scale and alpha must be positive", 3)
  end
  return setmetatable({ scale = scale, alpha = alpha }, Pareto)
end

function Pareto:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.scale:sizes())
  local uniform = torch.rand(unpack(target), { dtype = self.scale:dtype() })
    :clamp_min(1e-20)
  return self.scale:div(uniform:pow(self.alpha:reciprocal()))
end

function Pareto:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Pareto value")
  return self.alpha:log():add(self.alpha:mul(self.scale:log()))
    :sub(self.alpha:add(1):mul(value:log()))
end

function Pareto:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Pareto value")
  return self.scale:div(value):pow(self.alpha):neg():add(1)
end

function Pareto:mean() return self.alpha:mul(self.scale)
  :div(self.alpha:sub(1)) end
function Pareto:variance()
  local denominator = self.alpha:sub(1):pow(2):mul(self.alpha:sub(2))
  return self.scale:pow(2):mul(self.alpha):div(denominator)
end

function Pareto:entropy()
  return self.scale:div(self.alpha):log():add(1)
    :add(self.alpha:reciprocal())
end

M.Normal = function(loc, scale) return Normal.new(loc, scale) end
M.Bernoulli = function(probs) return Bernoulli.new(probs) end
M.Uniform = function(low, high) return Uniform.new(low, high) end
M.Categorical = function(probs) return Categorical.new(probs) end
M.Independent = function(base, n) return Independent.new(base, n) end
M.LogNormal = function(loc, scale) return LogNormal.new(loc, scale) end
M.HalfNormal = function(scale) return HalfNormal.new(scale) end
M.Weibull = function(scale, concentration)
  return Weibull.new(scale, concentration)
end
M.Gumbel = function(loc, scale) return Gumbel.new(loc, scale) end
M.Pareto = function(scale, alpha) return Pareto.new(scale, alpha) end
M.Exponential = function(rate) return Exponential.new(rate) end
M.Poisson = function(rate) return Poisson.new(rate) end
M.Laplace = function(loc, scale) return Laplace.new(loc, scale) end
M.Cauchy = function(loc, scale) return Cauchy.new(loc, scale) end
M.Geometric = function(probs) return Geometric.new(probs) end
M.kl_divergence = kl_divergence

return M
