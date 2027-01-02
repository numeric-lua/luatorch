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

local function scalar_lgamma(x)
  local torch = get_torch()
  return torch.lgamma(torch.tensor(x, { dtype = torch.float64 })):item()
end

local function betacf(a, b, x)
  local max_iterations, eps, tiny = 200, 3e-14, 1e-300
  local qab, qap, qam = a + b, a + 1, a - 1
  local c = 1
  local d = 1 - qab * x / qap
  if math.abs(d) < tiny then d = tiny end
  d = 1 / d
  local h = d
  for m = 1, max_iterations do
    local m2 = 2 * m
    local aa = m * (b - m) * x / ((qam + m2) * (a + m2))
    d = 1 + aa * d
    if math.abs(d) < tiny then d = tiny end
    c = 1 + aa / c
    if math.abs(c) < tiny then c = tiny end
    d = 1 / d
    h = h * d * c
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
    d = 1 + aa * d
    if math.abs(d) < tiny then d = tiny end
    c = 1 + aa / c
    if math.abs(c) < tiny then c = tiny end
    d = 1 / d
    local delta = d * c
    h = h * delta
    if math.abs(delta - 1) < eps then break end
  end
  return h
end

local function regularized_beta(x, a, b)
  if x <= 0 then return 0 end
  if x >= 1 then return 1 end
  local log_front = scalar_lgamma(a + b) - scalar_lgamma(a) -
    scalar_lgamma(b) + a * math.log(x) + b * math.log(1 - x)
  local front = math.exp(log_front)
  if x < (a + 1) / (a + b + 2) then
    return front * betacf(a, b, x) / a
  end
  return 1 - front * betacf(b, a, 1 - x) / b
end

local function invert_cdf(cdf, q, low, high)
  if q <= 0 then return low end
  if q >= 1 then return high end
  local lo, hi = low, high
  for _ = 1, 120 do
    local mid = (lo + hi) / 2
    if cdf(mid) < q then lo = mid else hi = mid end
    if hi - lo < 1e-12 then break end
  end
  return (lo + hi) / 2
end

local function regularized_gamma(a, x)
  local torch = get_torch()
  return torch.special.gammainc(torch.tensor(a, { dtype = torch.float64 }),
    torch.tensor(x, { dtype = torch.float64 })):item()
end

local function invert_positive_cdf(cdf, q)
  if q <= 0 then return 0 end
  local high = 1
  for _ = 1, 60 do
    if cdf(high) >= q then break end
    high = high * 2
  end
  return invert_cdf(cdf, q, 0, high)
end

local function invert_integer_cdf(cdf, q)
  if q <= 0 then return 0 end
  local high = 1
  for _ = 1, 60 do
    if cdf(high) >= q then break end
    high = high * 2
  end
  local low = 0
  while low < high do
    local mid = math.floor((low + high) / 2)
    if cdf(mid) >= q then high = mid else low = mid + 1 end
  end
  return low
end

local function scalar_map(tensor, fn)
  local torch = get_torch()
  local values = {}
  local flat = tensor:reshape(tensor:numel())
  for index = 1, tensor:numel() do
    values[index] = fn(flat:get(index))
  end
  return torch.tensor(values, { dtype = tensor:dtype() })
    :reshape(tensor:sizes())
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
  if value:numel() == 1 then
    return value:reshape(1):expand(full)
  end
  local padded = {}
  for i = 1, #shape do padded[#padded + 1] = 1 end
  for _, dimension in ipairs(value:sizes()) do
    padded[#padded + 1] = dimension
  end
  return value:reshape(padded):expand(unpack(full))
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
  return torch.randn(target, { dtype = self.loc:dtype() })
    :mul(self.scale):add(self.loc)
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
function Normal:variance() return self.scale:pow(2) end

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

function Normal:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Normal quantile")
  local z = torch.erfinv(value:mul(2):sub(1)):mul(math.sqrt(2))
  return self.loc:add(self.scale:mul(z))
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

function Uniform:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Uniform value")
  return value:sub(self.low):div(self.high:sub(self.low))
end

function Uniform:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Uniform quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Uniform icdf expects quantiles in [0, 1]", 3)
  end
  return value:mul(self.high:sub(self.low)):add(self.low)
end

function Uniform:mean()
  return self.low:add(self.high):div(2)
end

function Uniform:variance()
  return self.high:sub(self.low):pow(2):div(12)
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

local function normalize_shape_argument(shape)
  local target = {}
  if shape == nil then return target end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("sample shape must be a number or table", 3)
  end
  for i = 1, #shape do
    local value = shape[i]
    if type(value) ~= "number" or value % 1 ~= 0 or value < 0 then
      error("sample shape must contain non-negative integers", 3)
    end
    target[i] = value
  end
  return target
end

local function reshape_or_scalar(values, target)
  local torch = get_torch()
  if #target == 0 then
    return torch.tensor(values[1], { dtype = torch.int64 })
  end
  return torch.tensor(values, { dtype = torch.int64 }):reshape(target)
end

local function draw_categorical_row(probs, offset)
  local torch = get_torch()
  local value = torch.rand(1):item()
  local total = 0
  local last = offset
  for index = 1, probs:numel() do
    local p = probs:get(offset + index)
    total = total + p
    if value <= total then return index end
    last = index
  end
  return last
end

function Categorical:sample(shape)
  local torch = get_torch()
  local probs = self.probs
  local sample_shape = normalize_shape_argument(shape)
  if probs:dim() == 1 then
    local normalized = probs:div(probs:sum())
    local count = 1
    for _, size in ipairs(sample_shape) do count = count * size end
    if count == 0 then
      return torch.zeros(sample_shape, { dtype = torch.int64 })
    end
    local cumulative = {}
    local total = 0
    for index = 1, probs:numel() do
      total = total + normalized:get(index)
      cumulative[index] = total
    end
    local values = {}
    for i = 1, count do
      local draw = torch.rand(1):item()
      local picked = probs:numel()
      for index = 1, probs:numel() do
        if draw <= cumulative[index] then picked = index; break end
      end
      values[i] = picked
    end
    return reshape_or_scalar(values, sample_shape)
  end
  local batch = probs:size(1)
  local target = {}
  for i = 1, #sample_shape do target[i] = sample_shape[i] end
  target[#target + 1] = batch
  local sample_count = 1
  for _, size in ipairs(sample_shape) do sample_count = sample_count * size end
  if sample_count == 0 then
    return torch.zeros(target, { dtype = torch.int64 })
  end
  local rows = {}
  local totals = {}
  local cumulatives = {}
  for row = 1, batch do
    local vector = probs:select(1, row)
    local normalized = vector:div(vector:sum())
    cumulatives[row] = {}
    local total = 0
    for index = 1, vector:numel() do
      total = total + normalized:get(index)
      cumulatives[row][index] = total
    end
    totals[row] = total
  end
  local values = {}
  for _ = 1, sample_count do
    for row = 1, batch do
      local draw = torch.rand(1):item()
      local picked = probs:size(2)
      for index = 1, probs:size(2) do
        if draw <= cumulatives[row][index] then picked = index; break end
      end
      values[#values + 1] = picked
    end
  end
  return torch.tensor(values, { dtype = torch.int64 }):reshape(target)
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

local kl_registry = {}

local function kl_type_name(value)
  if type(value) == "string" then return value end
  if type(value) == "table" then
    return value.__name or (value.__index and value.__index.__name)
  end
  return nil
end

local function register_kl(p_type, q_type, fn)
  local p_name = kl_type_name(p_type)
  local q_name = kl_type_name(q_type)
  if p_name == nil or q_name == nil then
    error("register_kl expects distribution classes or family names", 3)
  end
  if type(fn) ~= "function" then
    error("register_kl expects a function", 3)
  end
  kl_registry[p_name .. "\0" .. q_name] = fn
end

local function kl_divergence(p, q)
  local name = getmetatable(p) and getmetatable(p).__name
  local qname = getmetatable(q) and getmetatable(q).__name
  local custom = name ~= nil and qname ~= nil and
    kl_registry[name .. "\0" .. qname]
  if custom ~= nil then return custom(p, q) end
  if name ~= qname then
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
  elseif name == "Exponential" then
    return p.rate:div(q.rate):log():add(q.rate:div(p.rate):sub(1))
  elseif name == "Laplace" then
    local delta = p.loc:sub(q.loc):abs()
    return q.scale:div(p.scale):log():add(delta:div(q.scale))
      :add(p.scale:div(q.scale):mul(delta:div(q.scale):neg():exp()))
      :sub(1)
  elseif name == "Poisson" then
    local torch = get_torch()
    return q.rate:sub(p.rate):add(p.rate:mul(p.rate:log():sub(q.rate:log())))
  elseif name == "Gamma" then
    local torch = get_torch()
    local ap, bp = p.concentration, p.rate
    local aq, bq = q.concentration, q.rate
    return ap:sub(aq):mul(torch.special.psi(ap))
      :sub(torch.lgamma(ap)):add(torch.lgamma(aq))
      :add(aq:mul(bp:log():sub(bq:log())))
      :add(ap:mul(bq:div(bp):sub(1)))
  elseif name == "MultivariateNormal" then
    local torch = get_torch()
    local k = p.loc:numel()
    local diff = q.loc:sub(p.loc)
    local solved = torch.linalg.solve(q.covariance_matrix, diff)
    local trace_matrix = torch.linalg.solve(q.covariance_matrix,
      p.covariance_matrix)
    local trace = trace_matrix:mul(torch.eye(k, k,
      { dtype = p.loc:dtype() })):sum()
    local log_det_q = q.scale_tril:diagonal():log():sum():mul(2)
    local log_det_p = p.scale_tril:diagonal():log():sum():mul(2)
    return trace:add(diff:dot(solved)):sub(k)
      :add(log_det_q):sub(log_det_p):mul(0.5)
  elseif name == "Beta" then
    local torch = get_torch()
    local a1, a0 = p.concentration1, p.concentration0
    local b1, b0 = q.concentration1, q.concentration0
    local log_beta = function(x, y)
      return torch.lgamma(x):add(torch.lgamma(y)):sub(torch.lgamma(x:add(y)))
    end
    return log_beta(b1, b0):sub(log_beta(a1, a0))
      :add(a1:sub(b1):mul(torch.special.psi(a1)))
      :add(a0:sub(b0):mul(torch.special.psi(a0)))
      :add(b1:sub(a1):add(b0:sub(a0)):mul(torch.special.psi(a1:add(a0))))
  elseif name == "LogNormal" then
    local variance_ratio = p.scale:pow(2):div(q.scale:pow(2):mul(2))
    local mean_term = q.loc:sub(p.loc):pow(2):div(q.scale:pow(2):mul(2))
    return variance_ratio:add(mean_term):sub(0.5)
      :add(q.scale:log():sub(p.scale:log()))
  elseif name == "HalfNormal" then
    return q.scale:div(p.scale):log()
      :add(p.scale:pow(2):sub(q.scale:pow(2))
        :div(q.scale:pow(2):mul(2)))
  elseif name == "Chi2" then
    local torch = get_torch()
    local ap, bp = p.df:div(2), 0.5
    local aq, bq = q.df:div(2), 0.5
    return ap:sub(aq):mul(torch.special.psi(ap))
      :sub(torch.lgamma(ap)):add(torch.lgamma(aq))
      :add(ap:mul(bq / bp - 1))
  elseif name == "Geometric" then
    local pprob, qprob = p.probs, q.probs
    return pprob:div(qprob):log()
      :add(pprob:neg():add(1):div(pprob)
        :mul(pprob:neg():add(1):div(qprob:neg():add(1)):log()))
  elseif name == "LowRankMultivariateNormal" then
    return kl_divergence(p.base, q.base)
  elseif name == "Dirichlet" then
    local torch = get_torch()
    local ap, aq = p.concentration, q.concentration
    local total_p, total_q = ap:sum(), aq:sum()
    local log_beta = function(alpha, total)
      return torch.lgamma(total):sub(torch.lgamma(alpha):sum())
    end
    return log_beta(aq, total_q):sub(log_beta(ap, total_p))
      :add(ap:sub(aq):mul(torch.special.psi(ap)
        :sub(torch.special.psi(total_p))):sum())
  elseif name == "Wishart" then
    local torch = get_torch()
    local p_dim = p.scale_matrix:size(1)
    local dfp, dfq = p.df:item(), q.df:item()
    local log_det_p = p.scale_tril:diagonal():log():sum()
    local log_det_q = q.scale_tril:diagonal():log():sum()
    local solved = torch.linalg.solve(q.scale_matrix, p.scale_matrix)
    local trace = solved:mul(torch.eye(p_dim, p_dim,
      { dtype = p.scale_matrix:dtype() })):sum()
    local digamma = 0
    for i = 1, p_dim do
      digamma = digamma + torch.special.psi(torch.tensor(
        (dfp + 1 - i) / 2, { dtype = p.scale_matrix:dtype() })):item()
    end
    return log_det_p:sub(log_det_q):mul(dfq)
      :add(trace:mul(dfp)):sub(dfp * p_dim)
      :sub((dfp - dfq) * digamma):mul(0.5)
  elseif name == "Weibull" then
    local torch = get_torch()
    local euler = 0.5772156649015329
    local kp, lp = p.concentration, p.scale
    local kq, lq = q.concentration, q.scale
    local gamma = torch.lgamma(kq:div(kp):add(1)):exp()
    return kp:div(kq):log():add(lq:div(lp):log())
      :add(lp:div(lq):pow(kq):mul(gamma))
      :add(kp:sub(kq):mul(lp:log():sub(euler / kp))):sub(1)
  elseif name == "Pareto" then
    local ap, mp = p.alpha, p.scale
    local aq, mq = q.alpha, q.scale
    return ap:div(aq):log():sub(aq:mul(mq:log()))
      :add(aq:mul(mp:log())):sub(1):add(aq:div(ap))
  elseif name == "Rademacher" then
    local torch = get_torch()
    return torch.tensor(0, { dtype = torch.float64 })
  elseif name == "ContinuousBernoulli" then
    local eps = 1e-12
    local function log_normalizer(prob)
      return scalar_map(prob, function(value)
        local shifted = 1 - 2 * value
        if math.abs(shifted) < 1e-6 then return math.log(2) end
        return math.log(math.log((1 + shifted) / (1 - shifted)) / shifted)
      end)
    end
    local pp = p.probs:clamp(eps, 1 - eps)
    local qp = q.probs:clamp(eps, 1 - eps)
    return log_normalizer(p.probs):sub(log_normalizer(q.probs))
      :add(pp:mul(pp:div(qp):log()))
      :add(pp:neg():add(1):mul(pp:neg():add(1):div(qp:neg():add(1)):log()))
  elseif name == "Binomial" then
    local torch = get_torch()
    if not p.total_count:allclose(q.total_count) then
      error("kl_divergence requires equal Binomial total_count", 3)
    end
    local eps = 1e-12
    local pp = p.probs:clamp(eps, 1 - eps)
    local qp = q.probs:clamp(eps, 1 - eps)
    local bernoulli = pp:mul(pp:div(qp):log())
      :add(pp:neg():add(1):mul(pp:neg():add(1):div(qp:neg():add(1)):log()))
    return p.total_count:to(pp:dtype()):mul(bernoulli)
  elseif name == "Multinomial" then
    if not p.total_count:allclose(q.total_count) then
      error("kl_divergence requires equal Multinomial total_count", 3)
    end
    local eps = 1e-12
    local pprob = p.probs:div(p.probs:sum(p.probs:dim(), true))
    local qprob = q.probs:div(q.probs:sum(q.probs:dim(), true))
    local terms = pprob:mul(pprob:clamp_min(eps):div(qprob:clamp_min(eps)):log())
    return terms:sum(p.probs:dim()):mul(p.total_count:to(pprob:dtype()))
  elseif name == "OneHotCategorical" then
    local eps = 1e-12
    local pprob = p.probs:div(p.probs:sum(p.probs:dim(), true))
    local qprob = q.probs:div(q.probs:sum(q.probs:dim(), true))
    local terms = pprob:mul(pprob:clamp_min(eps):div(qprob:clamp_min(eps)):log())
    return terms:sum(p.probs:dim())
  elseif name == "Gumbel" then
    local torch = get_torch()
    local euler = 0.5772156649015329
    local ratio = p.scale:div(q.scale)
    local delta = p.loc:sub(q.loc):div(q.scale)
    return q.scale:div(p.scale):log():add(delta)
      :add(ratio:sub(1):mul(euler))
      :add(delta:neg():exp():mul(torch.lgamma(ratio:add(1)):exp()))
      :sub(1)
  elseif name == "Uniform" then
    local torch = get_torch()
    local log_ratio = q.high:sub(q.low):div(p.high:sub(p.low)):log()
    local inside = p.low:ge(q.low):mul(p.high:le(q.high))
    return torch.where(inside:gt(0), log_ratio,
      torch.full_like(log_ratio, math.huge))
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
      reinterpreted_batch_ndims < 0 or reinterpreted_batch_ndims % 1 ~= 0 then
    error("Independent reinterpreted_batch_ndims must be non-negative", 3)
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
  return torch.rand(target, { dtype = self.rate:dtype() })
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

function Exponential:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Exponential quantile")
  if value:lt(0):any():item() or value:ge(1):any():item() then
    error("Exponential icdf expects quantiles in [0, 1)", 3)
  end
  return value:neg():add(1):log():neg():div(self.rate)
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
  local rate = sample_shape_tensor(self.rate, shape)
  local flat = rate:flatten()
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
  return torch.tensor(values, { dtype = rate:dtype() }):reshape(rate:sizes())
end

function Poisson:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Poisson value")
  return value:mul(self.rate:log()):sub(self.rate)
    :sub(torch.lgamma(value:add(1)))
end

function Poisson:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Poisson value")
  local k = value:floor():clamp_min(0):add(1)
  local upper = torch.special.gammaincc(k, self.rate)
  return torch.where(value:lt(0), torch.zeros_like(upper), upper)
end

function Poisson:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Poisson quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Poisson icdf expects quantiles in [0, 1]", 3)
  end
  local rate = self.rate:item()
  return scalar_map(value, function(q)
    return invert_integer_cdf(function(k)
      local torch2 = get_torch()
      return torch2.special.gammaincc(
        torch2.tensor(k + 1, { dtype = torch2.float64 }),
        torch2.tensor(rate, { dtype = torch2.float64 })):item()
    end, q)
  end)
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
  local first = torch.rand(target, { dtype = self.loc:dtype() })
    :clamp_min(1e-20)
  local second = torch.rand(target, { dtype = self.loc:dtype() })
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

function Laplace:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Laplace quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Laplace icdf expects quantiles in [0, 1]", 3)
  end
  local lower = self.loc:add(self.scale:mul(value:mul(2):log()))
  local upper = self.loc:sub(self.scale:mul(value:neg():add(1)
    :mul(2):log()))
  return torch.where(value:lt(0.5), lower, upper)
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
  local uniform = torch.rand(target, { dtype = self.loc:dtype() })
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

function Cauchy:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Cauchy quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Cauchy icdf expects quantiles in [0, 1]", 3)
  end
  return value:sub(0.5):mul(math.pi):tan():mul(self.scale):add(self.loc)
end

function Cauchy:entropy()
  return self.scale:mul(4 * math.pi):log()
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
  local uniform = torch.rand(target, { dtype = self.probs:dtype() })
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

function Geometric:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Geometric quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Geometric icdf expects quantiles in [0, 1]", 3)
  end
  local one_minus = self.probs:neg():add(1)
  local ratio = value:neg():add(1):log():div(one_minus:log())
  return ratio:ceil():clamp_min(0)
end

function Geometric:mean() return self.probs:neg():add(1):div(self.probs) end
function Geometric:variance()
  return self.probs:neg():add(1):div(self.probs:pow(2))
end

function Geometric:stddev()
  return self:variance():sqrt()
end

local function distribution_sample_shape(shape, base_sizes)
  local target = normalize_shape_argument(shape)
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
  return torch.randn(target, { dtype = self.loc:dtype() })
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

function LogNormal:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "LogNormal quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("LogNormal icdf expects quantiles in [0, 1]", 3)
  end
  local z = torch.special.erfinv(value:mul(2):sub(1))
    :mul(self.scale:mul(math.sqrt(2)))
  return z:add(self.loc):exp()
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
  return torch.randn(target, { dtype = self.scale:dtype() })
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

function HalfNormal:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfNormal quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("HalfNormal icdf expects quantiles in [0, 1]", 3)
  end
  return torch.special.erfinv(value):mul(self.scale:mul(math.sqrt(2)))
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
  local uniform = torch.rand(target, { dtype = self.scale:dtype() })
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

function Weibull:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Weibull quantile")
  if value:lt(0):any():item() or value:ge(1):any():item() then
    error("Weibull icdf expects quantiles in [0, 1)", 3)
  end
  return value:neg():add(1):log():neg()
    :pow(self.concentration:reciprocal()):mul(self.scale)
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
  local uniform = torch.rand(target, { dtype = self.loc:dtype() })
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

function Gumbel:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Gumbel quantile")
  if value:le(0):any():item() or value:ge(1):any():item() then
    error("Gumbel icdf expects quantiles in (0, 1)", 3)
  end
  return value:log():neg():log():neg():mul(self.scale):add(self.loc)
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
  local uniform = torch.rand(target, { dtype = self.scale:dtype() })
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

function Pareto:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Pareto quantile")
  if value:lt(0):any():item() or value:ge(1):any():item() then
    error("Pareto icdf expects quantiles in [0, 1)", 3)
  end
  return self.scale:div(value:neg():add(1)
    :pow(self.alpha:reciprocal()))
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

local function sample_gamma(concentration, rate)
  local torch = get_torch()
  local alpha = concentration
  local boosted = alpha:lt(1)
  local shape = torch.where(boosted, alpha:add(1), alpha)
  local d = shape:sub(1 / 3)
  local c = d:mul(9):sqrt():reciprocal()
  local sample = torch.zeros_like(shape)
  local active = torch.ones_like(shape, { dtype = torch.bool })
  for _ = 1, 1000 do
    local normal = torch.randn_like(shape)
    local v = normal:mul(c):add(1):pow(3)
    local uniform = torch.rand_like(shape):clamp_min(1e-20)
    local log_accept = normal:pow(2):mul(0.5):add(d)
      :sub(d:mul(v)):add(d:mul(v:clamp_min(1e-20):log()))
    local accept = v:gt(0):logical_and(uniform:log():lt(log_accept))
    local first = active:logical_and(accept)
    sample = torch.where(first, d:mul(v), sample)
    active = active:logical_and(torch.logical_not(accept))
    if not active:any():item() then break end
  end
  local boost = torch.ones_like(shape)
  local small = torch.where(boosted, torch.rand_like(shape):clamp_min(1e-20)
    :pow(alpha:reciprocal()), boost)
  sample = sample:mul(small)
  return sample:div(rate)
end

local Gamma = {}
Gamma.__index = Gamma
Gamma.__name = "Gamma"

function Gamma.new(concentration, rate)
  local torch = get_torch()
  concentration = as_tensor(concentration, "Gamma concentration")
  rate = as_tensor(rate, "Gamma rate")
  if concentration:min():item() <= 0 or rate:min():item() <= 0 then
    error("Gamma concentration and rate must be positive", 3)
  end
  return setmetatable({ concentration = concentration, rate = rate }, Gamma)
end

function Gamma:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.concentration:sizes())
  local concentration = self.concentration
  local rate = self.rate
  if #target ~= #self.concentration:sizes() then
    local sizes = self.concentration:sizes()
    local dimensions = {}
    for i = 1, #target do dimensions[i] = 1 end
    for i = 1, #sizes do dimensions[#dimensions + 1] = sizes[i] end
    concentration = concentration:reshape(dimensions)
    rate = rate:reshape(dimensions)
    concentration = concentration:expand(unpack(target))
    rate = rate:expand(unpack(target))
  end
  return sample_gamma(concentration, rate)
end

function Gamma:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Gamma value")
  return self.concentration:mul(self.rate:log())
    :sub(torch.lgamma(self.concentration))
    :add(self.concentration:sub(1):mul(value:log()))
    :sub(self.rate:mul(value))
end

function Gamma:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Gamma value")
  return torch.special.gammainc(self.concentration, self.rate:mul(value))
end

function Gamma:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Gamma quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Gamma icdf expects quantiles in [0, 1]", 3)
  end
  local a, rate = self.concentration:item(), self.rate:item()
  return scalar_map(value, function(q)
    return invert_positive_cdf(function(x)
      return regularized_gamma(a, rate * x)
    end, q)
  end)
end

function Gamma:mean() return self.concentration:div(self.rate) end
function Gamma:variance() return self.concentration:div(self.rate:pow(2)) end
function Gamma:stddev()
  return self:variance():sqrt()
end

function Gamma:entropy()
  local torch = get_torch()
  return self.concentration:sub(self.rate:log())
    :add(torch.lgamma(self.concentration))
    :add(self.concentration:neg():add(1):mul(torch.special.psi(
      self.concentration)))
end

local Beta = {}
Beta.__index = Beta
Beta.__name = "Beta"

function Beta.new(concentration1, concentration0)
  local torch = get_torch()
  concentration1 = as_tensor(concentration1, "Beta concentration1")
  concentration0 = as_tensor(concentration0, "Beta concentration0")
  if concentration1:min():item() <= 0 or
      concentration0:min():item() <= 0 then
    error("Beta concentrations must be positive", 3)
  end
  return setmetatable({
    concentration1 = concentration1,
    concentration0 = concentration0,
  }, Beta)
end

function Beta:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.concentration1:sizes())
  local first = Gamma.new(self.concentration1:expand(unpack(target)),
    torch.ones_like(self.concentration1):expand(unpack(target))):sample()
  local second = Gamma.new(self.concentration0:expand(unpack(target)),
    torch.ones_like(self.concentration0):expand(unpack(target))):sample()
  return first:div(first:add(second))
end

function Beta:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Beta value")
  local log_beta = torch.lgamma(self.concentration1)
    :add(torch.lgamma(self.concentration0))
    :sub(torch.lgamma(self.concentration1:add(self.concentration0)))
  return self.concentration1:sub(1):mul(value:log())
    :add(self.concentration0:sub(1):mul(value:neg():add(1):log()))
    :sub(log_beta)
end

function Beta:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Beta value")
  local a, b = self.concentration1:item(), self.concentration0:item()
  return scalar_map(value, function(x) return regularized_beta(x, a, b) end)
end

function Beta:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Beta quantile")
  local a, b = self.concentration1:item(), self.concentration0:item()
  return scalar_map(value, function(q)
    return invert_cdf(function(x) return regularized_beta(x, a, b) end,
      q, 0, 1)
  end)
end

function Beta:mean()
  return self.concentration1:div(self.concentration1:add(self.concentration0))
end

function Beta:variance()
  local total = self.concentration1:add(self.concentration0)
  return self.concentration1:mul(self.concentration0)
    :div(total:pow(2):mul(total:add(1)))
end

function Beta:stddev()
  return self:variance():sqrt()
end

function Beta:entropy()
  local torch = get_torch()
  local total = self.concentration1:add(self.concentration0)
  local log_beta = torch.lgamma(self.concentration1)
    :add(torch.lgamma(self.concentration0)):sub(torch.lgamma(total))
  return log_beta
    :sub(self.concentration1:sub(1):mul(torch.special.psi(
      self.concentration1)))
    :sub(self.concentration0:sub(1):mul(torch.special.psi(
      self.concentration0)))
    :add(total:sub(2):mul(torch.special.psi(total)))
end

local Chi2 = {}
Chi2.__index = Chi2
Chi2.__name = "Chi2"

function Chi2.new(df)
  local torch = get_torch()
  df = as_tensor(df, "Chi2 df")
  if df:min():item() <= 0 then
    error("Chi2 df must be positive", 3)
  end
  return setmetatable({ df = df }, Chi2)
end

function Chi2:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.df:sizes())
  return sample_gamma(self.df:div(2):expand(unpack(target)),
    torch.full_like(self.df:expand(unpack(target)), 0.5))
end

function Chi2:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Chi2 value")
  local half = self.df:div(2)
  return half:sub(1):mul(value:log()):sub(value:div(2))
    :sub(torch.lgamma(half)):sub(half:mul(math.log(2)))
end

function Chi2:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Chi2 value")
  return torch.special.gammainc(self.df:div(2), value:div(2))
end

function Chi2:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Chi2 quantile")
  local df = self.df:item()
  return scalar_map(value, function(q)
    return invert_positive_cdf(function(x)
      return regularized_gamma(df / 2, x / 2)
    end, q)
  end)
end

function Chi2:mean() return self.df end
function Chi2:variance() return self.df:mul(2) end
function Chi2:stddev()
  return self:variance():sqrt()
end

function Chi2:entropy()
  local torch = get_torch()
  local half = self.df:div(2)
  return half:add(math.log(2)):add(torch.lgamma(half))
    :add(half:neg():add(1):mul(torch.special.psi(half)))
end

local StudentT = {}
StudentT.__index = StudentT
StudentT.__name = "StudentT"

function StudentT.new(df)
  local torch = get_torch()
  df = as_tensor(df, "StudentT df")
  if df:min():item() <= 0 then
    error("StudentT df must be positive", 3)
  end
  return setmetatable({ df = df }, StudentT)
end

function StudentT:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.df:sizes())
  local df = self.df:expand(unpack(target))
  local normal = torch.randn(target, { dtype = self.df:dtype() })
  local chi2 = sample_gamma(df:div(2), torch.full_like(df, 0.5))
  return normal:div(chi2:div(df):sqrt())
end

function StudentT:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "StudentT value")
  local df = self.df
  return torch.lgamma(df:add(1):div(2)):sub(torch.lgamma(df:div(2)))
    :sub(df:mul(math.pi):log():mul(0.5))
    :sub(df:add(1):div(2):mul(value:pow(2):div(df):add(1):log()))
end

function StudentT:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "StudentT value")
  local df = self.df:item()
  return scalar_map(value, function(x)
    if x == 0 then return 0.5 end
    local ratio = df / (df + x * x)
    local tail = 0.5 * regularized_beta(ratio, df / 2, 0.5)
    return x > 0 and 1 - tail or tail
  end)
end

function StudentT:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "StudentT quantile")
  local df = self.df:item()
  return scalar_map(value, function(q)
    return invert_cdf(function(x)
      if x == 0 then return 0.5 end
      local ratio = df / (df + x * x)
      local tail = 0.5 * regularized_beta(ratio, df / 2, 0.5)
      return x > 0 and 1 - tail or tail
    end, q, -100, 100)
  end)
end

function StudentT:mean()
  local torch = get_torch()
  return torch.where(self.df:gt(1), torch.zeros_like(self.df),
    self.df:mul(0 / 0))
end

function StudentT:variance()
  local torch = get_torch()
  local normal = self.df:div(self.df:sub(2))
  local tail = torch.where(self.df:gt(2), normal,
    torch.full_like(self.df, math.huge))
  return torch.where(self.df:gt(1), tail, self.df:mul(0 / 0))
end

local FisherSnedecor = {}
FisherSnedecor.__index = FisherSnedecor
FisherSnedecor.__name = "FisherSnedecor"

function FisherSnedecor.new(df1, df2)
  local torch = get_torch()
  df1 = as_tensor(df1, "FisherSnedecor df1")
  df2 = as_tensor(df2, "FisherSnedecor df2")
  if df1:min():item() <= 0 or df2:min():item() <= 0 then
    error("FisherSnedecor degrees of freedom must be positive", 3)
  end
  return setmetatable({ df1 = df1, df2 = df2 }, FisherSnedecor)
end

function FisherSnedecor:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.df1:sizes())
  local first = sample_gamma(self.df1:div(2):expand(unpack(target)),
    torch.full_like(self.df1:expand(unpack(target)), 0.5))
    :div(self.df1:expand(unpack(target)):div(2))
  local second = sample_gamma(self.df2:div(2):expand(unpack(target)),
    torch.full_like(self.df2:expand(unpack(target)), 0.5))
    :div(self.df2:expand(unpack(target)):div(2))
  return first:div(second)
end

function FisherSnedecor:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "FisherSnedecor value")
  local d1, d2 = self.df1, self.df2
  local log_beta = torch.lgamma(d1:div(2)):add(torch.lgamma(d2:div(2)))
    :sub(torch.lgamma(d1:add(d2):div(2)))
  return d1:mul(d1:mul(value):log()):mul(0.5)
    :add(d2:mul(d2:log()):mul(0.5))
    :sub(d1:add(d2):div(2):mul(d1:mul(value):add(d2):log()))
    :sub(value:log()):sub(log_beta)
end

function FisherSnedecor:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "FisherSnedecor value")
  local d1, d2 = self.df1:item(), self.df2:item()
  return scalar_map(value, function(x)
    if x <= 0 then return 0 end
    local ratio = d1 * x / (d1 * x + d2)
    return regularized_beta(ratio, d1 / 2, d2 / 2)
  end)
end

function FisherSnedecor:mean()
  local torch = get_torch()
  return torch.where(self.df2:gt(2), self.df2:div(self.df2:sub(2)),
    self.df2:mul(0 / 0))
end

function FisherSnedecor:variance()
  local torch = get_torch()
  local d1, d2 = self.df1, self.df2
  local value = d2:pow(2):mul(d1:add(d2):sub(2):mul(2))
    :div(d1:mul(d2:sub(2):pow(2)):mul(d2:sub(4)))
  return torch.where(d2:gt(4), value, torch.full_like(d2, math.huge))
end

local Binomial = {}
Binomial.__index = Binomial
Binomial.__name = "Binomial"

function Binomial.new(total_count, probs)
  local torch = get_torch()
  total_count = as_tensor(total_count, "Binomial total_count")
  probs = as_tensor(probs, "Binomial probs")
  if total_count:min():item() < 0 or total_count:min():item() % 1 ~= 0 then
    error("Binomial total_count must be a non-negative integer", 3)
  end
  if probs:min():item() < 0 or probs:max():item() > 1 then
    error("Binomial probs must be in [0, 1]", 3)
  end
  return setmetatable({ total_count = total_count, probs = probs }, Binomial)
end

function Binomial:sample(shape)
  local torch = get_torch()
  local probs = sample_shape_tensor(self.probs, shape)
  local total_count = sample_shape_tensor(self.total_count, shape)
  local counts = torch.zeros_like(probs)
  local trials = total_count:max():item()
  for i = 1, trials do
    local active = total_count:ge(i)
    local draws = torch.rand_like(probs):lt(probs)
      :to(probs:dtype())
    counts = counts:add(torch.where(active, draws,
      torch.zeros_like(draws)))
  end
  return counts
end

function Binomial:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Binomial value")
  local n = self.total_count
  local p = self.probs
  local combinations = torch.lgamma(n:add(1)):sub(torch.lgamma(value:add(1)))
    :sub(torch.lgamma(n:sub(value):add(1)))
  local logs = value:mul(p:log())
    :add(n:sub(value):mul(p:neg():add(1):log()))
  return combinations:add(logs)
end

function Binomial:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Binomial value")
  local n, p = self.total_count:item(), self.probs:item()
  return scalar_map(value, function(k)
    if k < 0 then return 0 end
    if k >= n then return 1 end
    return regularized_beta(1 - p, n - k, k + 1)
  end)
end

function Binomial:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Binomial quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Binomial icdf expects quantiles in [0, 1]", 3)
  end
  local n, p = self.total_count:item(), self.probs:item()
  return scalar_map(value, function(q)
    return invert_integer_cdf(function(k)
      if k < 0 then return 0 end
      if k >= n then return 1 end
      return regularized_beta(1 - p, n - k, k + 1)
    end, q)
  end)
end

function Binomial:mean() return self.total_count:mul(self.probs) end
function Binomial:variance()
  return self.total_count:mul(self.probs)
    :mul(self.probs:neg():add(1))
end

function Binomial:stddev()
  return self:variance():sqrt()
end

local NegativeBinomial = {}
NegativeBinomial.__index = NegativeBinomial
NegativeBinomial.__name = "NegativeBinomial"

function NegativeBinomial.new(total_count, probs)
  local torch = get_torch()
  total_count = as_tensor(total_count, "NegativeBinomial total_count")
  probs = as_tensor(probs, "NegativeBinomial probs")
  if total_count:min():item() <= 0 then
    error("NegativeBinomial total_count must be positive", 3)
  end
  if probs:min():item() <= 0 or probs:max():item() >= 1 then
    error("NegativeBinomial probs must be in (0, 1)", 3)
  end
  return setmetatable({ total_count = total_count, probs = probs },
    NegativeBinomial)
end

function NegativeBinomial:sample(shape)
  local torch = get_torch()
  local total_count = sample_shape_tensor(self.total_count, shape)
  local probs = sample_shape_tensor(self.probs, shape)
  local rate = probs:div(probs:neg():add(1))
  local gamma = sample_gamma(total_count, rate)
  return Poisson.new(gamma):sample()
end

function NegativeBinomial:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "NegativeBinomial value")
  local n = self.total_count
  local p = self.probs
  local coefficient = torch.lgamma(value:add(n)):sub(torch.lgamma(value:add(1)))
    :sub(torch.lgamma(n))
  return coefficient:add(value:mul(p:neg():add(1):log()))
    :add(n:mul(p:log()))
end

function NegativeBinomial:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "NegativeBinomial value")
  local n, p = self.total_count:item(), self.probs:item()
  return scalar_map(value, function(k)
    if k < 0 then return 0 end
    return regularized_beta(p, n, k + 1)
  end)
end

function NegativeBinomial:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "NegativeBinomial quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("NegativeBinomial icdf expects quantiles in [0, 1]", 3)
  end
  local n, p = self.total_count:item(), self.probs:item()
  return scalar_map(value, function(q)
    return invert_integer_cdf(function(k)
      if k < 0 then return 0 end
      return regularized_beta(p, n, k + 1)
    end, q)
  end)
end

function NegativeBinomial:mean()
  return self.total_count:mul(self.probs:neg():add(1))
    :div(self.probs)
end

function NegativeBinomial:variance()
  return self.total_count:mul(self.probs:neg():add(1))
    :div(self.probs:pow(2))
end

function NegativeBinomial:stddev()
  return self:variance():sqrt()
end

local Dirichlet = {}
Dirichlet.__index = Dirichlet
Dirichlet.__name = "Dirichlet"

function Dirichlet.new(concentration)
  local torch = get_torch()
  concentration = as_tensor(concentration, "Dirichlet concentration")
  if concentration:dim() < 1 then
    error("Dirichlet concentration must have at least one dimension", 3)
  end
  if concentration:min():item() <= 0 then
    error("Dirichlet concentration must be positive", 3)
  end
  return setmetatable({ concentration = concentration }, Dirichlet)
end

function Dirichlet:sample(shape)
  local torch = get_torch()
  local concentration = sample_shape_tensor(self.concentration, shape)
  local gamma = sample_gamma(concentration,
    torch.ones_like(concentration))
  return gamma:div(gamma:sum(gamma:dim(), true))
end

function Dirichlet:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Dirichlet value")
  local alpha = self.concentration
  local dim = alpha:dim()
  local total = alpha:sum(dim, true)
  local log_beta = torch.lgamma(total):sub(
    torch.lgamma(alpha):sum(dim, true))
  return log_beta:add(alpha:sub(1):mul(value:log()):sum(dim, true))
    :squeeze(dim)
end

function Dirichlet:mean()
  local alpha = self.concentration
  return alpha:div(alpha:sum(alpha:dim(), true))
end

function Dirichlet:variance()
  local alpha = self.concentration
  local total = alpha:sum(alpha:dim(), true)
  return alpha:mul(total:sub(alpha))
    :div(total:pow(2):mul(total:add(1)))
end

function Dirichlet:covariance()
  local torch = get_torch()
  local alpha = self.concentration
  if alpha:dim() ~= 1 then
    error("Dirichlet covariance supports 1-D concentration", 3)
  end
  local count = alpha:numel()
  local total = alpha:sum()
  local result = torch.zeros(count, count, { dtype = alpha:dtype() })
  local denominator = total:pow(2):mul(total:add(1))
  for i = 1, count do
    for j = 1, count do
      local value = -alpha:get(i) * alpha:get(j)
      if i == j then value = value + alpha:get(i) * total:item() end
      result:set(i, j, value / denominator:item())
    end
  end
  return result
end

function Dirichlet:entropy()
  local torch = get_torch()
  local alpha = self.concentration
  local dim = alpha:dim()
  local count = alpha:size(dim)
  local total = alpha:sum(dim, true)
  local log_beta = torch.lgamma(total):sub(
    torch.lgamma(alpha):sum(dim, true))
  return log_beta:add(total:sub(count):mul(torch.special.psi(total)))
    :sub(alpha:sub(1):mul(torch.special.psi(alpha)):sum(dim, true))
    :squeeze(dim)
end

local OneHotCategorical = {}
OneHotCategorical.__index = OneHotCategorical
OneHotCategorical.__name = "OneHotCategorical"

function OneHotCategorical.new(probs)
  local categorical = Categorical.new(probs)
  return setmetatable({ categorical = categorical, probs = categorical.probs },
    OneHotCategorical)
end

function OneHotCategorical:sample(shape)
  local torch = get_torch()
  local index = self.categorical:sample(shape)
  local target = {}
  for _, size in ipairs(index:sizes()) do target[#target + 1] = size end
  local classes = self.probs:size(self.probs:dim())
  target[#target + 1] = classes
  local output = torch.zeros(target, { dtype = self.probs:dtype() })
  local flat = index:reshape(index:numel())
  local rows = output:reshape(index:numel(), classes)
  for i = 1, flat:numel() do
    rows:set(i, flat:get(i), 1)
  end
  return output
end

function OneHotCategorical:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "OneHotCategorical value")
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  return value:mul(probs:log()):sum(self.probs:dim())
end

function OneHotCategorical:mean()
  return self.probs:div(self.probs:sum(self.probs:dim(), true))
end

function OneHotCategorical:variance()
  local mean = self:mean()
  return mean:mul(mean:neg():add(1))
end

local OneHotCategoricalStraightThrough = setmetatable({}, {
  __index = OneHotCategorical,
})
OneHotCategoricalStraightThrough.__index = OneHotCategoricalStraightThrough
OneHotCategoricalStraightThrough.__name = "OneHotCategoricalStraightThrough"

function OneHotCategoricalStraightThrough.new(probs)
  return setmetatable(OneHotCategorical.new(probs),
    OneHotCategoricalStraightThrough)
end

local ContinuousBernoulli = {}
ContinuousBernoulli.__index = ContinuousBernoulli
ContinuousBernoulli.__name = "ContinuousBernoulli"

function ContinuousBernoulli.new(probs)
  local torch = get_torch()
  probs = as_tensor(probs, "ContinuousBernoulli probs")
  if probs:min():item() <= 0 or probs:max():item() >= 1 then
    error("ContinuousBernoulli probs must be in (0, 1)", 3)
  end
  return setmetatable({ probs = probs }, ContinuousBernoulli)
end

function ContinuousBernoulli:_log_norm()
  local torch = get_torch()
  local shifted = self.probs:mul(2):neg():add(1)
  local ratio = shifted:add(1):div(shifted:neg():add(1))
  local atanh = ratio:log():mul(0.5)
  local limit = atanh:mul(2):div(shifted:clamp_min(1e-12)):log()
  return torch.where(shifted:abs():lt(1e-6),
    torch.full_like(self.probs, math.log(2)), limit)
end

function ContinuousBernoulli:sample(shape)
  local torch = get_torch()
  local probs = sample_shape_tensor(self.probs, shape)
  return torch.rand_like(probs)
end

function ContinuousBernoulli:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "ContinuousBernoulli value")
  local logs = value:mul(self.probs:log())
    :add(value:neg():add(1):mul(self.probs:neg():add(1):log()))
  return logs:add(self:_log_norm())
end

local function continuous_bernoulli_cdf_scalar(prob, x)
  if x <= 0 then return 0 end
  if x >= 1 then return 1 end
  local shifted = 1 - 2 * prob
  local constant
  if math.abs(shifted) < 1e-6 then
    constant = 2
  else
    constant = 2 * (0.5 * math.log((1 + shifted) / (1 - shifted))) / shifted
  end
  return constant * (prob ^ x - 1) / math.log(prob)
end

function ContinuousBernoulli:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "ContinuousBernoulli value")
  local prob = self.probs:item()
  return scalar_map(value, function(x)
    return continuous_bernoulli_cdf_scalar(prob, x)
  end)
end

function ContinuousBernoulli:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "ContinuousBernoulli quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("ContinuousBernoulli icdf expects quantiles in [0, 1]", 3)
  end
  local prob = self.probs:item()
  return scalar_map(value, function(q)
    return invert_cdf(function(x)
      return continuous_bernoulli_cdf_scalar(prob, x)
    end, q, 0, 1)
  end)
end

function ContinuousBernoulli:entropy()
  local torch = get_torch()
  return scalar_map(self.probs, function(prob)
    local shifted = 1 - 2 * prob
    local log_constant
    if math.abs(shifted) < 1e-6 then
      log_constant = math.log(2)
    else
      local constant = math.log((1 + shifted) / (1 - shifted)) / shifted
      log_constant = math.log(constant)
    end
    return -log_constant - math.log(prob) * prob
  end)
end

function ContinuousBernoulli:mean() return self.probs end
function ContinuousBernoulli:variance()
  return self.probs:mul(self.probs:neg():add(1))
end

local Kumaraswamy = {}
Kumaraswamy.__index = Kumaraswamy
Kumaraswamy.__name = "Kumaraswamy"

function Kumaraswamy.new(concentration1, concentration0)
  local torch = get_torch()
  concentration1 = as_tensor(concentration1, "Kumaraswamy concentration1")
  concentration0 = as_tensor(concentration0, "Kumaraswamy concentration0")
  if concentration1:min():item() <= 0 or
      concentration0:min():item() <= 0 then
    error("Kumaraswamy concentrations must be positive", 3)
  end
  return setmetatable({
    concentration1 = concentration1,
    concentration0 = concentration0,
  }, Kumaraswamy)
end

function Kumaraswamy:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.concentration1:sizes())
  local uniform = torch.rand(target, {
    dtype = self.concentration1:dtype(),
  }):clamp_min(1e-20)
  local inner = uniform:neg():add(1)
    :pow(self.concentration0:reciprocal()):neg():add(1)
  return inner:pow(self.concentration1:reciprocal())
end

function Kumaraswamy:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Kumaraswamy value")
  local a, b = self.concentration1, self.concentration0
  return a:log():add(b:log()):add(a:sub(1):mul(value:log()))
    :add(b:sub(1):mul(value:pow(a):neg():add(1):log()))
end

function Kumaraswamy:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Kumaraswamy value")
  return value:pow(self.concentration1):neg():add(1)
    :pow(self.concentration0):neg():add(1)
end

function Kumaraswamy:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Kumaraswamy quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Kumaraswamy icdf expects quantiles in [0, 1]", 3)
  end
  local inner = value:neg():add(1)
    :pow(self.concentration0:reciprocal()):neg():add(1)
  return inner:pow(self.concentration1:reciprocal())
end

function Kumaraswamy:mean()
  local torch = get_torch()
  local a, b = self.concentration1, self.concentration0
  local log_beta = torch.lgamma(a:reciprocal():add(1))
    :add(torch.lgamma(b)):sub(torch.lgamma(a:reciprocal():add(1):add(b)))
  return b:mul(log_beta:exp())
end

function Kumaraswamy:variance()
  local torch = get_torch()
  local a, b = self.concentration1, self.concentration0
  local log_second = torch.lgamma(a:reciprocal():mul(2):add(1))
    :add(torch.lgamma(b))
    :sub(torch.lgamma(a:reciprocal():mul(2):add(1):add(b)))
  local second = b:mul(log_second:exp())
  return second:sub(self:mean():pow(2))
end

function Kumaraswamy:entropy()
  local torch = get_torch()
  local a, b = self.concentration1, self.concentration0
  local euler = 0.5772156649015329
  local harmonic = torch.special.psi(b:add(1)):add(euler)
  return b:reciprocal():neg():add(1)
    :add(a:reciprocal():neg():add(1):mul(harmonic))
    :sub(a:mul(b):log())
end

local HalfCauchy = {}
HalfCauchy.__index = HalfCauchy
HalfCauchy.__name = "HalfCauchy"

function HalfCauchy.new(scale)
  local torch = get_torch()
  scale = as_tensor(scale, "HalfCauchy scale")
  if scale:min():item() <= 0 then
    error("HalfCauchy scale must be positive", 3)
  end
  return setmetatable({ scale = scale }, HalfCauchy)
end

function HalfCauchy:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.scale:sizes())
  local uniform = torch.rand(target, { dtype = self.scale:dtype() })
    :sub(0.5):mul(math.pi)
  return self.scale:mul(uniform:tan()):abs()
end

function HalfCauchy:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfCauchy value")
  local z = value:div(self.scale)
  return z:pow(2):add(1):log():neg():add(math.log(2))
    :sub(self.scale:mul(math.pi):log())
end

function HalfCauchy:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfCauchy value")
  return value:div(self.scale):atan():mul(2 / math.pi)
end

function HalfCauchy:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "HalfCauchy quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("HalfCauchy icdf expects quantiles in [0, 1]", 3)
  end
  return value:mul(math.pi / 2):tan():mul(self.scale)
end

function HalfCauchy:mean()
  return self.scale:mul(math.huge)
end
function HalfCauchy:variance()
  return self.scale:mul(math.huge)
end
function HalfCauchy:entropy()
  return self.scale:mul(2 * math.pi):log():sub(1)
end

local Multinomial = {}
Multinomial.__index = Multinomial
Multinomial.__name = "Multinomial"

function Multinomial.new(total_count, probs)
  local torch = get_torch()
  total_count = as_tensor(total_count, "Multinomial total_count")
  probs = as_tensor(probs, "Multinomial probs")
  if total_count:min():item() < 0 or total_count:min():item() % 1 ~= 0 then
    error("Multinomial total_count must be a non-negative integer", 3)
  end
  if probs:min():item() < 0 then
    error("Multinomial probs must be non-negative", 3)
  end
  return setmetatable({ total_count = total_count, probs = probs },
    Multinomial)
end

function Multinomial:sample(shape)
  local torch = get_torch()
  local target_shape = nil
  if shape ~= nil then
    target_shape = type(shape) == "number" and { shape } or shape
    if type(target_shape) ~= "table" then
      error("Multinomial sample shape must be a number or table", 3)
    end
  end
  local probs = sample_shape_tensor(self.probs, shape)
  local total_count = sample_shape_tensor(self.total_count, shape)
  local tail = probs:size(probs:dim())
  local rows_count = probs:numel() / tail
  if probs:dim() == 1 then
    probs = probs:reshape(1, tail)
  elseif probs:dim() > 2 or (target_shape ~= nil and probs:dim() == 2) then
    probs = probs:reshape(rows_count, tail)
  end
  local totals = total_count:flatten()
  local rows = {}
  for row = 1, probs:size(1) do
    local counts = torch.zeros(probs:size(2), { dtype = probs:dtype() })
    local categorical = Categorical.new(probs:select(1, row))
    for _ = 1, totals:get(row) do
      local index = categorical:sample():item()
      counts:set(index, counts:get(index) + 1)
    end
    rows[row] = counts:reshape(1, probs:size(2))
  end
  local result = torch.cat(rows, 1)
  if target_shape ~= nil then
    local sizes = {}
    for i = 1, #target_shape do sizes[i] = target_shape[i] end
    sizes[#sizes + 1] = tail
    return result:reshape(sizes)
  end
  return result
end

function Multinomial:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Multinomial value")
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local coefficient = torch.lgamma(self.total_count:add(1))
    :sub(torch.lgamma(value:add(1)):sum(value:dim()))
  return coefficient:add(value:mul(probs:log()):sum(value:dim()))
end

function Multinomial:mean() return self.probs:mul(self.total_count) end

function Multinomial:covariance()
  local torch = get_torch()
  if self.probs:dim() ~= 1 then
    error("Multinomial covariance expects 1-D probabilities", 3)
  end
  local count = self.probs:numel()
  local total = self.total_count:item()
  local result = torch.zeros(count, count, { dtype = self.probs:dtype() })
  for i = 1, count do
    for j = 1, count do
      local value = -self.probs:get(i) * self.probs:get(j)
      if i == j then value = value + self.probs:get(i) end
      result:set(i, j, total * value)
    end
  end
  return result
end
function Multinomial:variance()
  return self.probs:mul(self.probs:neg():add(1))
    :mul(self.total_count)
end

local RelaxedBernoulli = {}
RelaxedBernoulli.__index = RelaxedBernoulli
RelaxedBernoulli.__name = "RelaxedBernoulli"

function RelaxedBernoulli.new(temperature, probs)
  local torch = get_torch()
  temperature = as_tensor(temperature, "RelaxedBernoulli temperature")
  probs = as_tensor(probs, "RelaxedBernoulli probs")
  if temperature:min():item() <= 0 then
    error("RelaxedBernoulli temperature must be positive", 3)
  end
  if probs:min():item() <= 0 or probs:max():item() >= 1 then
    error("RelaxedBernoulli probs must be in (0, 1)", 3)
  end
  return setmetatable({ temperature = temperature, probs = probs },
    RelaxedBernoulli)
end

function RelaxedBernoulli:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.probs:sizes())
  local uniform = torch.rand(target, { dtype = self.probs:dtype() })
    :clamp_min(1e-20)
  local logistic = uniform:log():neg():log():neg()
  local logits = self.probs:log():sub(self.probs:neg():add(1):log())
  return logistic:add(logits):div(self.temperature):sigmoid()
end

function RelaxedBernoulli:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "RelaxedBernoulli value")
  local logits = self.probs:log():sub(self.probs:neg():add(1):log())
  local z = value:div(value:neg():add(1)):log():mul(self.temperature)
    :sub(logits)
  local softplus = z:abs():neg():exp():log1p():add(z:clamp_min(0))
  return self.temperature:log():sub(value:log())
    :sub(value:neg():add(1):log()):sub(z):sub(softplus:mul(2))
end

local Rademacher = {}
Rademacher.__index = Rademacher
Rademacher.__name = "Rademacher"

function Rademacher.new(batch_shape)
  local shape = {}
  if batch_shape ~= nil then
    if type(batch_shape) ~= "table" then
      error("Rademacher batch_shape must be a table", 3)
    end
    for i = 1, #batch_shape do
      local size = batch_shape[i]
      if type(size) ~= "number" or size % 1 ~= 0 or size < 0 then
        error("Rademacher batch_shape must contain non-negative integers", 3)
      end
      shape[i] = size
    end
  end
  return setmetatable({ batch_shape_data = shape }, Rademacher)
end

function Rademacher:sample(shape)
  local torch = get_torch()
  local target = {}
  if shape ~= nil then
    if type(shape) == "number" then shape = { shape } end
    if type(shape) ~= "table" then
      error("Rademacher sample shape must be a number or table", 3)
    end
    for i = 1, #shape do target[i] = shape[i] end
  end
  if #target == 0 and #self.batch_shape_data == 0 then
    target = { 1 }
  end
  for i = 1, #self.batch_shape_data do
    target[#target + 1] = self.batch_shape_data[i]
  end
  local uniform = torch.rand(target, { dtype = torch.float32 })
  return torch.where(uniform:lt(0.5), torch.full_like(uniform, -1),
    torch.ones_like(uniform))
end

function Rademacher:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Rademacher:expand expects a shape table", 3)
  end
  return Rademacher.new(batch_shape)
end

function Rademacher:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Rademacher value")
  return torch.full_like(value, -math.log(2))
end

function Rademacher:entropy()
  local torch = get_torch()
  return torch.tensor(math.log(2), { dtype = torch.float32 })
end

function Rademacher:mean()
  local torch = get_torch()
  return torch.zeros(1)
end

function Rademacher:variance()
  local torch = get_torch()
  return torch.ones(1)
end

local VonMises = {}
VonMises.__index = VonMises
VonMises.__name = "VonMises"

function VonMises.new(loc, concentration)
  local torch = get_torch()
  loc = as_tensor(loc, "VonMises loc")
  concentration = as_tensor(concentration, "VonMises concentration")
  if concentration:min():item() <= 0 then
    error("VonMises concentration must be positive", 3)
  end
  return setmetatable({ loc = loc, concentration = concentration }, VonMises)
end

function VonMises:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.loc:sizes())
  local loc = self.loc:expand(unpack(target))
  local kappa = self.concentration:expand(unpack(target))
  local samples = torch.zeros(target, { dtype = self.loc:dtype() })
  local active = torch.ones(target, { dtype = torch.bool })
  for _ = 1, 1000 do
    local u1 = torch.rand(target, { dtype = self.loc:dtype() })
    local u2 = torch.rand(target, { dtype = self.loc:dtype() })
    local u3 = torch.rand(target, { dtype = self.loc:dtype() })
    local z = u2:mul(math.pi):cos()
    local f = kappa:mul(z):add(1):div(kappa:add(z))
    local c = kappa:mul(kappa:add(f))
    local first = u3:lt(c:mul(c:neg():add(2)))
    local second = u3:le(c:mul(c:neg():add(1):exp()))
    local accept = first:logical_or(second)
    local sign = torch.where(u1:lt(0.5), torch.full_like(u1, -1),
      torch.ones_like(u1))
    local candidate = sign:mul(f:clamp(-1, 1):acos()):add(loc)
    local fresh = active:logical_and(accept)
    samples = torch.where(fresh, candidate, samples)
    active = active:logical_and(torch.logical_not(accept))
    if not active:any():item() then break end
  end
  return samples
end

function VonMises:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "VonMises value")
  local i0 = torch.special.modified_bessel_i0(self.concentration)
  return self.concentration:mul(value:sub(self.loc):cos())
    :sub(i0:log()):sub(math.log(2 * math.pi))
end

function VonMises:mean() return self.loc end
function VonMises:variance()
  local torch = get_torch()
  local i0 = torch.special.modified_bessel_i0(self.concentration)
  local i1 = torch.special.modified_bessel_i1(self.concentration)
  local ratio = i1:div(i0)
  return ratio:neg():add(1):sub(ratio:pow(2))
end

local MultivariateNormal = {}
MultivariateNormal.__index = MultivariateNormal
MultivariateNormal.__name = "MultivariateNormal"

function MultivariateNormal.new(loc, covariance_matrix)
  local torch = get_torch()
  loc = as_tensor(loc, "MultivariateNormal loc")
  covariance_matrix = as_tensor(covariance_matrix,
    "MultivariateNormal covariance_matrix")
  if loc:dim() ~= 1 then
    error("MultivariateNormal loc must be 1-D", 3)
  end
  if covariance_matrix:dim() ~= 2 or
      covariance_matrix:size(1) ~= covariance_matrix:size(2) or
      covariance_matrix:size(1) ~= loc:numel() then
    error("MultivariateNormal covariance_matrix must be square and match loc",
      3)
  end
  local cholesky = torch.linalg.cholesky(covariance_matrix)
  return setmetatable({
    loc = loc,
    covariance_matrix = covariance_matrix,
    scale_tril = cholesky,
  }, MultivariateNormal)
end

function MultivariateNormal:sample(shape)
  local torch = get_torch()
  local dim = self.loc:numel()
  if shape == nil then
    local noise = torch.randn(dim, { dtype = self.loc:dtype() })
    return self.scale_tril:mv(noise):add(self.loc)
  end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("MultivariateNormal sample shape must be a number or table", 3)
  end
  local count = 1
  for i = 1, #shape do count = count * shape[i] end
  local samples = {}
  for i = 1, count do
    local noise = torch.randn(dim, { dtype = self.loc:dtype() })
    samples[i] = self.scale_tril:mv(noise):add(self.loc)
  end
  local sizes = {}
  for i = 1, #shape do sizes[i] = shape[i] end
  sizes[#sizes + 1] = dim
  return torch.stack(samples, 1):reshape(sizes)
end

function MultivariateNormal:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "MultivariateNormal value")
  local diff = value:sub(self.loc)
  local solved = torch.linalg.solve(self.covariance_matrix, diff)
  local quadratic = diff:dot(solved):item()
  local log_det = self.scale_tril:diagonal():log():sum():mul(2)
  return log_det:add(self.loc:numel() * math.log(2 * math.pi))
    :add(quadratic):mul(-0.5)
end

function MultivariateNormal:mean() return self.loc end
function MultivariateNormal:covariance() return self.covariance_matrix end
function MultivariateNormal:variance()
  return self.covariance_matrix:diagonal()
end

function MultivariateNormal:entropy()
  local k = self.loc:numel()
  local log_det = self.scale_tril:diagonal():log():sum():mul(2)
  return log_det:add(k * (1 + math.log(2 * math.pi))):mul(0.5)
end

local LowRankMultivariateNormal = {}
LowRankMultivariateNormal.__index = LowRankMultivariateNormal
LowRankMultivariateNormal.__name = "LowRankMultivariateNormal"

function LowRankMultivariateNormal.new(loc, cov_factor, cov_diag)
  local torch = get_torch()
  loc = as_tensor(loc, "LowRankMultivariateNormal loc")
  cov_factor = as_tensor(cov_factor, "LowRankMultivariateNormal cov_factor")
  cov_diag = as_tensor(cov_diag, "LowRankMultivariateNormal cov_diag")
  if loc:dim() ~= 1 or cov_factor:dim() ~= 2 or
      cov_factor:size(1) ~= loc:numel() or
      cov_diag:numel() ~= loc:numel() then
    error("LowRankMultivariateNormal expects matching loc/cov_factor/cov_diag",
      3)
  end
  if cov_diag:min():item() <= 0 then
    error("LowRankMultivariateNormal cov_diag must be positive", 3)
  end
  local covariance = cov_factor:mm(cov_factor:t())
    :add(torch.diag(cov_diag))
  return setmetatable({
    loc = loc,
    cov_factor = cov_factor,
    cov_diag = cov_diag,
    base = MultivariateNormal.new(loc, covariance),
  }, LowRankMultivariateNormal)
end

function LowRankMultivariateNormal:sample(shape)
  local torch = get_torch()
  local dim = self.loc:numel()
  local rank = self.cov_factor:size(2)
  local function sample_one()
    local rank_noise = torch.randn(rank, { dtype = self.loc:dtype() })
    local diagonal_noise = torch.randn(dim, { dtype = self.loc:dtype() })
    return self.cov_factor:mv(rank_noise)
      :add(diagonal_noise:mul(self.cov_diag:sqrt())):add(self.loc)
  end
  if shape == nil then return sample_one() end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("LowRankMultivariateNormal sample shape must be a number or table",
      3)
  end
  local count = 1
  for i = 1, #shape do count = count * shape[i] end
  local samples = {}
  for i = 1, count do samples[i] = sample_one() end
  local sizes = {}
  for i = 1, #shape do sizes[i] = shape[i] end
  sizes[#sizes + 1] = dim
  return torch.stack(samples, 1):reshape(sizes)
end

function LowRankMultivariateNormal:log_prob(value)
  return self.base:log_prob(value)
end

function LowRankMultivariateNormal:mean() return self.loc end
function LowRankMultivariateNormal:variance()
  local diagonal = self.cov_factor:pow(2):sum(2)
  return diagonal:add(self.cov_diag)
end

function LowRankMultivariateNormal:covariance()
  return self.base.covariance_matrix
end

function LowRankMultivariateNormal:entropy()
  return self.base:entropy()
end

local Wishart = {}
Wishart.__index = Wishart
Wishart.__name = "Wishart"

function Wishart.new(df, scale_matrix)
  local torch = get_torch()
  df = as_tensor(df, "Wishart df")
  scale_matrix = as_tensor(scale_matrix, "Wishart scale_matrix")
  if df:numel() ~= 1 or df:item() <= 0 then
    error("Wishart df must be positive", 3)
  end
  if scale_matrix:dim() ~= 2 or
      scale_matrix:size(1) ~= scale_matrix:size(2) then
    error("Wishart scale_matrix must be square", 3)
  end
  if df:item() <= scale_matrix:size(1) - 1 then
    error("Wishart df must exceed the dimension minus one", 3)
  end
  local cholesky = torch.linalg.cholesky(scale_matrix)
  return setmetatable({
    df = df,
    scale_matrix = scale_matrix,
    scale_tril = cholesky,
  }, Wishart)
end

function Wishart:sample(shape)
  local torch = get_torch()
  local p = self.scale_matrix:size(1)
  local function sample_one()
    local a = torch.zeros(p, p, { dtype = self.scale_matrix:dtype() })
    for i = 1, p do
      local chi = Chi2.new(torch.tensor(self.df:item() - i + 1,
        { dtype = self.scale_matrix:dtype() })):sample()
      a:set(i, i, chi:sqrt():item())
      for j = 1, i - 1 do
        a:set(i, j, torch.randn(1):item())
      end
    end
    local x = self.scale_tril:mm(a)
    return x:mm(x:t())
  end
  if shape == nil then return sample_one() end
  if type(shape) == "number" then shape = { shape } end
  local count = 1
  for i = 1, #shape do count = count * shape[i] end
  local samples = {}
  for i = 1, count do samples[i] = sample_one() end
  local sizes = {}
  for i = 1, #shape do sizes[i] = shape[i] end
  sizes[#sizes + 1] = p
  sizes[#sizes + 1] = p
  return torch.stack(samples, 1):reshape(sizes)
end

function Wishart:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "Wishart value")
  local p = self.scale_matrix:size(1)
  local df = self.df:item()
  local cholesky = torch.linalg.cholesky(value)
  local log_det = cholesky:diagonal():log():sum()
  local solved = torch.linalg.solve(self.scale_matrix, value)
  local trace = solved:mul(torch.eye(p, p,
    { dtype = value:dtype() })):sum()
  local log_multi_gamma = 0
  for j = 1, p do
    log_multi_gamma = log_multi_gamma +
      torch.lgamma(torch.tensor(df / 2 + (1 - j) / 2,
        { dtype = value:dtype() })):item()
  end
  log_multi_gamma = log_multi_gamma + p * (p - 1) / 4 * math.log(math.pi)
  local log_det_scale = self.scale_tril:diagonal():log():sum()
  return log_det:mul((df - p - 1) / 2)
    :sub(trace:mul(0.5))
    :sub(df * p / 2 * math.log(2))
    :sub(log_det_scale:mul(df / 2))
    :sub(log_multi_gamma)
end

function Wishart:mean() return self.scale_matrix:mul(self.df:item()) end
function Wishart:variance()
  local torch = get_torch()
  local p = self.scale_matrix:size(1)
  local result = torch.zeros(p, p, { dtype = self.scale_matrix:dtype() })
  for i = 1, p do
    for j = 1, p do
      local entry = self.scale_matrix:get(i, j)
      local value = entry * entry
        + self.scale_matrix:get(i, i) * self.scale_matrix:get(j, j)
      result:set(i, j, self.df:item() * value)
    end
  end
  return result
end

function Wishart:covariance()
  local torch = get_torch()
  local p = self.scale_matrix:size(1)
  local df = self.df:item()
  local result = torch.zeros(p, p, p, p,
    { dtype = self.scale_matrix:dtype() })
  for i = 1, p do
    for j = 1, p do
      for k = 1, p do
        for l = 1, p do
          local value = self.scale_matrix:get(i, k) *
            self.scale_matrix:get(j, l) +
            self.scale_matrix:get(i, l) * self.scale_matrix:get(j, k)
          result:set(i, j, k, l, df * value)
        end
      end
    end
  end
  return result
end

function Wishart:entropy()
  local torch = get_torch()
  local p = self.scale_matrix:size(1)
  local df = self.df:item()
  local digamma = 0
  for i = 1, p do
    digamma = digamma + torch.special.psi(torch.tensor(
      (df + 1 - i) / 2, { dtype = self.scale_matrix:dtype() })):item()
  end
  local log_det = self.scale_tril:diagonal():log():sum()
  local log_multi_gamma = p * (p - 1) / 4 * math.log(math.pi)
  for j = 1, p do
    log_multi_gamma = log_multi_gamma + torch.lgamma(torch.tensor(
      df / 2 + (1 - j) / 2,
      { dtype = self.scale_matrix:dtype() })):item()
  end
  local expected_log_det = p * digamma + p * math.log(2) + log_det
  return expected_log_det:mul(-(df - p - 1) / 2)
    :add(df * p / 2)
    :add(df * p / 2 * math.log(2))
    :add(log_det:mul(df / 2))
    :add(log_multi_gamma)
end

local transforms = {}

function transforms.AffineTransform(loc, scale)
  local torch = get_torch()
  loc = loc or 0
  scale = scale or 1
  local function tensor(x)
    if torch.is_tensor(x) then return x end
    return torch.tensor(x, { dtype = torch.float64 })
  end
  return {
    forward = function(x) return tensor(x):mul(tensor(scale)):add(tensor(loc)) end,
    inverse = function(y) return tensor(y):sub(tensor(loc)):div(tensor(scale)) end,
    log_abs_det_jacobian = function(x)
      local s = tensor(scale)
      local abs = s:abs()
      return tensor(x):mul(0):add(abs:log())
    end,
  }
end

function transforms.ExpTransform()
  local torch = get_torch()
  return {
    forward = function(x) return torch.exp(x) end,
    inverse = function(y) return torch.log(y) end,
    log_abs_det_jacobian = function(x) return x end,
  }
end

function transforms.SigmoidTransform()
  local torch = get_torch()
  return {
    forward = function(x) return torch.sigmoid(x) end,
    inverse = function(y) return torch.log(y:div(y:neg():add(1))) end,
    log_abs_det_jacobian = function(x)
      local s = torch.sigmoid(x)
      return torch.log(s:mul(s:neg():add(1)))
    end,
  }
end

function transforms.SoftplusTransform()
  local torch = get_torch()
  return {
    forward = function(x) return torch.nn.functional.softplus(x) end,
    inverse = function(y)
      return y:add(y:neg():exp():neg():log1p())
    end,
    log_abs_det_jacobian = function(x)
      return torch.nn.functional.softplus(x:neg()):neg()
    end,
  }
end

function transforms.LogitTransform()
  local torch = get_torch()
  return {
    forward = function(x)
      local clamped = x:clamp_min(1e-20):clamp_max(1 - 1e-7)
      return torch.log(clamped:div(clamped:neg():add(1)))
    end,
    inverse = function(y) return torch.sigmoid(y) end,
    log_abs_det_jacobian = function(x)
      local clamped = x:clamp_min(1e-20):clamp_max(1 - 1e-7)
      return torch.log(clamped):add(torch.log(clamped:neg():add(1))):neg()
    end,
  }
end

function transforms.TanhTransform()
  local torch = get_torch()
  return {
    forward = function(x) return torch.tanh(x) end,
    inverse = function(y)
      local clamped = y:clamp_min(-1 + 1e-7):clamp_max(1 - 1e-7)
      return torch.log(clamped:add(1):div(clamped:neg():add(1))):mul(0.5)
    end,
    log_abs_det_jacobian = function(x)
      local value = torch.tanh(x)
      return torch.log(value:mul(value):neg():add(1))
    end,
  }
end

function transforms.PowerTransform(exponent)
  local torch = get_torch()
  local power = exponent or 1
  return {
    forward = function(x) return torch.pow(x, power) end,
    inverse = function(y) return torch.pow(y, 1 / power) end,
    log_abs_det_jacobian = function(x)
      if power == 1 then return torch.zeros_like(x) end
      return torch.log(x:abs()):mul(power - 1):add(math.log(math.abs(power)))
    end,
  }
end

function transforms.LogTransform()
  local torch = get_torch()
  return {
    forward = function(x) return torch.log(x) end,
    inverse = function(y) return torch.exp(y) end,
    log_abs_det_jacobian = function(x) return torch.log(x):neg() end,
  }
end

function transforms.AbsTransform()
  local torch = get_torch()
  return {
    forward = function(x) return x:abs() end,
    inverse = function(y)
      if y:min():item() < 0 then
        error("AbsTransform cannot invert negative values", 3)
      end
      return y
    end,
    log_abs_det_jacobian = function(x) return torch.zeros_like(x) end,
  }
end

function transforms.SoftmaxTransform()
  local torch = get_torch()
  return {
    forward = function(x)
      return x:exp():div(x:exp():sum(-1, true))
    end,
    inverse = function(y) return y:log() end,
    log_abs_det_jacobian = function(x) return x:sum(-1):mul(0) end,
  }
end

function transforms.IdentityTransform()
  local torch = get_torch()
  return {
    forward = function(x) return x end,
    inverse = function(y) return y end,
    log_abs_det_jacobian = function(x) return torch.zeros_like(x) end,
  }
end

function transforms.LowerCholeskyTransform()
  local torch = get_torch()
  local function count_to_dim(count)
    local d = math.floor((math.sqrt(8 * count + 1) - 1) / 2)
    if d * (d + 1) / 2 ~= count then
      error("LowerCholeskyTransform expects d*(d+1)/2 elements", 3)
    end
    return d
  end
  return {
    forward = function(x)
      local count = x:numel()
      local d = count_to_dim(count)
      local flat = x:flatten()
      local matrix = torch.zeros(d, d, { dtype = x:dtype() })
      local index = 0
      for row = 1, d do
        for column = 1, row do
          index = index + 1
          local value = flat:get(index)
          if row == column then value = math.exp(value) end
          matrix:set(row, column, value)
        end
      end
      return matrix
    end,
    inverse = function(y)
      if y:dim() ~= 2 or y:size(1) ~= y:size(2) then
        error("LowerCholeskyTransform expects a square matrix", 3)
      end
      local d = y:size(1)
      local values = {}
      for row = 1, d do
        for column = 1, row do
          local value = y:get(row, column)
          if row == column then value = math.log(value) end
          values[#values + 1] = value
        end
      end
      return torch.tensor(values, { dtype = y:dtype() })
    end,
    log_abs_det_jacobian = function(x)
      local count = x:numel()
      local d = count_to_dim(count)
      local flat = x:flatten()
      local index = 0
      local total = 0
      for row = 1, d do
        index = index + row
        total = total + flat:get(index)
      end
      return torch.tensor(total, { dtype = x:dtype() })
    end,
  }
end

local function transform_leading_sizes(sizes, last_sizes)
  local out = {}
  for i = 1, #sizes - 1 do out[#out + 1] = sizes[i] end
  for _, size in ipairs(last_sizes) do out[#out + 1] = size end
  return out
end

local function transform_prefix_tensor(torch, sizes, values, dtype)
  local prefix = {}
  for i = 1, #sizes - 1 do prefix[#prefix + 1] = sizes[i] end
  if #prefix == 0 then
    return torch.tensor(values[1], { dtype = dtype })
  end
  return torch.tensor(values, { dtype = dtype }):reshape(unpack(prefix))
end

function transforms.StickBreakingTransform()
  local torch = get_torch()
  return {
    forward = function(x)
      local sizes = x:sizes()
      local N = sizes[#sizes]
      if N < 1 then
        error("StickBreakingTransform expects at least one element", 3)
      end
      local D = N + 1
      local rows = 1
      for i = 1, #sizes - 1 do rows = rows * sizes[i] end
      local out_sizes = transform_leading_sizes(sizes, { D })
      local out = torch.zeros(rows * D, { dtype = x:dtype() })
        :reshape(unpack(out_sizes))
      local xf, of = x:reshape(rows, N), out:reshape(rows, D)
      for r = 1, rows do
        local cum = 1
        for i = 1, N do
          local offset = D - i
          local value = xf:get(r, i) - math.log(offset)
          local z
          if value >= 0 then
            z = 1 / (1 + math.exp(-value))
          else
            local e = math.exp(value)
            z = e / (1 + e)
          end
          of:set(r, i, z * cum)
          cum = cum * (1 - z)
        end
        of:set(r, D, cum)
      end
      return out
    end,
    inverse = function(y)
      local sizes = y:sizes()
      local D = sizes[#sizes]
      if D < 2 then
        error("StickBreakingTransform inverse expects at least two elements", 3)
      end
      local N = D - 1
      local rows = 1
      for i = 1, #sizes - 1 do rows = rows * sizes[i] end
      local out_sizes = transform_leading_sizes(sizes, { N })
      local out = torch.zeros(rows * N, { dtype = y:dtype() })
        :reshape(unpack(out_sizes))
      local yf, of = y:reshape(rows, D), out:reshape(rows, N)
      for r = 1, rows do
        local prefix = 0
        for i = 1, N do
          local yi = yf:get(r, i)
          prefix = prefix + yi
          local sf = 1 - prefix
          local minimum = y:dtype() == "float64" and 2.2250738585072014e-308
            or 1.1754943508222875e-38
          if sf < minimum then sf = minimum end
          local xi = math.log(yi) - math.log(sf) + math.log(D - i)
          of:set(r, i, xi)
        end
      end
      return out
    end,
    log_abs_det_jacobian = function(x, y)
      local sizes = x:sizes()
      local N = sizes[#sizes]
      local D = N + 1
      local rows = 1
      for i = 1, #sizes - 1 do rows = rows * sizes[i] end
      local xf = x:reshape(rows, N)
      local yf = y:reshape(rows, D)
      local totals = {}
      for r = 1, rows do
        local total = 0
        for i = 1, N do
          local shifted = xf:get(r, i) - math.log(D - i)
          local logsig
          if shifted >= 0 then
            logsig = -math.log(1 + math.exp(-shifted))
          else
            logsig = shifted - math.log(1 + math.exp(shifted))
          end
          total = total - shifted + logsig + math.log(yf:get(r, i))
        end
        totals[r] = total
      end
      return transform_prefix_tensor(torch, sizes, totals, x:dtype())
    end,
  }
end

function transforms.CorrCholeskyTransform()
  local torch = get_torch()
  local function count_to_dim(count)
    local d = 0
    while d * (d - 1) / 2 < count do d = d + 1 end
    if d * (d - 1) / 2 ~= count then
      error("CorrCholeskyTransform expects D*(D-1)/2 elements", 3)
    end
    return d
  end
  local function transform_rows(x, fn)
    local sizes = x:sizes()
    local N = sizes[#sizes]
    local D = count_to_dim(N)
    local rows = 1
    for i = 1, #sizes - 1 do rows = rows * sizes[i] end
    return rows, N, D, x:reshape(rows, N)
  end
  return {
    forward = function(x)
      local rows, N, D, xf = transform_rows(x, nil)
      local out_sizes = transform_leading_sizes(x:sizes(), { D, D })
      local out = torch.zeros(rows * D * D, { dtype = x:dtype() })
        :reshape(unpack(out_sizes))
      local of = out:reshape(rows, D, D)
      local eps = x:dtype() == "float64" and 2.220446049250313e-16
        or 1.1920928955078125e-07
      for r = 1, rows do
        local index = 0
        for i = 1, D do
          local cum = 1
          for j = 1, i - 1 do
            index = index + 1
            local value = math.tanh(xf:get(r, index))
            if value > 1 - eps then value = 1 - eps end
            if value < -1 + eps then value = -1 + eps end
            of:set(r, i, j, value * cum)
            cum = cum * math.sqrt(1 - value * value)
          end
          of:set(r, i, i, cum)
        end
      end
      return out
    end,
    inverse = function(y)
      if y:dim() < 2 or y:size(y:dim() - 1) ~= y:size(y:dim()) then
        error("CorrCholeskyTransform inverse expects square matrices", 3)
      end
      local sizes = y:sizes()
      local D = sizes[#sizes]
      local N = D * (D - 1) / 2
      local rows = 1
      for i = 1, #sizes - 2 do rows = rows * sizes[i] end
      local yf = y:reshape(rows, D, D)
      local out_sizes = {}
      for i = 1, #sizes - 2 do out_sizes[#out_sizes + 1] = sizes[i] end
      out_sizes[#out_sizes + 1] = N
      local out = torch.zeros(rows * N, { dtype = y:dtype() })
        :reshape(unpack(out_sizes))
      local of = out:reshape(rows, N)
      for r = 1, rows do
        local index = 0
        for i = 1, D do
          local cumsum = 0
          for j = 1, i do
            cumsum = cumsum + yf:get(r, i, j)^2
          end
          for j = 1, i - 1 do
            index = index + 1
            local yv = yf:get(r, i, j)
            -- denominator: sum of squares from j..i inclusive
            local tail = 0
            for k = j, i do tail = tail + yf:get(r, i, k)^2 end
            local t = yv / math.sqrt(tail)
            if t >= 1 then t = 1 - 1e-15 elseif t <= -1 then t = -1 + 1e-15 end
            of:set(r, index, 0.5 * (math.log(1 + t) - math.log(1 - t)))
          end
        end
      end
      return out
    end,
    log_abs_det_jacobian = function(x, y)
      local sizes = x:sizes()
      local N = sizes[#sizes]
      local D = count_to_dim(N)
      local rows = 1
      for i = 1, #sizes - 1 do rows = rows * sizes[i] end
      local xf = x:reshape(rows, N)
      local y_sizes = y:sizes()
      local yf = y:reshape(rows, D, D)
      local totals = {}
      for r = 1, rows do
        local stick = 0
        local check = 0
        for i = 1, D do
          for j = 1, D do check = check + yf:get(r, i, j)^2 end
        end
        -- y1m_cumsum entries strictly below first subdiagonal
        for i = 1, D do
          local cumsum = 0
          for j = 1, D do
            cumsum = cumsum + yf:get(r, i, j)^2
            if j <= i - 2 then
              local value = 1 - cumsum
              if value < 1e-300 then value = 1e-300 end
              stick = stick + 0.5 * math.log(value)
            end
          end
        end
        local tanh_term = 0
        for index = 1, N do
          local xv = xf:get(r, index)
          local softplus = math.log(1 + math.exp(-2 * xv))
          tanh_term = tanh_term - 2 * (xv + softplus - math.log(2))
        end
        totals[r] = stick + tanh_term
      end
      return transform_prefix_tensor(torch, sizes, totals, x:dtype())
    end,
  }
end

function transforms.PositiveDefiniteTransform()
  local torch = get_torch()
  local lower = transforms.LowerCholeskyTransform()
  return {
    forward = function(x)
      local matrix = lower.forward(x)
      return matrix:mm(matrix:t())
    end,
    inverse = function(y)
      local cholesky = torch.linalg.cholesky(y)
      return lower.inverse(cholesky)
    end,
    log_abs_det_jacobian = function()
      error("PositiveDefiniteTransform does not implement log_abs_det_jacobian",
        3)
    end,
  }
end

function transforms.ComposeTransform(parts)
  if type(parts) ~= "table" or #parts == 0 then
    error("ComposeTransform expects a non-empty table of transforms", 3)
  end
  for i = 1, #parts do
    if type(parts[i]) ~= "table" or type(parts[i].forward) ~= "function" then
      error("ComposeTransform entries must be transforms", 3)
    end
  end
  local list = {}
  for i = 1, #parts do list[i] = parts[i] end
  local result = {
    parts = list,
    forward = function(x)
      local value = x
      for i = 1, #list do value = list[i].forward(value) end
      return value
    end,
    inverse = function(y)
      local value = y
      for i = #list, 1, -1 do value = list[i].inverse(value) end
      return value
    end,
    log_abs_det_jacobian = function(x)
      local value = x
      local total = nil
      for i = 1, #list do
        local next_value = list[i].forward(value)
        local term = list[i].log_abs_det_jacobian(value, next_value)
        if total == nil then total = term else total = total:add(term) end
        value = next_value
      end
      return total
    end,
  }
  local last = list[#list]
  if last.codomain ~= nil then result.codomain = last.codomain end
  if last.codomain_event_dim ~= nil then
    result.codomain_event_dim = last.codomain_event_dim
  end
  return result
end

function transforms.IndependentTransform(base_transform, reinterpreted_batch_ndims)
  if type(base_transform) ~= "table" or
      type(base_transform.forward) ~= "function" then
    error("IndependentTransform expects a base transform", 3)
  end
  local dims = reinterpreted_batch_ndims or 0
  if type(dims) ~= "number" or dims < 0 or dims % 1 ~= 0 then
    error("IndependentTransform reinterpreted_batch_ndims must be >= 0", 3)
  end
  local result = {
    base_transform = base_transform,
    reinterpreted_batch_ndims = dims,
    forward = function(x) return base_transform.forward(x) end,
    inverse = function(y) return base_transform.inverse(y) end,
    log_abs_det_jacobian = function(x, y)
      local term = base_transform.log_abs_det_jacobian(x, y)
      for _ = 1, dims do term = term:sum(term:dim(), true) end
      return term
    end,
  }
  if base_transform.codomain ~= nil then
    result.codomain = base_transform.codomain
  end
  result.codomain_event_dim =
    (base_transform.codomain_event_dim or 0) + dims
  return result
end

function transforms.ReshapeTransform(in_shape, out_shape)
  local torch = get_torch()
  local function validate_shape(shape, name)
    if type(shape) ~= "table" or #shape == 0 then
      error("ReshapeTransform " .. name .. " must be a non-empty table", 3)
    end
    local product = 1
    for i = 1, #shape do
      local size = shape[i]
      if type(size) ~= "number" or size < 0 or size % 1 ~= 0 then
        error("ReshapeTransform " .. name ..
          " must contain non-negative integers", 3)
      end
      product = product * size
    end
    return product
  end
  local in_product = validate_shape(in_shape, "in_shape")
  local out_product = validate_shape(out_shape, "out_shape")
  if in_product ~= out_product then
    error("ReshapeTransform in_shape and out_shape must have equal numel", 3)
  end
  local in_copy, out_copy = {}, {}
  for i = 1, #in_shape do in_copy[i] = in_shape[i] end
  for i = 1, #out_shape do out_copy[i] = out_shape[i] end
  return {
    in_shape = in_copy,
    out_shape = out_copy,
    codomain = "real",
    codomain_event_dim = #out_copy,
    forward = function(x) return x:reshape(out_copy) end,
    inverse = function(y) return y:reshape(in_copy) end,
    log_abs_det_jacobian = function(x)
      local batch_dims = x:dim() - #in_copy
      if batch_dims <= 0 then
        return torch.tensor(0, { dtype = x:dtype() })
      end
      local shape = {}
      for i = 1, batch_dims do shape[i] = x:size(i) end
      return torch.zeros(shape, { dtype = x:dtype() })
    end,
  }
end

local function resolve_transform_dim(tensor, dim)
  if dim < 0 then return tensor:dim() + dim + 1 end
  return dim
end

local function cat_split(x, dim, lengths)
  local slices = {}
  local offset = 1
  for i = 1, #lengths do
    slices[i] = x:narrow(dim, offset, lengths[i])
    offset = offset + lengths[i]
  end
  return slices
end

function transforms.CatTransform(tseq, dim, lengths)
  local torch = get_torch()
  if type(tseq) ~= "table" or #tseq == 0 then
    error("CatTransform expects a non-empty table of transforms", 3)
  end
  dim = dim or 1
  return {
    transforms = tseq,
    dim = dim,
    lengths = lengths,
    forward = function(x)
      local actual_dim = resolve_transform_dim(x, dim)
      local sizes = lengths
      if sizes == nil then
        local total = x:size(actual_dim)
        if total % #tseq ~= 0 then
          error("CatTransform input size must be divisible by transforms", 3)
        end
        sizes = {}
        for i = 1, #tseq do sizes[i] = total / #tseq end
      end
      if #sizes ~= #tseq then
        error("CatTransform lengths must match transforms", 3)
      end
      local total = 0
      for i = 1, #sizes do total = total + sizes[i] end
      if total ~= x:size(actual_dim) then
        error("CatTransform lengths must sum to input size", 3)
      end
      local slices = cat_split(x, actual_dim, sizes)
      local results = {}
      for i = 1, #tseq do results[i] = tseq[i].forward(slices[i]) end
      return torch.cat(results, actual_dim)
    end,
    inverse = function(y)
      local actual_dim = resolve_transform_dim(y, dim)
      local sizes = lengths
      if sizes == nil then
        local total = y:size(actual_dim)
        sizes = {}
        for i = 1, #tseq do sizes[i] = total / #tseq end
      end
      local slices = cat_split(y, actual_dim, sizes)
      local results = {}
      for i = 1, #tseq do results[i] = tseq[i].inverse(slices[i]) end
      return torch.cat(results, actual_dim)
    end,
    log_abs_det_jacobian = function(x)
      local actual_dim = resolve_transform_dim(x, dim)
      local sizes = lengths
      if sizes == nil then
        local total = x:size(actual_dim)
        sizes = {}
        for i = 1, #tseq do sizes[i] = total / #tseq end
      end
      local slices = cat_split(x, actual_dim, sizes)
      local total = nil
      for i = 1, #tseq do
        local next_value = tseq[i].forward(slices[i])
        local term = tseq[i].log_abs_det_jacobian(slices[i], next_value)
        if total == nil then total = term else total = total:add(term) end
      end
      return total
    end,
  }
end

function transforms.StackTransform(tseq, dim)
  local torch = get_torch()
  if type(tseq) ~= "table" or #tseq == 0 then
    error("StackTransform expects a non-empty table of transforms", 3)
  end
  dim = dim or 1
  return {
    transforms = tseq,
    dim = dim,
    forward = function(x)
      local actual_dim = resolve_transform_dim(x, dim)
      if x:size(actual_dim) ~= #tseq then
        error("StackTransform input size must match transforms", 3)
      end
      local results = {}
      for i = 1, #tseq do
        local slice = x:select(actual_dim, i)
        results[i] = tseq[i].forward(slice)
      end
      return torch.stack(results, actual_dim)
    end,
    inverse = function(y)
      local actual_dim = resolve_transform_dim(y, dim)
      if y:size(actual_dim) ~= #tseq then
        error("StackTransform input size must match transforms", 3)
      end
      local results = {}
      for i = 1, #tseq do
        local slice = y:select(actual_dim, i)
        results[i] = tseq[i].inverse(slice)
      end
      return torch.stack(results, actual_dim)
    end,
    log_abs_det_jacobian = function(x)
      local actual_dim = resolve_transform_dim(x, dim)
      local total = nil
      for i = 1, #tseq do
        local slice = x:select(actual_dim, i)
        local next_value = tseq[i].forward(slice)
        local term = tseq[i].log_abs_det_jacobian(slice, next_value)
        if total == nil then total = term else total = total:add(term) end
      end
      return total
    end,
  }
end

function transforms.CumulativeDistributionTransform(distribution)
  if type(distribution) ~= "table" or
      type(distribution.icdf) ~= "function" or
      type(distribution.cdf) ~= "function" or
      type(distribution.log_prob) ~= "function" then
    error("CumulativeDistributionTransform expects a distribution with cdf/icdf/log_prob",
      3)
  end
  return {
    distribution = distribution,
    forward = function(x) return distribution:icdf(x) end,
    inverse = function(y) return distribution:cdf(y) end,
    log_abs_det_jacobian = function(x, y)
      local next_value = y
      if next_value == nil then
        next_value = distribution:icdf(x)
      end
      return distribution:log_prob(next_value):neg()
    end,
  }
end

function transforms._InverseTransform(transform)
  if type(transform) ~= "table" or type(transform.forward) ~= "function" or
      type(transform.inverse) ~= "function" then
    error("_InverseTransform expects a transform", 3)
  end
  return {
    transform = transform,
    forward = function(x) return transform.inverse(x) end,
    inverse = function(y) return transform.forward(y) end,
    log_abs_det_jacobian = function(x, y)
      local next_value = y
      if next_value == nil then
        next_value = transform.inverse(x)
      end
      return transform.log_abs_det_jacobian(next_value, x):neg()
    end,
  }
end

local function annotate_transform(name, codomain, event_dim)
  local original = transforms[name]
  transforms[name] = function(...)
    local result = original(...)
    result.codomain = codomain
    result.codomain_event_dim = event_dim or 0
    return result
  end
end
annotate_transform("IdentityTransform", "real")
annotate_transform("AffineTransform", "real")
annotate_transform("ExpTransform", "positive")
annotate_transform("SigmoidTransform", "unit_interval")
annotate_transform("SoftplusTransform", "positive")
annotate_transform("LogitTransform", "real")
annotate_transform("TanhTransform", { name = "interval", lower = -1, upper = 1 })
annotate_transform("PowerTransform", "real")
annotate_transform("LogTransform", "real")
annotate_transform("AbsTransform", "nonnegative")
annotate_transform("SoftmaxTransform", "simplex")
annotate_transform("StickBreakingTransform", "simplex")
annotate_transform("CorrCholeskyTransform", "corr_cholesky", 2)
annotate_transform("LowerCholeskyTransform", "lower_cholesky", 2)
annotate_transform("PositiveDefiniteTransform", "positive_definite", 2)

local TransformedDistribution = {}
TransformedDistribution.__index = TransformedDistribution
TransformedDistribution.__name = "TransformedDistribution"

function TransformedDistribution.new(base_distribution, transform_list)
  if base_distribution == nil then
    error("TransformedDistribution expects a base distribution", 3)
  end
  if type(transform_list) ~= "table" then
    error("TransformedDistribution expects a table of transforms", 3)
  end
  if transform_list.forward ~= nil then transform_list = { transform_list } end
  return setmetatable({ base_distribution = base_distribution,
    transforms = transform_list }, TransformedDistribution)
end

local function transform_codomain_constraint(spec)
  if spec == nil then return nil end
  local c = M.constraints
  if type(spec) == "string" then
    return c and c[spec] or nil
  end
  if type(spec) == "table" then
    if spec.name == "interval" then
      return c.interval(spec.lower, spec.upper)
    elseif c and c[spec.name] then
      return c[spec.name]
    end
  end
  return nil
end

function TransformedDistribution:support()
  if #self.transforms > 0 then
    local last = self.transforms[#self.transforms]
    local codomain = transform_codomain_constraint(last.codomain)
    if codomain ~= nil then return codomain end
  end
  if self.base_distribution.support ~= nil then
    return self.base_distribution:support()
  end
  return M.constraints.real
end

function TransformedDistribution:batch_shape()
  if self.base_distribution.batch_shape ~= nil then
    return self.base_distribution:batch_shape()
  end
  return {}
end

function TransformedDistribution:event_shape()
  if self.base_distribution.event_shape ~= nil then
    return self.base_distribution:event_shape()
  end
  return {}
end

function TransformedDistribution:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("TransformedDistribution:expand expects a shape table", 3)
  end
  if self.base_distribution.expand == nil then
    error("TransformedDistribution base does not support expand", 3)
  end
  return TransformedDistribution.new(
    self.base_distribution:expand(batch_shape), self.transforms)
end

function TransformedDistribution:sample(shape)
  local torch = get_torch()
  local value = self.base_distribution:sample(shape)
  for _, transform in ipairs(self.transforms) do
    value = transform.forward(value)
  end
  return value
end

function TransformedDistribution:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "TransformedDistribution value")
  local x = value
  for i = #self.transforms, 1, -1 do
    x = self.transforms[i].inverse(x)
  end
  local log_det = nil
  local current = x
  for _, transform in ipairs(self.transforms) do
    local next_value = transform.forward(current)
    local term = transform.log_abs_det_jacobian(current, next_value)
    if log_det == nil then
      log_det = term
    else
      log_det = log_det:add(term)
    end
    current = next_value
  end
  local result = self.base_distribution:log_prob(x)
  if log_det ~= nil then result = result:sub(log_det) end
  return result
end

function TransformedDistribution:cdf(value)
  local inverse = as_tensor(value, "TransformedDistribution value")
  for i = #self.transforms, 1, -1 do
    inverse = self.transforms[i].inverse(inverse)
  end
  return self.base_distribution:cdf(inverse)
end

function TransformedDistribution:icdf(value)
  local transformed = self.base_distribution:icdf(
    as_tensor(value, "TransformedDistribution quantile"))
  for _, transform in ipairs(self.transforms) do
    transformed = transform.forward(transformed)
  end
  return transformed
end

M.transforms = transforms
M.TransformedDistribution = function(base, transform_list)
  return TransformedDistribution.new(base, transform_list)
end

local LogisticNormal = {}
LogisticNormal.__index = LogisticNormal
LogisticNormal.__name = "LogisticNormal"

function LogisticNormal.new(loc, scale)
  local torch = get_torch()
  loc = as_tensor(loc, "LogisticNormal loc")
  scale = as_tensor(scale, "LogisticNormal scale")
  if loc:sizes()[#loc:sizes()] < 1 then
    error("LogisticNormal expects a non-empty loc", 3)
  end
  local loc_sizes, scale_sizes = loc:sizes(), scale:sizes()
  if #loc_sizes ~= #scale_sizes then
    error("LogisticNormal loc and scale must have the same shape", 3)
  end
  for i = 1, #loc_sizes do
    if loc_sizes[i] ~= scale_sizes[i] then
      error("LogisticNormal loc and scale must have the same shape", 3)
    end
  end
  local normal = Normal.new(loc, scale)
  local independent = Independent.new(normal, 1)
  local transform = transforms.StickBreakingTransform()
  return setmetatable({
    loc = loc,
    scale = scale,
    base_distribution = independent,
    transform = transform,
  }, LogisticNormal)
end

function LogisticNormal:sample(shape)
  return self.transform.forward(self.base_distribution:sample(shape))
end

function LogisticNormal:log_prob(value)
  value = as_tensor(value, "LogisticNormal value")
  local x = self.transform.inverse(value)
  local log_det = self.transform.log_abs_det_jacobian(x, value)
  return self.base_distribution:log_prob(x):sub(log_det)
end

M.LogisticNormal = function(loc, scale)
  return LogisticNormal.new(loc, scale)
end
M.OneHotCategoricalStraightThrough = function(probs)
  return OneHotCategoricalStraightThrough.new(probs)
end

local ExpRelaxedCategorical = {}
ExpRelaxedCategorical.__index = ExpRelaxedCategorical
ExpRelaxedCategorical.__name = "ExpRelaxedCategorical"

function ExpRelaxedCategorical.new(temperature, probs)
  local torch = get_torch()
  temperature = as_tensor(temperature, "ExpRelaxedCategorical temperature")
  probs = as_tensor(probs, "ExpRelaxedCategorical probs")
  if temperature:min():item() <= 0 then
    error("ExpRelaxedCategorical temperature must be positive", 3)
  end
  if probs:min():item() < 0 then
    error("ExpRelaxedCategorical probs must be non-negative", 3)
  end
  local logits = probs:div(probs:sum(probs:dim(), true)):clamp_min(1e-20)
    :log()
  return setmetatable({ temperature = temperature, probs = probs,
    logits = logits }, ExpRelaxedCategorical)
end

function ExpRelaxedCategorical:sample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.logits:sizes())
  local uniform = torch.rand(target, { dtype = self.logits:dtype() })
    :clamp_min(1e-20)
  local gumbel = uniform:log():neg():log():neg()
  local scores = self.logits:add(gumbel):div(self.temperature)
  local maximum = scores:max(scores:dim(), true)
  return scores:sub(scores:logsumexp(scores:dim(), true))
end

function ExpRelaxedCategorical:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "ExpRelaxedCategorical value")
  local K = self.logits:size(self.logits:dim())
  local log_scale = torch.lgamma(torch.tensor(K,
    { dtype = self.logits:dtype() }))
    :add(self.temperature:log():mul(K - 1))
  local score = self.logits:sub(value:mul(self.temperature))
  score = score:sub(score:logsumexp(score:dim(), true))
  return score:sum(score:dim()):add(log_scale)
end

local RelaxedOneHotCategorical = {}
RelaxedOneHotCategorical.__index = RelaxedOneHotCategorical
RelaxedOneHotCategorical.__name = "RelaxedOneHotCategorical"

function RelaxedOneHotCategorical.new(temperature, probs)
  local base = ExpRelaxedCategorical.new(temperature, probs)
  return setmetatable({ base = base, temperature = base.temperature,
    probs = base.probs, logits = base.logits }, RelaxedOneHotCategorical)
end

function RelaxedOneHotCategorical:sample(shape)
  return self.base:sample(shape):exp()
end

function RelaxedOneHotCategorical:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "RelaxedOneHotCategorical value")
  local logs = value:clamp_min(1e-20):log()
  return self.base:log_prob(logs):sub(logs:sum(logs:dim()))
end

local MixtureSameFamily = {}
MixtureSameFamily.__index = MixtureSameFamily
MixtureSameFamily.__name = "MixtureSameFamily"

function MixtureSameFamily.new(mixture_distribution, component_distribution)
  if mixture_distribution == nil or component_distribution == nil then
    error("MixtureSameFamily expects mixture and component distributions", 3)
  end
  if mixture_distribution.probs == nil then
    error("MixtureSameFamily expects a Categorical mixture distribution", 3)
  end
  local self = setmetatable({
    mixture_distribution = mixture_distribution,
    component_distribution = component_distribution,
  }, MixtureSameFamily)
  local probs = mixture_distribution.probs
  if probs:dim() ~= 1 and probs:dim() ~= 2 then
    error("MixtureSameFamily supports 1-D or 2-D mixture probabilities", 3)
  end
  return self
end

function MixtureSameFamily:_probs()
  local probs = self.mixture_distribution.probs
  return probs:div(probs:sum(probs:dim(), true))
end

function MixtureSameFamily:sample(shape)
  local torch = get_torch()
  local probs = self:_probs()
  if shape == nil then
    local component_sample = self.component_distribution:sample()
    if probs:dim() == 1 then
      local index = self.mixture_distribution:sample():item()
      return component_sample:select(1, index)
    end
    local index = self.mixture_distribution:sample()
    local result = torch.zeros(probs:size(1),
      { dtype = component_sample:dtype() })
    for row = 1, probs:size(1) do
      result:set(row, component_sample:get(row, index:get(row)))
    end
    return result
  end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("MixtureSameFamily sample shape must be a number or table", 3)
  end
  local component_sample = self.component_distribution:sample(shape)
  local sizes = component_sample:sizes()
  if probs:dim() == 1 then
    local k_dim = #shape + 1
    local K = sizes[k_dim]
    local event_size = 1
    local event_sizes = {}
    for i = k_dim + 1, #sizes do
      event_size = event_size * sizes[i]
      event_sizes[#event_sizes + 1] = sizes[i]
    end
    local count = 1
    for _, s in ipairs(shape) do count = count * s end
    local flat_probs = probs:flatten()
    local cumulative = {}
    local total = 0
    for i = 1, K do
      total = total + flat_probs:get(i)
      cumulative[i] = total
    end
    local comp = component_sample:reshape(count, K, event_size)
    local result_sizes = {}
    for i = 1, #shape do result_sizes[i] = shape[i] end
    for i = 1, #event_sizes do result_sizes[#result_sizes + 1] = event_sizes[i] end
    local result = torch.zeros(count * event_size,
      { dtype = component_sample:dtype() }):reshape(unpack(result_sizes))
    local out = result:reshape(count, event_size)
    for sample = 1, count do
      local draw = torch.rand(1):item()
      local index = K
      for i = 1, K do
        if draw <= cumulative[i] / total then index = i; break end
      end
      for e = 1, event_size do
        out:set(sample, e, comp:get(sample, index, e))
      end
    end
    return result
  end
  local batch = probs:size(1)
  local K = probs:size(2)
  local k_dim = #shape + 2
  local event_size = 1
  local event_sizes = {}
  for i = k_dim + 1, #sizes do
    event_size = event_size * sizes[i]
    event_sizes[#event_sizes + 1] = sizes[i]
  end
  local count = 1
  for _, s in ipairs(shape) do count = count * s end
  local cumulative = {}
  local totals = {}
  for row = 1, batch do
    cumulative[row] = {}
    local total = 0
    for i = 1, K do
      total = total + probs:get(row, i)
      cumulative[row][i] = total
    end
    totals[row] = total
  end
  local comp = component_sample:reshape(count, batch, K, event_size)
  local result_sizes = {}
  for i = 1, #shape do result_sizes[i] = shape[i] end
  result_sizes[#result_sizes + 1] = batch
  for i = 1, #event_sizes do result_sizes[#result_sizes + 1] = event_sizes[i] end
  local result = torch.zeros(count * batch * event_size,
    { dtype = component_sample:dtype() }):reshape(unpack(result_sizes))
  local out = result:reshape(count, batch, event_size)
  for sample = 1, count do
    for row = 1, batch do
      local draw = torch.rand(1):item()
      local index = K
      for i = 1, K do
        if draw <= cumulative[row][i] / totals[row] then
          index = i
          break
        end
      end
      for e = 1, event_size do
        out:set(sample, row, e, comp:get(sample, row, index, e))
      end
    end
  end
  return result
end

function MixtureSameFamily:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "MixtureSameFamily value")
  local probs = self:_probs()
  local logs = probs:clamp_min(1e-20):log()
  if probs:dim() == 1 then
    local expanded = value:dim() == 0 and value:reshape(1) or value
    local component_log = self.component_distribution:log_prob(expanded)
    local combined = component_log:add(logs)
    return combined:logsumexp(1)
  end
  local expanded = value:unsqueeze(2):expand(probs:size(1), probs:size(2))
  local component_log = self.component_distribution:log_prob(expanded)
  return component_log:add(logs):logsumexp(2)
end

function MixtureSameFamily:mean()
  local probs = self:_probs()
  local mean = self.component_distribution:mean()
  if probs:dim() == 1 then return probs:mul(mean):sum() end
  return probs:mul(mean):sum(2)
end

function MixtureSameFamily:variance()
  local probs = self:_probs()
  local mean = self.component_distribution:mean()
  local variance = self.component_distribution:variance()
  local second = variance:add(mean:pow(2))
  if probs:dim() == 1 then
    return probs:mul(second):sum():sub(probs:mul(mean):sum():pow(2))
  end
  local total_mean = probs:mul(mean):sum(2)
  return probs:mul(second):sum(2):sub(total_mean:pow(2))
end

function Wishart:mode()
  local torch = get_torch()
  local factor = self.df:item() - self.scale_matrix:size(1) - 1
  if factor <= 0 then
    return torch.full_like(self.scale_matrix, 0 / 0)
  end
  return self.scale_matrix:mul(factor)
end

function MultivariateNormal:mode()
  return self.loc
end

function LowRankMultivariateNormal:mode()
  return self.loc
end

function Kumaraswamy:mode()
  local torch = get_torch()
  local a, b = self.concentration1, self.concentration0
  local value = a:sub(1):div(a:mul(b):sub(1))
    :pow(a:reciprocal())
  local valid = a:gt(1):mul(b:gt(1)):gt(0)
  return torch.where(valid, value, torch.full_like(value, 0 / 0))
end

function Independent:enumerate_support(expand)
  if self.reinterpreted_batch_ndims > 0 then
    error("Enumeration over cartesian product is not implemented", 3)
  end
  if self.base.enumerate_support == nil then
    error("Independent base has no enumerate_support", 3)
  end
  return self.base:enumerate_support(expand)
end

function MixtureSameFamily:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "MixtureSameFamily value")
  local probs = self:_probs()
  if probs:dim() == 1 then
    local expanded = value:dim() == 0 and value:reshape(1) or value
    local component_cdf = self.component_distribution:cdf(expanded)
    return component_cdf:mul(probs):sum()
  end
  local expanded = value:unsqueeze(2):expand(probs:size(1), probs:size(2))
  local component_cdf = self.component_distribution:cdf(expanded)
  return component_cdf:mul(probs):sum(2)
end

M.MixtureSameFamily = function(mixture_distribution, component_distribution)
  return MixtureSameFamily.new(mixture_distribution, component_distribution)
end

local LKJCholesky = {}
LKJCholesky.__index = LKJCholesky
LKJCholesky.__name = "LKJCholesky"

function LKJCholesky.new(dim, concentration)
  local torch = get_torch()
  if type(dim) ~= "number" or dim < 2 or dim % 1 ~= 0 then
    error("LKJCholesky expects dim >= 2", 3)
  end
  concentration = concentration or 1
  if not torch.is_tensor(concentration) then
    concentration = torch.tensor(concentration, { dtype = torch.float64 })
  end
  if concentration:min():item() <= 0 then
    error("LKJCholesky concentration must be positive", 3)
  end
  return setmetatable({ dim = dim, concentration = concentration },
    LKJCholesky)
end

function LKJCholesky:_etas()
  if self.concentration:numel() == 1 then
    return { self.concentration:item() }, false
  end
  local list = {}
  for i = 1, self.concentration:numel() do
    list[i] = self.concentration:flatten():get(i)
  end
  return list, true
end

function LKJCholesky:sample(shape)
  local torch = get_torch()
  local etas, batched = self:_etas()
  local d = self.dim
  local dtype = self.concentration:dtype()
  local function sample_one(eta)
    local matrix = torch.zeros(d, d, { dtype = dtype })
    matrix:set(1, 1, 1)
    local marginal = eta + 0.5 * (d - 2)
    for row = 2, d do
      local offset = math.max(0, row - 2)
      local conc1 = offset + 0.5
      local conc0 = marginal - 0.5 * offset
      local beta = Beta.new(
        torch.tensor(conc1, { dtype = torch.float64 }),
        torch.tensor(conc0, { dtype = torch.float64 }))
      local y = beta:sample():item()
      local norm = 0
      local normals = {}
      for column = 1, row - 1 do
        local u = torch.randn(1):item()
        normals[column] = u
        norm = norm + u * u
      end
      local radius = math.sqrt(y)
      for column = 1, row - 1 do
        local value = 0
        if norm > 0 then value = radius * normals[column] / math.sqrt(norm) end
        matrix:set(row, column, value)
      end
      local diagonal = math.sqrt(math.max(1 - y, 1e-300))
      matrix:set(row, row, diagonal)
    end
    return matrix
  end
  if not batched then
    if shape == nil then return sample_one(etas[1]) end
    if type(shape) == "number" then shape = { shape } end
    if type(shape) ~= "table" then
      error("LKJCholesky sample shape must be a number or table", 3)
    end
    local count = 1
    for i = 1, #shape do count = count * shape[i] end
    local samples = {}
    for i = 1, count do samples[i] = sample_one(etas[1]) end
    local sizes = {}
    for i = 1, #shape do sizes[i] = shape[i] end
    sizes[#sizes + 1] = d
    sizes[#sizes + 1] = d
    return torch.stack(samples, 1):reshape(sizes)
  end
  if shape == nil then
    local samples = {}
    for batch = 1, #etas do samples[batch] = sample_one(etas[batch]) end
    return torch.stack(samples, 1)
  end
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("LKJCholesky sample shape must be a number or table", 3)
  end
  local count = 1
  for i = 1, #shape do count = count * shape[i] end
  local samples = {}
  for index = 1, count do
    for batch = 1, #etas do samples[#samples + 1] = sample_one(etas[batch]) end
  end
  local sizes = {}
  for i = 1, #shape do sizes[i] = shape[i] end
  sizes[#sizes + 1] = #etas
  sizes[#sizes + 1] = d
  sizes[#sizes + 1] = d
  return torch.stack(samples, 1):reshape(sizes)
end

function LKJCholesky:log_prob(value)
  local torch = get_torch()
  value = as_tensor(value, "LKJCholesky value")
  local d = self.dim
  if value:dim() < 2 or value:size(-2) ~= d or value:size(-1) ~= d then
    error("LKJCholesky expects a d x d matrix", 3)
  end
  local etas, batched = self:_etas()
  local results = {}
  local dm1 = d - 1
  for batch = 1, #etas do
    local eta = etas[batch]
    local matrix = value
    if batched then
      local index = {}
      for i = 1, value:dim() - 2 do index[i] = 1 end
      matrix = value:select(1, batch)
    end
    local unnormalized = 0
    for i = 2, d do
      local diag = matrix:get(i, i)
      local order = 2 * (eta - 1) + d - i
      unnormalized = unnormalized + order * math.log(diag)
    end
    local alpha = eta + 0.5 * dm1
    local pi_constant = 0.5 * dm1 * math.log(math.pi)
    local numerator = 0
    for j = 1, dm1 do
      numerator = numerator + scalar_lgamma(alpha - 0.5 - 0.5 * (j - 1))
    end
    local multigamma = dm1 * (dm1 - 1) / 4 * math.log(math.pi) + numerator
    local normalize_term = pi_constant + multigamma - dm1 * scalar_lgamma(alpha)
    results[batch] = unnormalized - normalize_term
  end
  if not batched then
    return torch.tensor(results[1], { dtype = torch.float64 })
  end
  return torch.tensor(results, { dtype = torch.float64 })
end

function Uniform:rsample(shape) return self:sample(shape) end
function Gumbel:rsample(shape) return self:sample(shape) end
function LogNormal:rsample(shape) return self:sample(shape) end
function Independent:rsample(shape) return self:sample(shape) end
function TransformedDistribution:rsample(shape) return self:sample(shape) end
function Laplace:rsample(shape) return self:sample(shape) end
function Cauchy:rsample(shape) return self:sample(shape) end
function HalfNormal:rsample(shape) return self:sample(shape) end
function MultivariateNormal:rsample(shape) return self:sample(shape) end
function LowRankMultivariateNormal:rsample(shape)
  return self:sample(shape)
end
function Exponential:rsample(shape) return self:sample(shape) end
function HalfCauchy:rsample(shape) return self:sample(shape) end
function RelaxedBernoulli:rsample(shape) return self:sample(shape) end
function RelaxedOneHotCategorical:rsample(shape) return self:sample(shape) end
function ExpRelaxedCategorical:rsample(shape) return self:sample(shape) end
function Beta:rsample(shape) return self:sample(shape) end
function Dirichlet:rsample(shape) return self:sample(shape) end
function Gamma:rsample(shape) return self:sample(shape) end
function StudentT:rsample(shape) return self:sample(shape) end
function Weibull:rsample(shape) return self:sample(shape) end
function FisherSnedecor:rsample(shape) return self:sample(shape) end
function Kumaraswamy:rsample(shape) return self:sample(shape) end
function VonMises:rsample(shape) return self:sample(shape) end
function Pareto:rsample(shape) return self:sample(shape) end
function ContinuousBernoulli:rsample(shape) return self:sample(shape) end

local function expand_event_param(param, batch_shape, event_dims)
  local target = {}
  for i = 1, #batch_shape do target[i] = batch_shape[i] end
  for _ = 1, event_dims do target[#target + 1] = -1 end
  return param:expand(target)
end

function Normal:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Normal:expand expects a shape table", 3)
  end
  return Normal.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape))
end

function Uniform:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Uniform:expand expects a shape table", 3)
  end
  return Uniform.new(self.low:expand(batch_shape),
    self.high:expand(batch_shape))
end

function Bernoulli:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Bernoulli:expand expects a shape table", 3)
  end
  return Bernoulli.new(self.probs:expand(batch_shape))
end

function Exponential:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Exponential:expand expects a shape table", 3)
  end
  return Exponential.new(self.rate:expand(batch_shape))
end

function Laplace:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Laplace:expand expects a shape table", 3)
  end
  return Laplace.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape))
end

function Beta:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Beta:expand expects a shape table", 3)
  end
  return Beta.new(self.concentration1:expand(batch_shape),
    self.concentration0:expand(batch_shape))
end

function Gamma:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Gamma:expand expects a shape table", 3)
  end
  return Gamma.new(self.concentration:expand(batch_shape),
    self.rate:expand(batch_shape))
end

function Gumbel:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Gumbel:expand expects a shape table", 3)
  end
  return Gumbel.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape))
end

function Cauchy:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Cauchy:expand expects a shape table", 3)
  end
  return Cauchy.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape))
end

function LogNormal:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("LogNormal:expand expects a shape table", 3)
  end
  return LogNormal.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape))
end

function HalfNormal:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("HalfNormal:expand expects a shape table", 3)
  end
  return HalfNormal.new(self.scale:expand(batch_shape))
end

function HalfCauchy:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("HalfCauchy:expand expects a shape table", 3)
  end
  return HalfCauchy.new(self.scale:expand(batch_shape))
end

function Weibull:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Weibull:expand expects a shape table", 3)
  end
  return Weibull.new(self.scale:expand(batch_shape),
    self.concentration:expand(batch_shape))
end

function Pareto:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Pareto:expand expects a shape table", 3)
  end
  return Pareto.new(self.scale:expand(batch_shape),
    self.alpha:expand(batch_shape))
end

function StudentT:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("StudentT:expand expects a shape table", 3)
  end
  return StudentT.new(self.df:expand(batch_shape))
end

function Chi2:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Chi2:expand expects a shape table", 3)
  end
  return Chi2.new(self.df:expand(batch_shape))
end

function Geometric:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Geometric:expand expects a shape table", 3)
  end
  return Geometric.new(self.probs:expand(batch_shape))
end

function NegativeBinomial:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("NegativeBinomial:expand expects a shape table", 3)
  end
  return NegativeBinomial.new(self.total_count:expand(batch_shape),
    self.probs:expand(batch_shape))
end

function Poisson:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Poisson:expand expects a shape table", 3)
  end
  return Poisson.new(self.rate:expand(batch_shape))
end

function ContinuousBernoulli:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("ContinuousBernoulli:expand expects a shape table", 3)
  end
  return ContinuousBernoulli.new(self.probs:expand(batch_shape))
end

function Binomial:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Binomial:expand expects a shape table", 3)
  end
  return Binomial.new(self.total_count:expand(batch_shape),
    self.probs:expand(batch_shape))
end

function FisherSnedecor:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("FisherSnedecor:expand expects a shape table", 3)
  end
  return FisherSnedecor.new(self.df1:expand(batch_shape),
    self.df2:expand(batch_shape))
end

function Kumaraswamy:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Kumaraswamy:expand expects a shape table", 3)
  end
  return Kumaraswamy.new(self.concentration1:expand(batch_shape),
    self.concentration0:expand(batch_shape))
end

function VonMises:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("VonMises:expand expects a shape table", 3)
  end
  return VonMises.new(self.loc:expand(batch_shape),
    self.concentration:expand(batch_shape))
end

function RelaxedBernoulli:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("RelaxedBernoulli:expand expects a shape table", 3)
  end
  return RelaxedBernoulli.new(self.temperature:expand(batch_shape),
    self.probs:expand(batch_shape))
end


function Multinomial:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Multinomial:expand expects a shape table", 3)
  end
  return Multinomial.new(expand_event_param(self.total_count, batch_shape, 0),
    expand_event_param(self.probs, batch_shape, 1))
end

function RelaxedOneHotCategorical:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("RelaxedOneHotCategorical:expand expects a shape table", 3)
  end
  return RelaxedOneHotCategorical.new(
    expand_event_param(self.temperature, batch_shape, 0),
    expand_event_param(self.probs, batch_shape, 1))
end

function LogisticNormal:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("LogisticNormal:expand expects a shape table", 3)
  end
  return LogisticNormal.new(
    expand_event_param(self.loc, batch_shape, 1),
    expand_event_param(self.scale, batch_shape, 1))
end

function Categorical:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Categorical:expand expects a shape table", 3)
  end
  return Categorical.new(expand_event_param(self.probs, batch_shape, 1))
end

function OneHotCategorical:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("OneHotCategorical:expand expects a shape table", 3)
  end
  return OneHotCategorical.new(
    expand_event_param(self.probs, batch_shape, 1))
end

function OneHotCategoricalStraightThrough:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("OneHotCategoricalStraightThrough:expand expects a shape table", 3)
  end
  return OneHotCategoricalStraightThrough.new(
    expand_event_param(self.probs, batch_shape, 1))
end

function Dirichlet:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Dirichlet:expand expects a shape table", 3)
  end
  return Dirichlet.new(expand_event_param(self.concentration, batch_shape, 1))
end

function ExpRelaxedCategorical:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("ExpRelaxedCategorical:expand expects a shape table", 3)
  end
  return ExpRelaxedCategorical.new(
    expand_event_param(self.temperature, batch_shape, 0),
    expand_event_param(self.probs, batch_shape, 1))
end

-- Generalized Pareto ---------------------------------------------------------

local GeneralizedPareto = {}
GeneralizedPareto.__index = GeneralizedPareto
GeneralizedPareto.__name = "GeneralizedPareto"

function GeneralizedPareto.new(loc, scale, concentration)
  local torch = get_torch()
  loc = as_tensor(loc, "GeneralizedPareto loc")
  scale = as_tensor(scale, "GeneralizedPareto scale")
  concentration = as_tensor(concentration,
    "GeneralizedPareto concentration")
  if scale:min():item() <= 0 then
    error("GeneralizedPareto scale must be positive", 3)
  end
  return setmetatable({ loc = loc, scale = scale,
    concentration = concentration }, GeneralizedPareto)
end

function GeneralizedPareto:_z(value)
  return as_tensor(value, "GeneralizedPareto value"):sub(self.loc)
    :div(self.scale)
end

function GeneralizedPareto:rsample(shape)
  local torch = get_torch()
  local target = distribution_sample_shape(shape, self.loc:sizes())
  local uniform = torch.rand(target, { dtype = self.loc:dtype() })
  return self:icdf(uniform)
end
GeneralizedPareto.sample = GeneralizedPareto.rsample

function GeneralizedPareto:log_prob(value)
  local torch = get_torch()
  local z = self:_z(value)
  if z:min():item() < 0 then
    error("GeneralizedPareto support requires value >= loc", 3)
  end
  local conc = self.concentration
  local equal_zero = conc:eq(0)
  local safe = torch.where(equal_zero, torch.ones_like(conc), conc)
  local nonzero = safe:reciprocal():add(1):mul(
    safe:mul(z):add(1):log())
  local term = torch.where(equal_zero, z, nonzero)
  return self.scale:log():neg():sub(term)
end

function GeneralizedPareto:cdf(value)
  local torch = get_torch()
  local z = self:_z(value)
  if z:min():item() < 0 then
    error("GeneralizedPareto support requires value >= loc", 3)
  end
  local conc = self.concentration
  local equal_zero = conc:eq(0)
  local safe = torch.where(equal_zero, torch.ones_like(conc), conc)
  local base = safe:mul(z):add(1)
  local nonzero = torch.ones_like(base):sub(
    base:pow(safe:reciprocal():neg()))
  local zero = torch.exp(z:neg()):neg():add(1)
  return torch.where(equal_zero, zero, nonzero)
end

function GeneralizedPareto:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "GeneralizedPareto quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("GeneralizedPareto icdf expects quantiles in [0, 1]", 3)
  end
  local conc = self.concentration
  local equal_zero = conc:eq(0)
  local safe = torch.where(equal_zero, torch.ones_like(conc), conc)
  local one_minus = value:neg():add(1)
  local nonzero = one_minus:pow(safe:neg()):sub(1):div(safe)
  local zero = one_minus:log():neg()
  local scaled = torch.where(equal_zero, zero, nonzero)
  return self.loc:add(self.scale:mul(scaled))
end

function GeneralizedPareto:mean()
  local torch = get_torch()
  local conc = self.concentration
  local finite = self.loc:add(self.scale:div(conc:neg():add(1)))
  local mask = conc:lt(1)
  return torch.where(mask, finite,
    torch.full_like(finite, math.huge))
end

function GeneralizedPareto:variance()
  local torch = get_torch()
  local conc = self.concentration
  local one_minus = conc:neg():add(1)
  local finite = self.scale:pow(2):div(
    one_minus:pow(2):mul(conc:mul(-2):add(1)))
  local mask = conc:lt(0.5)
  return torch.where(mask, finite,
    torch.full_like(finite, math.huge))
end

function GeneralizedPareto:entropy()
  return self.scale:log():add(self.concentration):add(1)
end

function GeneralizedPareto:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("GeneralizedPareto:expand expects a shape table", 3)
  end
  return GeneralizedPareto.new(self.loc:expand(batch_shape),
    self.scale:expand(batch_shape),
    self.concentration:expand(batch_shape))
end

M.GeneralizedPareto = function(loc, scale, concentration)
  return GeneralizedPareto.new(loc, scale, concentration)
end

-- Inverse Gamma --------------------------------------------------------------

local InverseGamma = {}
InverseGamma.__index = InverseGamma
InverseGamma.__name = "InverseGamma"

function InverseGamma.new(concentration, rate)
  local base = Gamma.new(concentration, rate)
  local transform = transforms.PowerTransform(-1)
  local dist = TransformedDistribution.new(base, { transform })
  return setmetatable({
    concentration = base.concentration,
    rate = base.rate,
    base_distribution = base,
    transform = transform,
    dist = dist,
  }, InverseGamma)
end

function InverseGamma:sample(shape)
  return self.transform.forward(self.base_distribution:sample(shape))
end
InverseGamma.rsample = InverseGamma.sample

function InverseGamma:log_prob(value)
  return self.dist:log_prob(value)
end

function InverseGamma:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "InverseGamma value")
  return self.base_distribution:cdf(value:reciprocal()):neg():add(1)
end

function InverseGamma:mean()
  local torch = get_torch()
  local result = self.rate:div(self.concentration:sub(1))
  return torch.where(self.concentration:gt(1), result,
    torch.full_like(result, math.huge))
end

function InverseGamma:variance()
  local torch = get_torch()
  local result = self.rate:pow(2):div(
    self.concentration:sub(1):pow(2):mul(self.concentration:sub(2)))
  return torch.where(self.concentration:gt(2), result,
    torch.full_like(result, math.huge))
end

function InverseGamma:mode()
  return self.rate:div(self.concentration:add(1))
end

function InverseGamma:entropy()
  local torch = get_torch()
  return self.concentration:add(self.rate:log())
    :add(torch.lgamma(self.concentration))
    :sub(self.concentration:add(1):mul(torch.digamma(self.concentration)))
end

function InverseGamma:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("InverseGamma:expand expects a shape table", 3)
  end
  return InverseGamma.new(self.concentration:expand(batch_shape),
    self.rate:expand(batch_shape))
end

M.InverseGamma = function(concentration, rate)
  return InverseGamma.new(concentration, rate)
end

-- Constraints and transform_to ----------------------------------------------

local constraints = {}

local function constraint(name, check, event_dim, is_discrete)
  local wrapped = function(a, b)
    local value = b
    if value == nil then value = a end
    return check(value)
  end
  return { __name = name, check = wrapped, event_dim = event_dim or 0,
    is_discrete = is_discrete or false }
end

local function bool_ones(value)
  local torch = get_torch()
  local sizes = value:sizes()
  if #sizes == 0 then
    return value:eq(value):to("bool")
  end
  return torch.ones(sizes, { dtype = torch.bool })
end

constraints.real = constraint("real", function(value)
  return bool_ones(value)
end)
constraints.real_vector = constraint("real_vector", function(value)
  return bool_ones(value:sum(-1))
end, 1)
constraints.positive = constraint("positive", function(value)
  return value:gt(0)
end)
constraints.nonnegative = constraint("nonnegative", function(value)
  return value:ge(0)
end)
constraints.unit_interval = constraint("unit_interval", function(value)
  return value:ge(0):logical_and(value:le(1))
end)
constraints.boolean = constraint("boolean", function(value)
  return value:eq(0):logical_or(value:eq(1))
end, 0, true)
constraints.simplex = constraint("simplex", function(value)
  return value:ge(0):all(-1):logical_and(
    value:sum(-1):sub(1):abs():lt(1e-6))
end, 1)
constraints.corr_cholesky = constraint("corr_cholesky", function(value)
  local torch = get_torch()
  if value:dim() < 2 or value:size(-2) ~= value:size(-1) then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local diff = value:sub(value:tril())
  if diff:abs():max():item() > 1e-6 then
    return torch.tensor(false, { dtype = torch.bool })
  end
  if value:diagonal():min():item() <= 0 then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local norms = value:pow(2):sum(-1):sqrt()
  return torch.tensor(norms:sub(1):abs():max():item() < 1e-6,
    { dtype = torch.bool })
end, 2)
constraints.lower_cholesky = constraint("lower_cholesky", function(value)
  local torch = get_torch()
  if value:dim() < 2 or value:size(-2) ~= value:size(-1) then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local diff = value:sub(value:tril())
  if diff:abs():max():item() > 1e-6 then
    return torch.tensor(false, { dtype = torch.bool })
  end
  return torch.tensor(value:diagonal():min():item() > 0,
    { dtype = torch.bool })
end, 2)
constraints.dependent = constraint("dependent", function(value)
  return bool_ones(value)
end)
constraints.dependent_property = function()
  return constraints.dependent
end
constraints.one_hot = constraint("one_hot", function(value)
  return value:ge(0):logical_and(value:le(1)):all(-1):logical_and(
    value:sum(-1):sub(1):abs():lt(1e-6))
end, 1)
constraints.multinomial = constraint("multinomial", function(value)
  return value:eq(value:trunc()):all(-1):logical_and(
    value:ge(0):all(-1))
end, 1, true)
constraints.nonnegative_integer = constraint("nonnegative_integer",
  function(value)
    return value:eq(value:trunc()):logical_and(value:ge(0))
  end, 0, true)
constraints.positive_integer = constraint("positive_integer",
  function(value)
    return value:eq(value:trunc()):logical_and(value:gt(0))
  end, 0, true)
constraints.square = constraint("square", function(value)
  local torch = get_torch()
  local sizes = value:sizes()
  local ok = #sizes >= 2 and sizes[#sizes - 1] == sizes[#sizes]
  local prefix = {}
  for i = 1, #sizes - 2 do prefix[#prefix + 1] = sizes[i] end
  if #prefix == 0 then
    return torch.tensor(ok, { dtype = torch.bool })
  end
  if ok then return torch.ones(prefix, { dtype = torch.bool }) end
  return torch.zeros(prefix, { dtype = torch.bool })
end, 2)
constraints.symmetric = constraint("symmetric", function(value)
  local torch = get_torch()
  if value:dim() < 2 or value:size(-2) ~= value:size(-1) then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local diff = value:sub(value:transpose(value:dim() - 1, value:dim()))
  return diff:abs():max():item() < 1e-6
end, 2)
constraints.positive_definite = constraint("positive_definite", function(value)
  local torch = get_torch()
  if value:dim() < 2 or value:size(-2) ~= value:size(-1) then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local rank = value:dim()
  local diff = value:sub(value:transpose(rank - 1, rank))
  if diff:abs():max():item() > 1e-6 then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local eigenvalues = torch.linalg.eigvalsh(value)
  return torch.tensor(eigenvalues:min():item() > 0,
    { dtype = torch.bool })
end, 2)
constraints.positive_semidefinite =
  constraint("positive_semidefinite", function(value)
    local torch = get_torch()
    if value:dim() < 2 or value:size(-2) ~= value:size(-1) then
      return torch.tensor(false, { dtype = torch.bool })
    end
    local rank = value:dim()
    local diff = value:sub(value:transpose(rank - 1, rank))
    if diff:abs():max():item() > 1e-6 then
      return torch.tensor(false, { dtype = torch.bool })
    end
    local eigenvalues = torch.linalg.eigvalsh(value)
    return torch.tensor(eigenvalues:min():item() >= -1e-6,
      { dtype = torch.bool })
  end, 2)
local function bounded_constraint(name, check, lower, upper, event_dim,
    is_discrete)
  local result = constraint(name, check, event_dim, is_discrete)
  result.lower = lower
  result.upper = upper
  return result
end
constraints.integer_interval = function(lower, upper)
  return bounded_constraint("integer_interval", function(value)
    local integer = value:eq(value:trunc())
    return integer:logical_and(value:ge(lower)):logical_and(value:le(upper))
  end, lower, upper, 0, true)
end
constraints.interval = function(lower, upper)
  return bounded_constraint("interval", function(value)
    return value:ge(lower):logical_and(value:le(upper))
  end, lower, upper)
end
constraints.half_open_interval = function(lower, upper)
  return bounded_constraint("half_open_interval", function(value)
    return value:ge(lower):logical_and(value:lt(upper))
  end, lower, upper)
end
constraints.greater_than = function(lower)
  return bounded_constraint("greater_than", function(value)
    return value:gt(lower)
  end, lower, nil)
end
constraints.greater_than_eq = function(lower)
  return bounded_constraint("greater_than_eq", function(value)
    return value:ge(lower)
  end, lower, nil)
end
constraints.less_than = function(upper)
  return bounded_constraint("less_than", function(value)
    return value:lt(upper)
  end, nil, upper)
end
constraints.independent = function(base, ndims)
  return {
    __name = "independent",
    base = base,
    reinterpreted_batch_ndims = ndims,
    event_dim = (base.event_dim or 0) + ndims,
    check = function(a, b)
      local value = b ~= nil and b or a
      return base:check(value)
    end,
  }
end
constraints.lower_triangular = constraint("lower_triangular", function(value)
  local torch = get_torch()
  if value:dim() < 2 then
    return torch.tensor(false, { dtype = torch.bool })
  end
  local difference = value:sub(value:tril())
  return difference:abs():max():item() < 1e-6
end, 2)
constraints.is_dependent = function(constraint_value)
  if type(constraint_value) ~= "table" then return false end
  return constraint_value == constraints.dependent or
    constraint_value.__name == "dependent"
end
constraints.cat = function(cseq, dim, lengths)
  if type(cseq) ~= "table" or #cseq == 0 then
    error("constraints.cat expects a non-empty constraint list", 3)
  end
  dim = dim or 1
  local inferred = {}
  if lengths == nil then
    for i = 1, #cseq do inferred[i] = 1 end
    lengths = inferred
  end
  if #lengths ~= #cseq then
    error("constraints.cat lengths must match the constraint list", 3)
  end
  local event_dim = 0
  local discrete = false
  for _, item in ipairs(cseq) do
    if type(item) ~= "table" or item.check == nil then
      error("constraints.cat expects constraints", 3)
    end
    event_dim = math.max(event_dim, item.event_dim or 0)
    if item.is_discrete then discrete = true end
  end
  local wrapped = constraint("cat", function(value)
    local torch = get_torch()
    local rank = value:dim()
    local d = dim
    if d < 0 then d = rank + d + 1 end
    if d < 1 or d > rank then
      error("constraints.cat dim out of range", 3)
    end
    local checks = {}
    local start = 1
    for index = 1, #cseq do
      local length = lengths[index]
      local piece = value:narrow(d, start, length)
      checks[index] = cseq[index]:check(piece)
      start = start + length
    end
    return torch.cat(checks, d)
  end, event_dim, discrete)
  wrapped.cseq = cseq
  wrapped.dim = dim
  wrapped.lengths = lengths
  return wrapped
end
constraints.stack = function(cseq, dim)
  if type(cseq) ~= "table" or #cseq == 0 then
    error("constraints.stack expects a non-empty constraint list", 3)
  end
  dim = dim or 1
  local event_dim = 0
  local discrete = false
  for _, item in ipairs(cseq) do
    if type(item) ~= "table" or item.check == nil then
      error("constraints.stack expects constraints", 3)
    end
    event_dim = math.max(event_dim, item.event_dim or 0)
    if item.is_discrete then discrete = true end
  end
  local wrapped = constraint("stack", function(value)
    local torch = get_torch()
    local rank = value:dim()
    local d = dim
    if d < 0 then d = rank + d + 1 end
    if d < 1 or d > rank then
      error("constraints.stack dim out of range", 3)
    end
    local checks = {}
    for index = 1, value:size(d) do
      local piece = value:select(d, index)
      local item = cseq[index] or cseq[#cseq]
      checks[index] = item:check(piece)
    end
    return torch.stack(checks, d)
  end, event_dim, discrete)
  wrapped.cseq = cseq
  wrapped.dim = dim
  return wrapped
end
constraints.MixtureSameFamilyConstraint = function(base)
  if type(base) ~= "table" or base.check == nil then
    error("MixtureSameFamilyConstraint expects a constraint", 3)
  end
  local event_dim = base.event_dim or 0
  return constraint("MixtureSameFamilyConstraint", function(value)
    local torch = get_torch()
    if value:dim() < event_dim then
      error("MixtureSameFamilyConstraint expects enough dimensions", 3)
    end
    local position = value:dim() - event_dim + 1
    local unsqueezed = value:unsqueeze(position)
    local result = base:check(unsqueezed)
    if result:dim() > 0 then result = result:all(result:dim()) end
    return result
  end, event_dim, base.is_discrete or false)
end

local function affine_exp_transform(lower)
  local torch = get_torch()
  local exp = transforms.ExpTransform()
  local affine = transforms.AffineTransform(lower, 1)
  return {
    forward = function(x) return affine.forward(exp.forward(x)) end,
    inverse = function(y) return exp.inverse(affine.inverse(y)) end,
    log_abs_det_jacobian = function(x)
      return exp.log_abs_det_jacobian(x)
        :add(affine.log_abs_det_jacobian(exp.forward(x)))
    end,
  }
end

local function affine_sigmoid_transform(lower, upper)
  local torch = get_torch()
  local sigmoid = transforms.SigmoidTransform()
  local width
  if torch.is_tensor(lower) then
    width = torch.is_tensor(upper) and upper:sub(lower) or
      upper - lower:item()
  elseif torch.is_tensor(upper) then
    width = upper:sub(lower)
  else
    width = upper - lower
  end
  local affine = transforms.AffineTransform(lower, width)
  return {
    forward = function(x) return affine.forward(sigmoid.forward(x)) end,
    inverse = function(y) return sigmoid.inverse(affine.inverse(y)) end,
    log_abs_det_jacobian = function(x)
      return sigmoid.log_abs_det_jacobian(x)
        :add(affine.log_abs_det_jacobian(sigmoid.forward(x)))
    end,
  }
end

local function transform_to(constraint_value)
  if type(constraint_value) ~= "table" then
    error("transform_to expects a constraint", 3)
  end
  local name = constraint_value.__name
  if name == "real" or name == "real_vector" then
    return transforms.IdentityTransform()
  elseif name == "positive" or name == "nonnegative" then
    return transforms.ExpTransform()
  elseif name == "unit_interval" then
    return transforms.SigmoidTransform()
  elseif name == "simplex" then
    return transforms.StickBreakingTransform()
  elseif name == "corr_cholesky" then
    return transforms.CorrCholeskyTransform()
  elseif name == "lower_cholesky" then
    return transforms.LowerCholeskyTransform()
  elseif name == "greater_than" or name == "greater_than_eq" then
    return affine_exp_transform(constraint_value.lower or 0)
  elseif name == "interval" or name == "half_open_interval" then
    return affine_sigmoid_transform(constraint_value.lower or 0,
      constraint_value.upper or 1)
  elseif name == "positive_definite" then
    return transforms.PositiveDefiniteTransform()
  elseif name == "less_than" then
    local upper = constraint_value.upper or 0
    return transforms.ComposeTransform({
      transforms.ExpTransform(),
      transforms.AffineTransform(upper, -1),
    })
  elseif name == "independent" then
    return transforms.IndependentTransform(transform_to(constraint_value.base),
      constraint_value.reinterpreted_batch_ndims or 0)
  elseif name == "cat" then
    local list = {}
    for i = 1, #constraint_value.cseq do
      list[i] = transform_to(constraint_value.cseq[i])
    end
    return transforms.CatTransform(list, constraint_value.dim,
      constraint_value.lengths)
  elseif name == "stack" then
    local list = {}
    for i = 1, #constraint_value.cseq do
      list[i] = transform_to(constraint_value.cseq[i])
    end
    return transforms.StackTransform(list, constraint_value.dim)
  end
  error("transform_to: unsupported constraint " .. tostring(name), 3)
end

local function biject_to(constraint_value)
  return transform_to(constraint_value)
end

local utils = {}

local function probability_epsilon(dtype)
  if dtype == "float64" or dtype == "double" then
    return 2.220446049250313e-16
  elseif dtype == "float16" or dtype == "half" then
    return 0.0009765625
  end
  return 1.1920928955078125e-7
end

function utils.clamp_probs(probs)
  local torch = get_torch()
  probs = as_tensor(probs, "probs")
  local eps = probability_epsilon(probs:dtype())
  return probs:clamp(eps, 1 - eps)
end

function utils.probs_to_logits(probs, is_binary)
  probs = as_tensor(probs, "probs")
  local clamped = utils.clamp_probs(probs)
  if is_binary then
    return clamped:log():sub(clamped:neg():add(1):log())
  end
  return clamped:log()
end

function utils.logits_to_probs(logits, is_binary)
  local torch = get_torch()
  logits = as_tensor(logits, "logits")
  if is_binary then
    return torch.sigmoid(logits)
  end
  return torch.softmax(logits, logits:dim())
end

function utils.broadcast_all(...)
  local torch = get_torch()
  local values = { ... }
  local tensors = {}
  local target = {}
  for i = 1, #values do
    tensors[i] = as_tensor(values[i], "broadcast value")
    if i == 1 then
      local sizes = tensors[i]:sizes()
      for j = 1, #sizes do target[j] = sizes[j] end
    else
      target = torch.broadcast_shapes(target, tensors[i]:sizes())
    end
  end
  local result = {}
  for i = 1, #tensors do
    result[i] = tensors[i]:expand(target)
  end
  return result
end

function utils.tril_indices(row, col, offset)
  local torch = get_torch()
  return torch.tril_indices(row, col, offset)
end

function utils._sum_rightmost(value, dim)
  value = as_tensor(value, "value")
  dim = dim or 0
  if type(dim) ~= "number" or dim < 0 or dim % 1 ~= 0 then
    error("_sum_rightmost dim must be a non-negative integer", 3)
  end
  if dim > value:dim() then
    error("_sum_rightmost dim exceeds tensor rank", 3)
  end
  for _ = 1, dim do
    value = value:sum(value:dim(), true)
  end
  return value
end

function utils._standard_normal(shape, dtype)
  local torch = get_torch()
  if type(shape) == "number" then shape = { shape } end
  if type(shape) ~= "table" then
    error("_standard_normal shape must be a number or table", 3)
  end
  local options = {}
  if dtype ~= nil then options.dtype = dtype end
  return torch.randn(shape, options)
end

function utils.tril_matrix_to_vec(matrix, diagonal)
  local torch = get_torch()
  matrix = as_tensor(matrix, "matrix")
  if matrix:dim() ~= 2 or matrix:size(1) ~= matrix:size(2) then
    error("tril_matrix_to_vec expects a square matrix", 3)
  end
  diagonal = diagonal or 0
  local n = matrix:size(1)
  local values = {}
  local count = 0
  for i = 1, n do
    for j = 1, n do
      if j <= i + diagonal then
        count = count + 1
        values[count] = matrix:get(i, j)
      end
    end
  end
  return torch.tensor(values, { dtype = matrix:dtype() })
end

local function tril_vector_length(n, diagonal)
  local count = 0
  for i = 1, n do
    for j = 1, n do
      if j <= i + diagonal then count = count + 1 end
    end
  end
  return count
end

function utils.vec_to_tril_matrix(vector, diagonal)
  local torch = get_torch()
  vector = as_tensor(vector, "vector")
  if vector:dim() ~= 1 then
    error("vec_to_tril_matrix expects a 1-D tensor", 3)
  end
  diagonal = diagonal or 0
  local total = vector:numel()
  local n = nil
  for candidate = 0, total + 1 do
    if tril_vector_length(candidate, diagonal) == total then
      n = candidate
      break
    end
  end
  if n == nil then
    error("vec_to_tril_matrix could not infer matrix size", 3)
  end
  local result = torch.zeros(n, n, { dtype = vector:dtype() })
  local index = 1
  for i = 1, n do
    for j = 1, n do
      if j <= i + diagonal then
        result:set(i, j, vector:get(index))
        index = index + 1
      end
    end
  end
  return result
end

M.utils = utils
M.constraints = constraints
M.transform_to = transform_to
M.biject_to = biject_to
M.register_kl = register_kl

local function enumerate_support_tensor(values, batch_shape, expand)
  local target_shape = { values:size(1) }
  local view_shape = { values:size(1) }
  for i = 1, #batch_shape do
    target_shape[#target_shape + 1] = batch_shape[i]
    view_shape[#view_shape + 1] = 1
  end
  local reshaped = values:reshape(unpack(view_shape))
  if expand == false then return reshaped end
  return reshaped:expand(target_shape)
end

function Bernoulli:enumerate_support(expand)
  local torch = get_torch()
  local values = torch.tensor({ 0, 1 }, { dtype = self.probs:dtype() })
  return enumerate_support_tensor(values, self:batch_shape(), expand)
end

function Binomial:enumerate_support(expand)
  local torch = get_torch()
  local maximum = self.total_count:max():item()
  local minimum = self.total_count:min():item()
  if maximum ~= minimum then
    error("Binomial enumerate_support requires homogeneous total_count", 3)
  end
  local values = torch.arange(0, maximum + 1, 1,
    { dtype = self.total_count:dtype() })
  return enumerate_support_tensor(values, self:batch_shape(), expand)
end

function Categorical:enumerate_support(expand)
  local torch = get_torch()
  local classes = self.probs:size(self.probs:dim())
  local values = torch.arange(1, classes + 1, 1,
    { dtype = torch.int64 })
  return enumerate_support_tensor(values, self:batch_shape(), expand)
end

function OneHotCategorical:enumerate_support(expand)
  local torch = get_torch()
  local classes = self.probs:size(self.probs:dim())
  local values = torch.eye(classes, classes, { dtype = self.probs:dtype() })
  local batch_shape = self:batch_shape()
  local view_shape = { classes }
  local target_shape = { classes }
  for i = 1, #batch_shape do
    view_shape[#view_shape + 1] = 1
    target_shape[#target_shape + 1] = batch_shape[i]
  end
  view_shape[#view_shape + 1] = classes
  target_shape[#target_shape + 1] = classes
  local reshaped = values:reshape(unpack(view_shape))
  if expand == false then return reshaped end
  return reshaped:expand(target_shape)
end

function OneHotCategoricalStraightThrough:rsample(shape)
  local samples = self:sample(shape)
  local probs = self.probs
  local detached = probs:detach()
  return samples:add(probs:sub(detached))
end

function Normal:support() return constraints.real end
local function broadcast_batch_shape(first, second)
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(first:sizes(), second:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end

function Normal:batch_shape()
  return broadcast_batch_shape(self.loc, self.scale)
end
function Normal:event_shape() return {} end

function Uniform:support()
  return constraints.interval(self.low, self.high)
end
function Uniform:batch_shape()
  return broadcast_batch_shape(self.low, self.high)
end
function Uniform:event_shape() return {} end

function Bernoulli:support() return constraints.boolean end
function Bernoulli:batch_shape()
  local sizes = self.probs:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Bernoulli:event_shape() return {} end

function Exponential:support() return constraints.positive end
function Exponential:batch_shape()
  local sizes = self.rate:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Exponential:event_shape() return {} end

function Gamma:support() return constraints.positive end
function Gamma:batch_shape()
  return broadcast_batch_shape(self.concentration, self.rate)
end
function Gamma:event_shape() return {} end

function Beta:support() return constraints.unit_interval end
function Beta:batch_shape()
  return broadcast_batch_shape(self.concentration1, self.concentration0)
end
function Beta:event_shape() return {} end

function Cauchy:support() return constraints.real end
function Cauchy:batch_shape()
  return broadcast_batch_shape(self.loc, self.scale)
end
function Cauchy:event_shape() return {} end

function Laplace:support() return constraints.real end
function Laplace:batch_shape()
  return broadcast_batch_shape(self.loc, self.scale)
end
function Laplace:event_shape() return {} end

function LogNormal:support() return constraints.positive end
function LogNormal:batch_shape()
  return broadcast_batch_shape(self.loc, self.scale)
end
function LogNormal:event_shape() return {} end

function Gumbel:support() return constraints.real end
function Gumbel:batch_shape()
  return broadcast_batch_shape(self.loc, self.scale)
end
function Gumbel:event_shape() return {} end

function HalfNormal:support() return constraints.positive end
function HalfNormal:batch_shape()
  local sizes = self.scale:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function HalfNormal:event_shape() return {} end

function HalfCauchy:support() return constraints.positive end
function HalfCauchy:batch_shape()
  local sizes = self.scale:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function HalfCauchy:event_shape() return {} end

function Weibull:support() return constraints.positive end
function Weibull:batch_shape()
  return broadcast_batch_shape(self.scale, self.concentration)
end
function Weibull:event_shape() return {} end

function Pareto:support()
  return constraints.greater_than_eq(self.scale)
end
function Pareto:batch_shape()
  return broadcast_batch_shape(self.scale, self.alpha)
end
function Pareto:event_shape() return {} end

function StudentT:support() return constraints.real end
function StudentT:batch_shape()
  local sizes = self.df:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function StudentT:event_shape() return {} end

function Chi2:support() return constraints.positive end
function Chi2:batch_shape()
  local sizes = self.df:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Chi2:event_shape() return {} end

function Geometric:support() return constraints.nonnegative_integer end
function Geometric:batch_shape()
  local sizes = self.probs:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Geometric:event_shape() return {} end

function Poisson:support() return constraints.nonnegative_integer end
function Poisson:batch_shape()
  local sizes = self.rate:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Poisson:event_shape() return {} end

function NegativeBinomial:support() return constraints.nonnegative_integer end
function NegativeBinomial:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.total_count:sizes(),
    self.probs:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function NegativeBinomial:event_shape() return {} end

function ContinuousBernoulli:support() return constraints.unit_interval end
function ContinuousBernoulli:batch_shape()
  local sizes = self.probs:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function ContinuousBernoulli:event_shape() return {} end

local function distribution_batch_prefix(tensor, event_dims)
  local sizes = tensor:sizes()
  local copy = {}
  for i = 1, #sizes - (event_dims or 0) do copy[i] = sizes[i] end
  return copy
end

local function distribution_event_suffix(tensor, event_dims)
  local sizes = tensor:sizes()
  local copy = {}
  for i = #sizes - (event_dims or 0) + 1, #sizes do
    copy[#copy + 1] = sizes[i]
  end
  return copy
end

function Categorical:support()
  return constraints.integer_interval(1,
    self.probs:size(self.probs:dim()))
end
function Categorical:batch_shape()
  return distribution_batch_prefix(self.probs, 1)
end
function Categorical:event_shape() return {} end

function OneHotCategorical:support() return constraints.one_hot end
function OneHotCategorical:batch_shape()
  return distribution_batch_prefix(self.probs, 1)
end
function OneHotCategorical:event_shape()
  return distribution_event_suffix(self.probs, 1)
end

function Dirichlet:support() return constraints.simplex end
function Dirichlet:batch_shape()
  return distribution_batch_prefix(self.concentration, 1)
end
function Dirichlet:event_shape()
  return distribution_event_suffix(self.concentration, 1)
end

function Multinomial:support() return constraints.multinomial end
function Multinomial:batch_shape()
  return distribution_batch_prefix(self.probs, 1)
end
function Multinomial:event_shape()
  return distribution_event_suffix(self.probs, 1)
end

function Binomial:support()
  return constraints.integer_interval(0, self.total_count:max())
end
function Binomial:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.total_count:sizes(),
    self.probs:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Binomial:event_shape() return {} end

function Normal:survival_function(value)
  value = as_tensor(value, "Normal value")
  return self:cdf(value:neg())
end
function Normal:log_survival_function(value)
  local torch = get_torch()
  local z = as_tensor(value, "Normal value"):sub(self.loc):div(self.scale)
  return torch.special.log_ndtr(z:neg())
end

function Exponential:survival_function(value)
  local torch = get_torch()
  value = as_tensor(value, "Exponential value")
  return self.rate:mul(value):neg():clamp_max(0):exp()
end
function Exponential:log_survival_function(value)
  value = as_tensor(value, "Exponential value")
  return self.rate:mul(value):neg():clamp_max(0)
end

local function generic_log_survival(dist, value)
  local survival = dist:survival_function(value)
  return survival:clamp_min(1e-300):log()
end

local function generic_survival(dist, value)
  return dist:cdf(value):neg():add(1)
end

function Uniform:survival_function(value)
  value = as_tensor(value, "Uniform value")
  return self.high:sub(value):div(self.high:sub(self.low)):clamp(0, 1)
end
function Uniform:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Uniform value"))
end

function Cauchy:survival_function(value)
  return generic_survival(self, as_tensor(value, "Cauchy value"))
end
function Cauchy:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Cauchy value"))
end

function Laplace:survival_function(value)
  return generic_survival(self, as_tensor(value, "Laplace value"))
end
function Laplace:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Laplace value"))
end

function Gamma:survival_function(value)
  local torch = get_torch()
  value = as_tensor(value, "Gamma value")
  return torch.special.gammaincc(self.concentration, self.rate:mul(value))
end
function Gamma:log_survival_function(value)
  local sf = self:survival_function(value)
  return sf:clamp_min(1e-300):log()
end

function Beta:survival_function(value)
  return generic_survival(self, as_tensor(value, "Beta value"))
end
function Beta:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Beta value"))
end

function Chi2:survival_function(value)
  local torch = get_torch()
  value = as_tensor(value, "Chi2 value")
  return torch.special.gammaincc(self.df:div(2), value:div(2))
end
function Chi2:log_survival_function(value)
  local sf = self:survival_function(value)
  return sf:clamp_min(1e-300):log()
end

function LogNormal:survival_function(value)
  return generic_survival(self, as_tensor(value, "LogNormal value"))
end
function LogNormal:log_survival_function(value)
  local torch = get_torch()
  value = as_tensor(value, "LogNormal value")
  local z = value:log():sub(self.loc):div(self.scale)
  return torch.special.log_ndtr(z:neg())
end

function Weibull:survival_function(value)
  local log_sf = self:log_survival_function(value)
  return log_sf:exp()
end
function Weibull:log_survival_function(value)
  local torch = get_torch()
  value = as_tensor(value, "Weibull value")
  local ratio = value:clamp_min(0):div(self.scale)
  return ratio:pow(self.concentration):neg()
end

function Pareto:survival_function(value)
  return generic_survival(self, as_tensor(value, "Pareto value"))
end
function Pareto:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Pareto value"))
end

function FisherSnedecor:survival_function(value)
  return generic_survival(self, as_tensor(value, "FisherSnedecor value"))
end
function FisherSnedecor:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "FisherSnedecor value"))
end

function Kumaraswamy:survival_function(value)
  return generic_survival(self, as_tensor(value, "Kumaraswamy value"))
end
function Kumaraswamy:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Kumaraswamy value"))
end

function Gumbel:survival_function(value)
  return generic_survival(self, as_tensor(value, "Gumbel value"))
end
function Gumbel:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Gumbel value"))
end

function HalfNormal:survival_function(value)
  return generic_survival(self, as_tensor(value, "HalfNormal value"))
end
function HalfNormal:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "HalfNormal value"))
end

function HalfCauchy:survival_function(value)
  return generic_survival(self, as_tensor(value, "HalfCauchy value"))
end
function HalfCauchy:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "HalfCauchy value"))
end

function StudentT:survival_function(value)
  return generic_survival(self, as_tensor(value, "StudentT value"))
end
function StudentT:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "StudentT value"))
end

function ContinuousBernoulli:survival_function(value)
  return generic_survival(self, as_tensor(value, "ContinuousBernoulli value"))
end
function ContinuousBernoulli:log_survival_function(value)
  return generic_log_survival(self,
    as_tensor(value, "ContinuousBernoulli value"))
end

function GeneralizedPareto:survival_function(value)
  return generic_survival(self, as_tensor(value, "GeneralizedPareto value"))
end
function GeneralizedPareto:log_survival_function(value)
  return generic_log_survival(self,
    as_tensor(value, "GeneralizedPareto value"))
end

function InverseGamma:survival_function(value)
  return generic_survival(self, as_tensor(value, "InverseGamma value"))
end
function InverseGamma:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "InverseGamma value"))
end

function Binomial:survival_function(value)
  return generic_survival(self, as_tensor(value, "Binomial value"))
end
function Binomial:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Binomial value"))
end

function Poisson:survival_function(value)
  return generic_survival(self, as_tensor(value, "Poisson value"))
end
function Poisson:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Poisson value"))
end

function Geometric:survival_function(value)
  return generic_survival(self, as_tensor(value, "Geometric value"))
end
function Geometric:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Geometric value"))
end

function NegativeBinomial:survival_function(value)
  return generic_survival(self, as_tensor(value, "NegativeBinomial value"))
end
function NegativeBinomial:log_survival_function(value)
  return generic_log_survival(self,
    as_tensor(value, "NegativeBinomial value"))
end

function Bernoulli:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Bernoulli value")
  local base = value:add(self.probs:mul(0))
  local zero = base:mul(0)
  local one = zero:add(1)
  local middle = one:sub(self.probs)
  return torch.where(base:lt(0), zero,
    torch.where(base:lt(1), middle, one))
end
function Bernoulli:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Bernoulli quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Bernoulli icdf expects quantiles in [0, 1]", 3)
  end
  local base = value:add(self.probs:mul(0))
  local threshold = self.probs:neg():add(1)
  return torch.where(base:le(threshold), base:mul(0), base:mul(0):add(1))
end
function Bernoulli:survival_function(value)
  return generic_survival(self, as_tensor(value, "Bernoulli value"))
end
function Bernoulli:log_survival_function(value)
  return generic_log_survival(self, as_tensor(value, "Bernoulli value"))
end

function StudentT:entropy()
  local torch = get_torch()
  local df = self.df
  local half = df:div(2)
  local half_plus = df:add(1):div(2)
  local digamma = torch.digamma(half_plus):sub(torch.digamma(half))
  local log_beta = torch.betaln(half, torch.full_like(half, 0.5))
  return half_plus:mul(digamma):add(df:log():mul(0.5)):add(log_beta)
end

function VonMises:entropy()
  local torch = get_torch()
  local concentration = self.concentration
  local i0 = torch.i0(concentration)
  local i1 = torch.i1(concentration)
  return i0:mul(2 * math.pi):log()
    :sub(concentration:mul(i1:div(i0)))
end

function Uniform:stddev()
  return self.high:sub(self.low):abs():div(math.sqrt(12))
end

function Dirichlet:stddev()
  return self:variance():sqrt()
end

function GeneralizedPareto:stddev()
  return self:variance():sqrt()
end

function Bernoulli:variance()
  return self.probs:mul(self.probs:neg():add(1))
end
function Bernoulli:stddev()
  return self:variance():sqrt()
end

function Multinomial:stddev()
  return self:variance():sqrt()
end

function MixtureSameFamily:stddev()
  return self:variance():sqrt()
end

function Independent:variance()
  if self.base.variance == nil then
    error("Independent base has no variance", 3)
  end
  return self.base:variance()
end

function Normal:mode()
  return self.loc
end

function Exponential:mode()
  local torch = get_torch()
  return torch.zeros_like(self.rate)
end

function Categorical:mode()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  return probs:argmax(probs:dim())
end

function Geometric:mode()
  local torch = get_torch()
  return torch.zeros_like(self.probs)
end

function Poisson:mode()
  return self.rate:floor()
end

function Gumbel:mode()
  return self.loc
end

function Laplace:mode()
  return self.loc
end

function Cauchy:mode()
  return self.loc
end

function LogNormal:mode()
  return self.loc:sub(self.scale:pow(2)):exp()
end

function Pareto:mode()
  return self.scale
end

function Binomial:mode()
  return self.total_count:add(1):mul(self.probs):floor()
    :clamp_max(self.total_count)
end

function Gamma:mode()
  return self.concentration:sub(1):div(self.rate):clamp_min(0)
end

function Beta:mode()
  local c1 = self.concentration1:sub(1):clamp_min(0)
  local c0 = self.concentration0:sub(1):clamp_min(0)
  return c1:div(c1:add(c0))
end

function Weibull:mode()
  return self.scale:mul(self.concentration:sub(1)
    :div(self.concentration):pow(self.concentration:reciprocal()))
end

function HalfNormal:mode()
  local torch = get_torch()
  return torch.zeros_like(self.scale)
end

function Bernoulli:mode()
  return self.probs:gt(0.5):to(self.probs:dtype())
end

function Bernoulli:logits()
  local p = utils.clamp_probs(self.probs)
  return p:log():sub(p:neg():add(1):log())
end

function Categorical:logits()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  return probs:clamp_min(1e-12):log()
end

function Binomial:logits()
  return utils.probs_to_logits(self.probs, true)
end

function Geometric:logits()
  return utils.probs_to_logits(self.probs, true)
end

function NegativeBinomial:logits()
  return utils.probs_to_logits(self.probs, true)
end

function RelaxedBernoulli:logits()
  return utils.probs_to_logits(self.probs, true)
end

function LogisticNormal:rsample(shape)
  return self:sample(shape)
end

function ContinuousBernoulli:logits()
  return utils.probs_to_logits(self.probs, true)
end

function Uniform:mode()
  return self.low:add(self.high):div(2)
end

function Binomial:entropy()
  local torch = get_torch()
  local probs = self.probs
  if probs:dim() > 1 then
    error("Binomial entropy supports scalar or 1-D probs", 3)
  end
  local maximum = self.total_count:max():item()
  local minimum = self.total_count:min():item()
  if maximum ~= minimum then
    error("Binomial entropy requires homogeneous total_count", 3)
  end
  local n = math.floor(maximum)
  if n > 20 then
    error("Binomial entropy enumeration is limited to total_count <= 20", 3)
  end
  local probability = probs:div(probs:sum())
  local entropy = 0
  for k = 0, n do
    local logp = self:log_prob(torch.tensor(k, { dtype = probs:dtype() })):item()
    if logp > -math.huge then
      entropy = entropy - math.exp(logp) * logp
    end
  end
  return torch.tensor(entropy, { dtype = probs:dtype() })
end

function OneHotCategorical:logits()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  return probs:clamp_min(1e-12):log()
end

function FisherSnedecor:mode()
  local factor = self.df1:sub(2):clamp_min(0):div(self.df1)
  return factor:mul(self.df2:div(self.df2:add(2)))
end

function FisherSnedecor:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "FisherSnedecor quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("FisherSnedecor icdf expects quantiles in [0, 1]", 3)
  end
  local beta = Beta.new(self.df1:div(2), self.df2:div(2))
  local y = beta:icdf(value)
  return self.df2:mul(y):div(self.df1:mul(y:neg():add(1)))
end

function InverseGamma:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "InverseGamma quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("InverseGamma icdf expects quantiles in [0, 1]", 3)
  end
  local gamma = Gamma.new(self.concentration, self.rate)
  return gamma:icdf(value:neg():add(1)):reciprocal()
end

function Chi2:mode()
  return self.df:sub(2):clamp_min(0)
end

function HalfCauchy:mode()
  local torch = get_torch()
  return torch.zeros_like(self.scale)
end

function StudentT:mode()
  local torch = get_torch()
  return torch.zeros_like(self.df)
end

function Dirichlet:mode()
  local concentration = self.concentration:sub(1):clamp_min(0)
  return concentration:div(concentration:sum(concentration:dim(), true))
end

function GeneralizedPareto:mode()
  return self.loc
end

function VonMises:mode()
  return self.loc
end

function NegativeBinomial:mode()
  local one_minus = self.probs:neg():add(1)
  return self.total_count:sub(1):mul(self.probs):div(one_minus)
    :floor():clamp_min(0)
end

function OneHotCategorical:mode()
  local torch = get_torch()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local indices = probs:argmax(probs:dim())
  return torch.one_hot(indices, probs:size(probs:dim()))
end

function Independent:mode()
  if self.base.mode == nil then
    error("Independent base has no mode", 3)
  end
  return self.base:mode()
end

function MixtureSameFamily:cdf(value)
  if self.component_distribution.cdf == nil then
    error("MixtureSameFamily component has no cdf", 3)
  end
  value = as_tensor(value, "MixtureSameFamily value")
  local probs = self.mixture_distribution.probs:div(
    self.mixture_distribution.probs:sum(
      self.mixture_distribution.probs:dim(), true))
  local cdf_x = self.component_distribution:cdf(value)
  return cdf_x:mul(probs):sum(probs:dim())
end

function Categorical:mean()
  local torch = get_torch()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local classes = probs:size(probs:dim())
  local weights = torch.arange(1, classes + 1, 1,
    { dtype = probs:dtype() })
  return probs:mul(weights):sum(probs:dim())
end

function Categorical:variance()
  local torch = get_torch()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local classes = probs:size(probs:dim())
  local weights = torch.arange(1, classes + 1, 1,
    { dtype = probs:dtype() })
  local mean = probs:mul(weights):sum(probs:dim())
  local second = probs:mul(weights:pow(2)):sum(probs:dim())
  return second:sub(mean:pow(2))
end

function Categorical:stddev()
  return self:variance():sqrt()
end

local function categorical_row_cdf(normalized, values, offset, classes)
  local category = math.floor(values[offset])
  if category < 1 then return 0 end
  if category >= classes then return 1 end
  local cumulative = 0
  for i = 1, category do
    cumulative = cumulative + normalized:get(i)
  end
  return cumulative
end

local function categorical_row_icdf(normalized, quantile, offset, classes)
  local q = quantile[offset]
  if q <= 0 then return 1 end
  local cumulative = 0
  for i = 1, classes do
    cumulative = cumulative + normalized:get(i)
    if q <= cumulative then return i end
  end
  return classes
end

local function categorical_value_list(value, batch_size)
  local torch = get_torch()
  local count = value:numel()
  if count == 1 then
    local single = value:item()
    local values = {}
    for i = 1, batch_size do values[i] = single end
    return values
  end
  if value:dim() ~= 1 or value:numel() ~= batch_size then
    error("Categorical batched value must be scalar or match batch shape", 3)
  end
  local flat = value:reshape(batch_size)
  local values = {}
  for i = 1, batch_size do values[i] = flat:get(i) end
  return values
end

function Categorical:cdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Categorical value")
  if self.probs:dim() == 1 then
    local normalized = self.probs:div(self.probs:sum())
    local classes = normalized:numel()
    return scalar_map(value, function(v)
      local category = math.floor(v)
      if category < 1 then return 0 end
      if category >= classes then return 1 end
      local cumulative = 0
      for i = 1, category do cumulative = cumulative + normalized:get(i) end
      return cumulative
    end)
  elseif self.probs:dim() == 2 then
    local batch_size = self.probs:size(1)
    local classes = self.probs:size(2)
    local normalized = self.probs:div(
      self.probs:sum(2, true))
    local values = categorical_value_list(value, batch_size)
    local output = {}
    for row = 1, batch_size do
      local row_probs = normalized:select(1, row)
      local category = math.floor(values[row])
      if category < 1 then
        output[row] = 0
      elseif category >= classes then
        output[row] = 1
      else
        output[row] = categorical_row_cdf(row_probs, values, row, classes)
      end
    end
    return torch.tensor(output, { dtype = value:dtype() })
  end
  error("Categorical cdf supports 1-D or 2-D probs", 3)
end

function Categorical:icdf(value)
  local torch = get_torch()
  value = as_tensor(value, "Categorical quantile")
  if value:lt(0):any():item() or value:gt(1):any():item() then
    error("Categorical icdf expects quantiles in [0, 1]", 3)
  end
  if self.probs:dim() == 1 then
    local normalized = self.probs:div(self.probs:sum())
    local classes = normalized:numel()
    return scalar_map(value, function(q)
      if q <= 0 then return 1 end
      local cumulative = 0
      for i = 1, classes do
        cumulative = cumulative + normalized:get(i)
        if q <= cumulative then return i end
      end
      return classes
    end)
  elseif self.probs:dim() == 2 then
    local batch_size = self.probs:size(1)
    local classes = self.probs:size(2)
    local normalized = self.probs:div(self.probs:sum(2, true))
    local values = categorical_value_list(value, batch_size)
    local output = {}
    for row = 1, batch_size do
      local row_probs = normalized:select(1, row)
      if values[row] <= 0 then
        output[row] = 1
      else
        output[row] = categorical_row_icdf(row_probs, values, row, classes)
      end
    end
    return torch.tensor(output, { dtype = value:dtype() })
  end
  error("Categorical icdf supports 1-D or 2-D probs", 3)
end

function Categorical:survival_function(value)
  return self:cdf(value):neg():add(1)
end

function Categorical:log_survival_function(value)
  return self:survival_function(value):clamp_min(1e-300):log()
end

function Wishart:rsample(shape)
  return self:sample(shape)
end

function LKJCholesky:rsample(shape)
  return self:sample(shape)
end

function Rademacher:batch_shape()
  local copy = {}
  for i = 1, #self.batch_shape_data do
    copy[i] = self.batch_shape_data[i]
  end
  return copy
end
function Rademacher:event_shape() return {} end
function Rademacher:stddev()
  return self:variance():sqrt()
end

function VonMises:stddev()
  return self:variance():sqrt()
end

function OneHotCategorical:stddev()
  return self:variance():sqrt()
end
function ContinuousBernoulli:stddev()
  return self:variance():sqrt()
end
function Wishart:stddev()
  return self:variance():sqrt()
end

function FisherSnedecor:stddev()
  return self:variance():sqrt()
end
function Kumaraswamy:stddev()
  return self:variance():sqrt()
end
function LogNormal:stddev()
  return self:variance():sqrt()
end
function Pareto:stddev()
  return self:variance():sqrt()
end
function Weibull:stddev()
  return self:variance():sqrt()
end

function Gumbel:stddev()
  return self:variance():sqrt()
end
function HalfNormal:stddev()
  return self:variance():sqrt()
end
function HalfCauchy:stddev()
  return self:variance():sqrt()
end
function StudentT:stddev()
  return self:variance():sqrt()
end
function InverseGamma:stddev()
  return self:variance():sqrt()
end

function Cauchy:stddev()
  return self:variance():sqrt()
end

function Independent:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("Independent:expand expects a shape table", 3)
  end
  if self.base.expand == nil or self.base.batch_shape == nil then
    error("Independent base does not support expand", 3)
  end
  local base_shape = self.base:batch_shape()
  local target = {}
  for i = 1, #batch_shape do target[i] = batch_shape[i] end
  local suffix_start = #base_shape - self.reinterpreted_batch_ndims + 1
  for i = suffix_start, #base_shape do
    target[#target + 1] = base_shape[i]
  end
  return Independent.new(self.base:expand(target),
    self.reinterpreted_batch_ndims)
end

function MixtureSameFamily:rsample(shape)
  return self:sample(shape)
end

function MixtureSameFamily:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("MixtureSameFamily:expand expects a shape table", 3)
  end
  if self.mixture_distribution.expand == nil then
    error("MixtureSameFamily mixture distribution does not support expand",
      3)
  end
  if self.component_distribution.expand == nil then
    error("MixtureSameFamily component distribution does not support expand",
      3)
  end
  local mixture = self.mixture_distribution:expand(batch_shape)
  local probs = mixture.probs
  local target = {}
  for i = 1, #batch_shape do target[i] = batch_shape[i] end
  target[#target + 1] = probs:size(probs:dim())
  local component = self.component_distribution:expand(target)
  return MixtureSameFamily.new(mixture, component)
end

function LKJCholesky:expand(batch_shape)
  if type(batch_shape) ~= "table" then
    error("LKJCholesky:expand expects a shape table", 3)
  end
  return LKJCholesky.new(self.dim,
    expand_event_param(self.concentration, batch_shape, 0))
end

function Multinomial:entropy()
  local torch = get_torch()
  local probs = self.probs
  if probs:dim() ~= 1 then
    error("Multinomial entropy supports 1-D probs", 3)
  end
  local maximum = self.total_count:max():item()
  local minimum = self.total_count:min():item()
  if maximum ~= minimum then
    error("Multinomial entropy requires homogeneous total_count", 3)
  end
  local n = math.floor(maximum)
  if n > 20 then
    error("Multinomial entropy enumeration is limited to total_count <= 20",
      3)
  end
  local classes = probs:numel()
  local counts = {}
  local entropy = 0
  local function recurse(index, remaining)
    if index == classes then
      counts[index] = remaining
      local logp = self:log_prob(
        torch.tensor(counts, { dtype = probs:dtype() })):item()
      if logp > -math.huge then
        entropy = entropy - math.exp(logp) * logp
      end
      return
    end
    for value = 0, remaining do
      counts[index] = value
      recurse(index + 1, remaining - value)
    end
  end
  recurse(1, n)
  return torch.tensor(entropy, { dtype = probs:dtype() })
end

function Geometric:entropy()
  local probs = self.probs
  local complement = probs:neg():add(1)
  return probs:log():neg()
    :sub(complement:div(probs):mul(complement:log()))
end

function OneHotCategorical:entropy()
  local probs = self.probs:div(self.probs:sum(self.probs:dim(), true))
  local terms = probs:mul(probs:clamp_min(1e-12):log())
  return terms:sum(probs:dim()):mul(-1)
end

function InverseGamma:support() return constraints.positive end
function InverseGamma:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.concentration:sizes(),
    self.rate:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function InverseGamma:event_shape() return {} end

function RelaxedBernoulli:support() return constraints.unit_interval end
function RelaxedBernoulli:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.temperature:sizes(),
    self.probs:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function RelaxedBernoulli:event_shape() return {} end

function LKJCholesky:support() return constraints.corr_cholesky end
function LKJCholesky:batch_shape()
  local sizes = self.concentration:sizes()
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function LKJCholesky:event_shape()
  return { self.dim, self.dim }
end

function Wishart:support() return constraints.positive_definite end
function Wishart:batch_shape() return {} end
function Wishart:event_shape()
  local p = self.scale_matrix:size(1)
  return { p, p }
end

function LogisticNormal:support() return constraints.simplex end
function LogisticNormal:batch_shape()
  return distribution_batch_prefix(self.loc, 1)
end
function LogisticNormal:event_shape()
  local sizes = self.loc:sizes()
  return { sizes[#sizes] + 1 }
end

function FisherSnedecor:support() return constraints.positive end
function FisherSnedecor:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.df1:sizes(), self.df2:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function FisherSnedecor:event_shape() return {} end

function Kumaraswamy:support() return constraints.unit_interval end
function Kumaraswamy:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.concentration1:sizes(),
    self.concentration0:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function Kumaraswamy:event_shape() return {} end

function VonMises:support() return constraints.real end
function VonMises:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.loc:sizes(),
    self.concentration:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function VonMises:event_shape() return {} end

function RelaxedOneHotCategorical:support()
  return constraints.simplex
end
function RelaxedOneHotCategorical:batch_shape()
  return distribution_batch_prefix(self.probs, 1)
end
function RelaxedOneHotCategorical:event_shape()
  return distribution_event_suffix(self.probs, 1)
end

function MultivariateNormal:support() return constraints.real_vector end
function MultivariateNormal:batch_shape()
  return distribution_batch_prefix(self.loc, 1)
end
function MultivariateNormal:event_shape()
  local sizes = self.loc:sizes()
  return { sizes[#sizes] }
end

function GeneralizedPareto:support()
  local torch = get_torch()
  local lower = self.loc
  local upper = torch.where(self.concentration:lt(0),
    lower:sub(self.scale:div(self.concentration)),
    torch.full_like(lower, math.huge))
  return constraints.interval(lower, upper)
end
function GeneralizedPareto:batch_shape()
  local torch = get_torch()
  local sizes = torch.broadcast_shapes(self.loc:sizes(),
    self.scale:sizes(), self.concentration:sizes())
  local copy = {}
  for i = 1, #sizes do copy[i] = sizes[i] end
  return copy
end
function GeneralizedPareto:event_shape() return {} end

function LowRankMultivariateNormal:support() return constraints.real_vector end
function LowRankMultivariateNormal:batch_shape()
  return distribution_batch_prefix(self.loc, 1)
end
function LowRankMultivariateNormal:event_shape()
  local sizes = self.loc:sizes()
  return { sizes[#sizes] }
end

function ExpRelaxedCategorical:support() return constraints.real_vector end
function ExpRelaxedCategorical:batch_shape()
  return distribution_batch_prefix(self.probs, 1)
end
function ExpRelaxedCategorical:event_shape()
  return distribution_event_suffix(self.probs, 1)
end

function Independent:support()
  if self.base.support ~= nil then return self.base:support() end
  return constraints.real
end
function Independent:batch_shape()
  if self.base.batch_shape ~= nil then
    local base_shape = self.base:batch_shape()
    local result = {}
    local keep = #base_shape - self.reinterpreted_batch_ndims
    for i = 1, keep do result[i] = base_shape[i] end
    return result
  end
  return {}
end
function Independent:event_shape()
  local result = {}
  if self.base.batch_shape ~= nil then
    local base_shape = self.base:batch_shape()
    local start = #base_shape - self.reinterpreted_batch_ndims + 1
    for i = start, #base_shape do result[#result + 1] = base_shape[i] end
  end
  if self.base.event_shape ~= nil then
    for _, size in ipairs(self.base:event_shape()) do
      result[#result + 1] = size
    end
  end
  return result
end

function MixtureSameFamily:support()
  if self.component_distribution.support ~= nil then
    return self.component_distribution:support()
  end
  return constraints.real
end
function MixtureSameFamily:batch_shape()
  return distribution_batch_prefix(self.mixture_distribution.probs, 1)
end
function MixtureSameFamily:event_shape()
  if self.component_distribution.event_shape ~= nil then
    return self.component_distribution:event_shape()
  end
  return {}
end

M.LKJCholesky = function(dim, concentration)
  return LKJCholesky.new(dim, concentration)
end

M.ContinuousBernoulli = function(probs)
  return ContinuousBernoulli.new(probs)
end
M.RelaxedOneHotCategorical = function(temperature, probs)
  return RelaxedOneHotCategorical.new(temperature, probs)
end
M.ExpRelaxedCategorical = function(temperature, probs)
  return ExpRelaxedCategorical.new(temperature, probs)
end

M.Normal = function(loc, scale) return Normal.new(loc, scale) end
M.Bernoulli = function(probs) return Bernoulli.new(probs) end
M.Uniform = function(low, high) return Uniform.new(low, high) end
M.Categorical = function(probs) return Categorical.new(probs) end
M.Independent = function(base, n) return Independent.new(base, n) end
M.VonMises = function(loc, concentration)
  return VonMises.new(loc, concentration)
end
M.MultivariateNormal = function(loc, covariance_matrix)
  return MultivariateNormal.new(loc, covariance_matrix)
end
M.LowRankMultivariateNormal = function(loc, cov_factor, cov_diag)
  return LowRankMultivariateNormal.new(loc, cov_factor, cov_diag)
end
M.Wishart = function(df, scale_matrix)
  return Wishart.new(df, scale_matrix)
end
M.Kumaraswamy = function(concentration1, concentration0)
  return Kumaraswamy.new(concentration1, concentration0)
end
M.HalfCauchy = function(scale) return HalfCauchy.new(scale) end
M.Multinomial = function(total_count, probs)
  return Multinomial.new(total_count, probs)
end
M.RelaxedBernoulli = function(temperature, probs)
  return RelaxedBernoulli.new(temperature, probs)
end
M.Rademacher = function() return Rademacher.new() end
M.Binomial = function(total_count, probs)
  return Binomial.new(total_count, probs)
end
M.NegativeBinomial = function(total_count, probs)
  return NegativeBinomial.new(total_count, probs)
end
M.Dirichlet = function(concentration) return Dirichlet.new(concentration) end
M.OneHotCategorical = function(probs) return OneHotCategorical.new(probs) end
M.ContinuousBernoulli = function(probs)
  return ContinuousBernoulli.new(probs)
end
M.Gamma = function(concentration, rate) return Gamma.new(concentration, rate) end
M.Beta = function(concentration1, concentration0)
  return Beta.new(concentration1, concentration0)
end
M.Chi2 = function(df) return Chi2.new(df) end
M.StudentT = function(df) return StudentT.new(df) end
M.FisherSnedecor = function(df1, df2) return FisherSnedecor.new(df1, df2) end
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
