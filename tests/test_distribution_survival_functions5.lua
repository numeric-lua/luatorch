-- Discrete survival functions and Bernoulli cdf/icdf.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Bernoulli cdf/icdf/survival", function()
  local dist = d.Bernoulli(t(0.3))
  assert_eq(dist:cdf(t({-1, 0, 1})):totable(), {0, 0.7, 1})
  assert_eq(dist:icdf(t({0.5, 0.8})):totable(), {0, 1})
  assert_near(dist:survival_function(t(0.5)):item(), 0.3, 1e-12)
  assert_near(dist:log_survival_function(t(0.5)):item(), math.log(0.3),
    1e-12)
end)

test("Binomial survival and log survival", function()
  local dist = d.Binomial(t(3), t(0.5))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("Poisson survival and log survival", function()
  local dist = d.Poisson(t(1))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("Geometric survival and log survival", function()
  local dist = d.Geometric(t(0.5))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("NegativeBinomial survival and log survival", function()
  local dist = d.NegativeBinomial(t(2), t(0.5))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("discrete survival functions preserve shapes and dtypes", function()
  local input = t({{0, 1}, {2, 3}})
  assert_shape(d.Poisson(t(1)):survival_function(input), {2, 2})
  assert_eq(d.Binomial(t(3), t(0.5)):log_survival_function(input):dtype(),
    "float64")
end)

test("Bernoulli icdf validates quantiles", function()
  local dist = d.Bernoulli(t(0.3))
  assert_error(function() dist:icdf(t(1.5)) end, "[0, 1]")
  assert_error(function() dist:survival_function("bad") end,
    "Tensor or a number")
end)
