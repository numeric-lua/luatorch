-- survival/log_survival for HalfCauchy, StudentT, ContinuousBernoulli,
-- GeneralizedPareto, InverseGamma.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("HalfCauchy survival and log survival", function()
  local dist = d.HalfCauchy(t(1))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("StudentT survival and log survival", function()
  local dist = d.StudentT(t(3))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("ContinuousBernoulli survival and log survival", function()
  local dist = d.ContinuousBernoulli(t(0.3))
  local sf = dist:survival_function(t(0.5))
  assert_near(sf:item(), 1 - dist:cdf(t(0.5)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(0.5)):item(), math.log(sf:item()),
    1e-9)
end)

test("GeneralizedPareto survival and log survival", function()
  local dist = d.GeneralizedPareto(t(0), t(1), t(0))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("InverseGamma survival and log survival", function()
  local dist = d.InverseGamma(t(3), t(2))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("survival functions preserve shapes and dtypes", function()
  local input = t({{0.2, 0.5}, {0.7, 0.9}})
  assert_shape(d.HalfCauchy(t(1)):survival_function(input), {2, 2})
  assert_eq(d.StudentT(t(3)):log_survival_function(input):dtype(), "float64")
end)

test("survival functions validate tensor inputs", function()
  assert_error(function()
    d.HalfCauchy(t(1)):survival_function("bad")
  end, "Tensor or a number")
end)
