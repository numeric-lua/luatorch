-- StudentT/VonMises entropy and Uniform/Dirichlet/GPD stddev.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("StudentT entropy approaches normal entropy", function()
  local dist = d.StudentT(t(1000))
  local expected = 0.5 * math.log(2 * math.pi * math.exp(1))
  assert_near(dist:entropy():item(), expected, 1e-2)
end)

test("StudentT entropy is finite for small df", function()
  local value = d.StudentT(t(3)):entropy()
  assert_eq(value:dtype(), "float64")
  assert_true(value:isfinite():item())
end)

test("VonMises entropy approaches log(2*pi)", function()
  local dist = d.VonMises(t(0), t(0.001))
  assert_near(dist:entropy():item(), math.log(2 * math.pi), 1e-2)
end)

test("VonMises entropy is finite for concentration 1", function()
  assert_true(d.VonMises(t(0), t(1)):entropy():isfinite():item())
end)

test("Uniform stddev matches width/sqrt(12)", function()
  local dist = d.Uniform(t(0), t(2))
  assert_near(dist:stddev():item(), 2 / math.sqrt(12), 1e-12)
end)

test("Dirichlet stddev matches sqrt(variance)", function()
  local dist = d.Dirichlet(t({1, 2, 3}))
  assert_true(dist:stddev():allclose(dist:variance():sqrt(), 1e-12, 1e-12))
end)

test("GeneralizedPareto stddev matches sqrt(variance)", function()
  local dist = d.GeneralizedPareto(t(0), t(1), t(0.25))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
  local infinite = d.GeneralizedPareto(t(0), t(1), t(0.5))
  assert_true(infinite:stddev():isinf():item())
end)
