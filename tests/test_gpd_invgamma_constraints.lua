-- GeneralizedPareto, InverseGamma, constraints, transform_to and biject_to.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("GeneralizedPareto concentration 0 matches Exponential", function()
  local gp = d.GeneralizedPareto(t(0), t(2), t(0))
  local value = t(1.5)
  assert_near(gp:log_prob(value):item(), -math.log(2) - 1.5 / 2, 1e-9)
  assert_near(gp:cdf(value):item(), 1 - math.exp(-1.5 / 2), 1e-9)
  assert_shape(gp:sample({3}), {3})
end)

test("GeneralizedPareto nonzero concentration round-trips cdf/icdf", function()
  local gp = d.GeneralizedPareto(t(0), t(2), t(0.5))
  local value = t(1.5)
  local quantile = gp:cdf(value)
  assert_true(gp:icdf(quantile):allclose(value, 1e-9, 1e-9))
  assert_true(gp:log_prob(value):lt(0))
end)

test("GeneralizedPareto moments and entropy", function()
  local gp = d.GeneralizedPareto(t(1), t(2), t(0.5))
  assert_near(gp:mean():item(), 5, 1e-9)
  assert_near(gp:entropy():item(), math.log(2) + 1.5, 1e-9)
end)

test("InverseGamma sampling and moments", function()
  local dist = d.InverseGamma(t(3), t(3))
  local sample = dist:sample({2})
  assert_shape(sample, {2})
  assert_true(sample:min():item() > 0)
  assert_true(dist:log_prob(t(1)):isfinite():item())
  assert_near(dist:mean():item(), 1.5, 1e-9)
  assert_near(dist:mode():item(), 0.75, 1e-9)
  assert_near(dist:variance():item(), 2.25, 1e-9)
end)

test("constraints check values", function()
  local c = d.constraints
  assert_eq(c.positive:check(t({1, -1})):totable(), {true, false})
  assert_eq(c.unit_interval:check(t({0.5, 2})):totable(), {true, false})
  assert_eq(c.boolean:check(t({0, 1})):totable(), {true, true})
  assert_eq(c.interval(0, 1):check(t({0, 2})):totable(), {true, false})
  assert_eq(c.greater_than(2):check(t({1, 3})):totable(), {false, true})
end)

test("transform_to and biject_to map standard constraints", function()
  local c = d.constraints
  local positive = d.transform_to(c.positive)
  assert_near(positive.forward(t(0)):item(), 1, 1e-12)
  local biject = d.biject_to(c.greater_than(2))
  assert_near(biject.forward(t(0)):item(), 3, 1e-12)
  local interval = d.transform_to(c.interval(-1, 1))
  assert_near(interval.forward(t(0)):item(), 0, 1e-12)
  assert_near(interval.inverse(t(0)):item(), 0, 1e-12)
end)

test("new distributions/constraints validate inputs", function()
  assert_error(function() d.GeneralizedPareto(t(0), t(-1), t(0)) end,
    "scale")
  local gp = d.GeneralizedPareto(t(0), t(1), t(0))
  assert_error(function() gp:log_prob(t(-1)) end, "support")
  assert_error(function() d.transform_to(d.constraints.boolean) end,
    "unsupported")
end)
