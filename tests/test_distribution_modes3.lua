-- mode for Binomial, Gamma, Beta, Weibull, HalfNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Binomial mode is floor((n+1)p) capped at n", function()
  local dist = d.Binomial(t(3), t({0.5, 1, 0}))
  assert_near(dist:mode():get(1), 2, 1e-12)
  assert_near(dist:mode():get(2), 3, 1e-12)
  assert_near(dist:mode():get(3), 0, 1e-12)
end)

test("Gamma mode clamps at zero", function()
  local dist = d.Gamma(t({0.5, 2}), t(1))
  assert_near(dist:mode():get(1), 0, 1e-12)
  assert_near(dist:mode():get(2), 1, 1e-12)
end)

test("Beta mode matches clamped alpha formula", function()
  local dist = d.Beta(t(2), t(3))
  assert_near(dist:mode():item(), 1 / 3, 1e-12)
  local low = d.Beta(t(0.5), t(2))
  assert_near(low:mode():item(), 0, 1e-12)
end)

test("Weibull mode matches scale*((k-1)/k)^(1/k)", function()
  local dist = d.Weibull(t(2), t(2))
  local expected = 2 * math.sqrt(0.5)
  assert_near(dist:mode():item(), expected, 1e-12)
end)

test("HalfNormal mode is zero with scale shape", function()
  local dist = d.HalfNormal(t({1, 2}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(1), 0, 1e-12)
  assert_near(dist:mode():get(2), 0, 1e-12)
end)

test("new modes preserve shapes and dtypes", function()
  assert_shape(d.Binomial(t(3), t({0.3, 0.7})):mode(), {2})
  assert_eq(d.Gamma(t(2), t(1)):mode():dtype(), "float64")
  assert_shape(d.Beta(t({2, 3}), t({3, 2})):mode(), {2})
  assert_shape(d.Weibull(t({1, 2}), t(2)):mode(), {2})
end)

test("Binomial mode handles batch probs", function()
  local dist = d.Binomial(t(4), t({0.25, 0.75}))
  assert_near(dist:mode():get(1), 1, 1e-12)
  assert_near(dist:mode():get(2), 3, 1e-12)
end)
