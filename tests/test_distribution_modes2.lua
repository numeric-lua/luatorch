-- mode for Gumbel, Laplace, Cauchy, LogNormal, Pareto.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Gumbel mode returns location", function()
  local dist = d.Gumbel(t(2), t(3))
  assert_near(dist:mode():item(), 2, 1e-12)
end)

test("Laplace mode returns location", function()
  local dist = d.Laplace(t(-1), t(2))
  assert_near(dist:mode():item(), -1, 1e-12)
end)

test("Cauchy mode returns location", function()
  local dist = d.Cauchy(t(0.5), t(2))
  assert_near(dist:mode():item(), 0.5, 1e-12)
end)

test("LogNormal mode matches exp(loc - scale^2)", function()
  local dist = d.LogNormal(t(0), t(1))
  assert_near(dist:mode():item(), math.exp(-1), 1e-12)
  local batched = d.LogNormal(t({0, 1}), t({1, 0.5}))
  assert_near(batched:mode():get(1), math.exp(-1), 1e-12)
  assert_near(batched:mode():get(2), math.exp(0.75), 1e-12)
end)

test("Pareto mode returns scale", function()
  local dist = d.Pareto(t(2), t(3))
  assert_near(dist:mode():item(), 2, 1e-12)
end)

test("modes preserve shapes and dtypes", function()
  local dist = d.Gumbel(t({0, 1}), t({1, 2}))
  assert_shape(dist:mode(), {2})
  assert_eq(dist:mode():dtype(), "float64")
  assert_shape(d.LogNormal(t({0, 1}), t({1, 1})):mode(), {2})
end)

test("modes preserve loc shapes", function()
  local dist = d.Laplace(t({0, 1}), t({1, 2}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(2), 1, 1e-12)
end)
