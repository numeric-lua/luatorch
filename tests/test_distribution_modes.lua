-- mode for Normal, Exponential, Categorical, Geometric, Poisson.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Normal mode returns location", function()
  local dist = d.Normal(t(2), t(3))
  assert_near(dist:mode():item(), 2, 1e-12)
  assert_eq(dist:mode():dtype(), "float64")
end)

test("Exponential mode is zero", function()
  local dist = d.Exponential(t({1, 2}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(1), 0, 1e-12)
  assert_near(dist:mode():get(2), 0, 1e-12)
end)

test("Categorical mode returns 1-based argmax", function()
  local dist = d.Categorical(t({0.2, 0.8}))
  assert_near(dist:mode():item(), 2, 1e-12)
  local batched = d.Categorical(t({{0.2, 0.8}, {0.7, 0.3}}))
  assert_eq(batched:mode():totable(), {2, 1})
end)

test("Geometric mode is zero", function()
  local dist = d.Geometric(t({0.2, 0.7}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(1), 0, 1e-12)
end)

test("Poisson mode is floor(rate)", function()
  local dist = d.Poisson(t({2.7, 4.0}))
  assert_near(dist:mode():get(1), 2, 1e-12)
  assert_near(dist:mode():get(2), 4, 1e-12)
  assert_shape(dist:mode(), {2})
end)

test("modes preserve shapes and dtypes", function()
  local dist = d.Normal(t({0, 1, 2}), t(1))
  assert_shape(dist:mode(), {3})
  assert_eq(dist:mode():dtype(), "float64")
  assert_eq(d.Poisson(t(1)):mode():dtype(), "float64")
end)

test("Categorical mode normalizes unnormalized weights", function()
  local dist = d.Categorical(t({2, 8}))
  assert_near(dist:mode():item(), 2, 1e-12)
end)
