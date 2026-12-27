-- More support/batch_shape/event_shape metadata.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Beta support is unit interval", function()
  local dist = d.Beta(t({2, 3}), t({1, 1}))
  assert_true(dist:support() == d.constraints.unit_interval)
  assert_eq(dist:support():check(t({0.5, 2})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
end)

test("Cauchy support is real", function()
  local dist = d.Cauchy(t(0), t(1))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {})
end)

test("Laplace support is real", function()
  local dist = d.Laplace(t({0, 1}), t({1, 1}))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {2})
end)

test("LogNormal support is positive", function()
  local dist = d.LogNormal(t(0), t(1))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:support():check(t({1, -1})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {})
end)

test("Gumbel support is real", function()
  local dist = d.Gumbel(t(0), t(1))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {})
  assert_eq(#dist:event_shape(), 0)
end)

test("metadata reflects expanded batch shapes", function()
  assert_eq(d.Beta(t(2), t(3)):expand({2, 2}):batch_shape(), {2, 2})
  assert_eq(d.Cauchy(t(0), t(1)):expand({3}):batch_shape(), {3})
  assert_eq(d.LogNormal(t(0), t(1)):expand({4}):batch_shape(), {4})
end)

test("event_shape is empty and batch_shape copies", function()
  local dist = d.Gumbel(t({0, 1}), t({1, 1}))
  assert_eq(#dist:event_shape(), 0)
  local shape = dist:batch_shape()
  shape[1] = 99
  assert_eq(dist:batch_shape()[1], 2)
end)
