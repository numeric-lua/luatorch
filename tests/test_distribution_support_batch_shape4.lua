-- Metadata for Chi2, Geometric, Poisson, NegativeBinomial,
-- ContinuousBernoulli.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Chi2 support is positive", function()
  local dist = d.Chi2(t({2, 3}))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:batch_shape(), {2})
end)

test("Geometric support is nonnegative integers", function()
  local dist = d.Geometric(t(0.5))
  assert_eq(dist:support():check(t({0, 1})):totable(), {true, true})
  assert_eq(dist:batch_shape(), {})
end)

test("Poisson support is nonnegative integers", function()
  local dist = d.Poisson(t({1, 2}))
  assert_true(dist:support() == d.constraints.nonnegative_integer)
  assert_eq(dist:batch_shape(), {2})
end)

test("NegativeBinomial support is nonnegative integers", function()
  local dist = d.NegativeBinomial(t(2), t({0.5, 0.5}))
  assert_true(dist:support() == d.constraints.nonnegative_integer)
  assert_eq(dist:batch_shape(), {2})
end)

test("ContinuousBernoulli support is unit interval", function()
  local dist = d.ContinuousBernoulli(t({0.3, 0.7}))
  assert_eq(dist:support():check(t({0.5, 2})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
end)

test("metadata reflects expanded shapes", function()
  assert_eq(d.Chi2(t(3)):expand({2, 2}):batch_shape(), {2, 2})
  assert_eq(d.Poisson(t(1)):expand({3}):batch_shape(), {3})
  assert_eq(d.ContinuousBernoulli(t(0.3)):expand({4}):batch_shape(), {4})
end)

test("event_shape is empty and batch_shape copies", function()
  local dist = d.Poisson(t({1, 2}))
  assert_eq(#dist:event_shape(), 0)
  local shape = dist:batch_shape()
  shape[1] = 99
  assert_eq(dist:batch_shape()[1], 2)
end)
