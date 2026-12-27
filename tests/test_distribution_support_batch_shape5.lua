-- Metadata for Categorical, OneHotCategorical, Dirichlet, Multinomial,
-- Binomial.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Categorical support and shapes", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  local support = dist:support()
  assert_eq(support.__name, "integer_interval")
  assert_eq(support.lower, 1)
  assert_eq(support.upper, 2)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
  assert_eq(support:check(t({1, 2})):totable(), {true, true})
end)

test("OneHotCategorical support and event shape", function()
  local dist = d.OneHotCategorical(t({0.3, 0.7}))
  assert_true(dist:support() == d.constraints.one_hot)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("Dirichlet support and shapes", function()
  local dist = d.Dirichlet(t({{1, 2, 3}, {1, 1, 1}}))
  assert_true(dist:support() == d.constraints.simplex)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(dist:event_shape(), {3})
end)

test("Multinomial support and event shape", function()
  local dist = d.Multinomial(t(3), t({0.3, 0.7}))
  assert_true(dist:support() == d.constraints.multinomial)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("Binomial support is integer interval", function()
  local dist = d.Binomial(t(3), t({0.3, 0.7}))
  assert_eq(dist:batch_shape(), {2})
  assert_eq(dist:support():check(t({0, 3})):totable(), {true, true})
  assert_eq(dist:support():check(t({-1, 4})):totable(), {false, false})
end)

test("metadata reflects expanded shapes", function()
  assert_eq(d.Categorical(t({0.3, 0.7})):expand({2}):batch_shape(), {2})
  assert_eq(d.OneHotCategorical(t({0.3, 0.7})):expand({2}):batch_shape(), {2})
  assert_eq(d.Dirichlet(t({1, 2, 3})):expand({2}):batch_shape(), {2})
end)

test("batch_shape/event_shape return fresh tables", function()
  local dist = d.Dirichlet(t({1, 2, 3}))
  local event = dist:event_shape()
  event[1] = 99
  assert_eq(dist:event_shape()[1], 3)
  local batch = dist:batch_shape()
  batch[1] = 99
  assert_eq(#dist:batch_shape(), 0)
end)
