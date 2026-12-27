-- support/batch_shape/event_shape on core distributions.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Normal support/batch_shape/event_shape", function()
  local dist = d.Normal(t({0, 1}), t({1, 1}))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
  assert_true(dist:expand({3, 2}):batch_shape()[1] == 3)
end)

test("Uniform support is an interval", function()
  local dist = d.Uniform(t(0), t(1))
  assert_eq(dist:support():check(t({0.5, 2})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {})
  assert_eq(#dist:event_shape(), 0)
end)

test("Bernoulli support is boolean", function()
  local dist = d.Bernoulli(t(0.3))
  assert_true(dist:support() == d.constraints.boolean)
  assert_eq(dist:support():check(t({0, 1})):totable(), {true, true})
  assert_eq(dist:batch_shape(), {})
end)

test("Exponential and Gamma support is positive", function()
  local exp = d.Exponential(t(1))
  local gamma = d.Gamma(t({2, 3}), t({1, 1}))
  assert_true(exp:support() == d.constraints.positive)
  assert_eq(gamma:support():check(t({1, -1})):totable(), {true, false})
  assert_eq(exp:batch_shape(), {})
  assert_eq(gamma:batch_shape(), {2})
end)

test("event_shape is empty for scalar distributions", function()
  for _, dist in ipairs({
    d.Normal(t(0), t(1)),
    d.Uniform(t(0), t(1)),
    d.Bernoulli(t(0.5)),
    d.Exponential(t(1)),
    d.Gamma(t(2), t(1)),
  }) do
    assert_eq(#dist:event_shape(), 0)
  end
end)

test("batch_shape reflects expanded parameters", function()
  local dist = d.Gamma(t(2), t(1)):expand({2, 3})
  assert_eq(dist:batch_shape(), {2, 3})
  local normal = d.Normal(t(0), t(1)):expand({4})
  assert_eq(normal:batch_shape(), {4})
end)

test("batch_shape returns a fresh table", function()
  local dist = d.Normal(t({0, 1}), t({1, 1}))
  local shape = dist:batch_shape()
  shape[1] = 99
  assert_eq(dist:batch_shape()[1], 2)
end)
