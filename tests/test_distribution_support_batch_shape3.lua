-- Metadata for HalfNormal, HalfCauchy, Weibull, Pareto, StudentT.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("HalfNormal support is positive", function()
  local dist = d.HalfNormal(t({1, 2}))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:support():check(t({1, -1})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {2})
end)

test("HalfCauchy support is positive", function()
  local dist = d.HalfCauchy(t(1))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:batch_shape(), {})
  assert_eq(#dist:event_shape(), 0)
end)

test("Weibull support is positive", function()
  local dist = d.Weibull(t({1, 2}), t({2, 2}))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:batch_shape(), {2})
end)

test("Pareto support is greater than or equal to scale", function()
  local dist = d.Pareto(t(2), t(3))
  assert_eq(dist:support():check(t({1, 2, 3})):totable(),
    {false, true, true})
  assert_eq(dist:batch_shape(), {})
end)

test("StudentT support is real", function()
  local dist = d.StudentT(t({3, 4}))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
end)

test("metadata reflects expanded shapes", function()
  assert_eq(d.HalfNormal(t(1)):expand({2, 2}):batch_shape(), {2, 2})
  assert_eq(d.Weibull(t(1), t(2)):expand({3}):batch_shape(), {3})
  assert_eq(d.StudentT(t(3)):expand({4}):batch_shape(), {4})
end)

test("event_shape is empty and batch_shape copies", function()
  local dist = d.Pareto(t({1, 2}), t({2, 2}))
  assert_eq(#dist:event_shape(), 0)
  local shape = dist:batch_shape()
  shape[1] = 99
  assert_eq(dist:batch_shape()[1], 2)
end)
