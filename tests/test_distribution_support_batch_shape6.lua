-- Metadata for InverseGamma, RelaxedBernoulli, LKJCholesky, Wishart,
-- LogisticNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("InverseGamma support and batch shape", function()
  local dist = d.InverseGamma(t(3), t(2))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:batch_shape(), {})
  assert_eq(#dist:event_shape(), 0)
end)

test("RelaxedBernoulli support is unit interval", function()
  local dist = d.RelaxedBernoulli(t(0.5), t({0.3, 0.7}))
  assert_eq(dist:support():check(t({0.5, 2})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {2})
end)

test("LKJCholesky support and event shape", function()
  local dist = d.LKJCholesky(3, t(1))
  assert_true(dist:support() == d.constraints.corr_cholesky)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {3, 3})
end)

test("Wishart support and event shape", function()
  local dist = d.Wishart(t(4), torch.eye(2, { dtype = torch.float64 }))
  assert_true(dist:support() == d.constraints.positive_definite)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2, 2})
end)

test("LogisticNormal support, batch and event shapes", function()
  local dist = d.LogisticNormal(t({{0, 0}, {0, 0}}), t({{1, 1}, {1, 1}}))
  assert_true(dist:support() == d.constraints.simplex)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(dist:event_shape(), {3})
end)

test("metadata reflects expanded shapes", function()
  assert_eq(d.InverseGamma(t(3), t(2)):expand({2}):batch_shape(), {2})
  assert_eq(d.RelaxedBernoulli(t(0.5), t(0.3)):expand({2, 2}):batch_shape(),
    {2, 2})
  assert_eq(d.LogisticNormal(t({0, 0}), t({1, 1})):expand({2}):batch_shape(),
    {2})
end)

test("event_shape returns fresh tables", function()
  local dist = d.Wishart(t(4), torch.eye(2, { dtype = torch.float64 }))
  local event = dist:event_shape()
  event[1] = 99
  assert_eq(dist:event_shape()[1], 2)
end)
