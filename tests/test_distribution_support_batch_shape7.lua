-- Metadata for FisherSnedecor, Kumaraswamy, VonMises,
-- RelaxedOneHotCategorical, MultivariateNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("FisherSnedecor support and batch shape", function()
  local dist = d.FisherSnedecor(t(2), t({3, 4}))
  assert_true(dist:support() == d.constraints.positive)
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
end)

test("Kumaraswamy support is unit interval", function()
  local dist = d.Kumaraswamy(t(2), t(3))
  assert_eq(dist:support():check(t({0.5, 2})):totable(), {true, false})
  assert_eq(dist:batch_shape(), {})
end)

test("VonMises support is real", function()
  local dist = d.VonMises(t({0, 1}), t(1))
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {2})
end)

test("RelaxedOneHotCategorical support and event shape", function()
  local dist = d.RelaxedOneHotCategorical(t(0.5), t({0.3, 0.7}))
  assert_true(dist:support() == d.constraints.simplex)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("MultivariateNormal support and shapes", function()
  local dist = d.MultivariateNormal(t({0, 0}),
    torch.eye(2, { dtype = torch.float64 }))
  assert_true(dist:support() == d.constraints.real_vector)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("metadata reflects expanded shapes", function()
  assert_eq(d.FisherSnedecor(t(2), t(3)):expand({2}):batch_shape(), {2})
  assert_eq(d.VonMises(t(0), t(1)):expand({2, 2}):batch_shape(), {2, 2})
  assert_eq(d.Kumaraswamy(t(2), t(3)):expand({3}):batch_shape(), {3})
end)

test("event_shape returns fresh tables", function()
  local dist = d.MultivariateNormal(t({0, 0}),
    torch.eye(2, { dtype = torch.float64 }))
  local event = dist:event_shape()
  event[1] = 99
  assert_eq(dist:event_shape()[1], 2)
  local batch = dist:batch_shape()
  assert_eq(#batch, 0)
end)
