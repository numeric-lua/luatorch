-- rsample methods on reparameterizable distributions.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Uniform:rsample returns samples in bounds", function()
  local dist = d.Uniform(t(0), t(1))
  local sample = dist:rsample()
  assert_eq(sample:dim(), 0)
  assert_true(sample:min():item() >= 0)
  assert_true(sample:max():item() <= 1)
end)

test("Gumbel:rsample returns the right shape", function()
  local dist = d.Gumbel(t(0), t(1))
  local sample = dist:rsample({3})
  assert_shape(sample, {3})
  assert_eq(sample:dtype(), "float64")
end)

test("LogNormal:rsample returns positive values", function()
  local dist = d.LogNormal(t(0), t(0.5))
  local sample = dist:rsample({4})
  assert_shape(sample, {4})
  assert_true(sample:min():item() > 0)
end)

test("Independent:rsample delegates to base", function()
  local base = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.Independent(base, 1)
  local sample = dist:rsample({2})
  assert_shape(sample, {2, 2})
  assert_eq(sample:dtype(), "float64")
end)

test("TransformedDistribution:rsample delegates through transform", function()
  local base = d.Normal(t(0), t(1))
  local dist = d.TransformedDistribution(base,
    d.transforms.ExpTransform())
  local sample = dist:rsample({2})
  assert_shape(sample, {2})
  assert_true(sample:min():item() > 0)
end)

test("rsample preserves shapes and dtypes", function()
  local dist = d.Uniform(t(0), t(1))
  local scalar = dist:rsample()
  assert_eq(scalar:dim(), 0)
  assert_eq(scalar:dtype(), "float64")
  assert_eq(dist:rsample({2, 3}):dtype(), "float64")
end)

test("rsample validates shape arguments", function()
  local dist = d.Uniform(t(0), t(1))
  assert_error(function() dist:rsample("bad") end, "shape")
end)
