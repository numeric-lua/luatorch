-- Additional rsample methods.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Laplace:rsample", function()
  local sample = d.Laplace(t(0), t(1)):rsample({3})
  assert_shape(sample, {3})
  assert_eq(sample:dtype(), "float64")
end)

test("Cauchy:rsample", function()
  local sample = d.Cauchy(t(0), t(1)):rsample({2})
  assert_shape(sample, {2})
end)

test("HalfNormal:rsample returns non-negative values", function()
  local sample = d.HalfNormal(t(1)):rsample({4})
  assert_shape(sample, {4})
  assert_true(sample:min():item() >= 0)
end)

test("MultivariateNormal:rsample returns events", function()
  local dist = d.MultivariateNormal(t({0, 0}), torch.eye(2,
    { dtype = torch.float64 }))
  local sample = dist:rsample()
  assert_shape(sample, {2})
  local batch = dist:rsample({3})
  assert_shape(batch, {3, 2})
end)

test("LowRankMultivariateNormal:rsample returns events", function()
  local dist = d.LowRankMultivariateNormal(t({0, 0}), t({{1}, {2}}),
    t({1, 1}))
  local sample = dist:rsample()
  assert_shape(sample, {2})
  assert_eq(sample:dtype(), "float64")
end)

test("new rsample methods preserve shapes and dtypes", function()
  local sample = d.Cauchy(t(0), t(1)):rsample({2})
  assert_shape(sample, {2})
  assert_eq(sample:dtype(), "float64")
end)

test("new rsample methods validate unknown shapes", function()
  local dist = d.Laplace(t(0), t(1))
  assert_error(function() dist:rsample("bad") end, "shape")
end)
