-- batch_shape metadata uses full broadcast of all parameters.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Normal/Uniform batch_shape broadcast scalar+vector", function()
  assert_eq(d.Normal(t(0), t({1, 1})):batch_shape(), {2})
  assert_eq(d.Uniform(t({0, 0}), t(1)):batch_shape(), {2})
end)

test("Cauchy/Laplace batch_shape broadcast", function()
  assert_eq(d.Cauchy(t(0), t({1, 1})):batch_shape(), {2})
  assert_eq(d.Laplace(t({0, 0}), t(1)):batch_shape(), {2})
end)

test("LogNormal/Gumbel batch_shape broadcast", function()
  assert_eq(d.LogNormal(t(0), t({1, 1})):batch_shape(), {2})
  assert_eq(d.Gumbel(t({0, 0}), t(1)):batch_shape(), {2})
end)

test("Beta/Gamma batch_shape broadcast", function()
  assert_eq(d.Beta(t(2), t({3, 3})):batch_shape(), {2})
  assert_eq(d.Gamma(t({2, 2}), t(1)):batch_shape(), {2})
end)

test("Weibull/Pareto batch_shape broadcast", function()
  assert_eq(d.Weibull(t(1), t({2, 2})):batch_shape(), {2})
  assert_eq(d.Pareto(t({1, 1}), t(2)):batch_shape(), {2})
end)

test("broadcasted batch shapes expand correctly", function()
  assert_eq(d.Normal(t(0), t({1, 1})):batch_shape(), {2})
  assert_eq(d.Uniform(t(0), t(1)):batch_shape(), {})
  assert_eq(d.LogNormal(t(0), t(1)):batch_shape(), {})
end)

test("batch_shape remains a fresh table", function()
  local dist = d.Normal(t(0), t({1, 1}))
  local shape = dist:batch_shape()
  shape[1] = 99
  assert_eq(dist:batch_shape()[1], 2)
end)
