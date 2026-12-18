-- Explicit sample shapes for Poisson, NegativeBinomial, Dirichlet,
-- ContinuousBernoulli, and MultivariateNormal.

local torch = require("torch")
local distributions = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Poisson sample shape", function()
  local dist = distributions.Poisson(t({1, 2}))
  local sample = dist:sample({3})
  assert_shape(sample, {3, 2})
  assert_true(sample:min():item() >= 0)
end)

test("NegativeBinomial sample shape", function()
  local dist = distributions.NegativeBinomial(t(2), t(0.5))
  local sample = dist:sample({2, 2})
  assert_shape(sample, {2, 2})
  assert_true(sample:min():item() >= 0)
end)

test("Dirichlet sample shape normalizes last dimension", function()
  local dist = distributions.Dirichlet(t({1, 2, 3}))
  local sample = dist:sample({2})
  assert_shape(sample, {2, 3})
  assert_true(sample:sum(2):allclose(t({1, 1}), 1e-9, 1e-9))
end)

test("ContinuousBernoulli sample shape", function()
  local dist = distributions.ContinuousBernoulli(t({0.3, 0.7}))
  local sample = dist:sample({4})
  assert_shape(sample, {4, 2})
  assert_true(sample:min():item() >= 0)
  assert_true(sample:max():item() <= 1)
end)

test("MultivariateNormal sample shape", function()
  local dist = distributions.MultivariateNormal(
    torch.zeros(2, { dtype = torch.float64 }),
    torch.eye(2, 2, { dtype = torch.float64 }))
  local sample = dist:sample({2, 3})
  assert_shape(sample, {2, 3, 2})
end)

test("sample shapes preserve dtypes", function()
  assert_eq(distributions.Poisson(t(1)):sample({2}):dtype(), "float64")
  assert_eq(distributions.MultivariateNormal(
    torch.zeros(2, { dtype = torch.float64 }),
    torch.eye(2, 2, { dtype = torch.float64 })):sample({2}):dtype(),
    "float64")
end)

test("sample shape inputs are validated", function()
  local poisson = distributions.Poisson(t(1))
  assert_error(function() poisson:sample("bad") end, "number or table")
  local mvn = distributions.MultivariateNormal(
    torch.zeros(2, { dtype = torch.float64 }),
    torch.eye(2, 2, { dtype = torch.float64 }))
  assert_error(function() mvn:sample("bad") end, "number or table")
end)
