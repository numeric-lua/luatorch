-- rsample aliases for Beta, Dirichlet, Gamma, StudentT, Weibull.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Beta:rsample returns values in (0, 1)", function()
  local sample = d.Beta(t(2), t(3)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() > 0)
  assert_true(sample:max():item() < 1)
end)

test("Dirichlet:rsample returns simplex vectors", function()
  local sample = d.Dirichlet(t({1, 2, 3})):rsample({2})
  assert_shape(sample, {2, 3})
  assert_true(sample:sum(2):allclose(t({1, 1}), 1e-9, 1e-9))
end)

test("Gamma:rsample returns non-negative values", function()
  local sample = d.Gamma(t(2), t(1)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() >= 0)
end)

test("StudentT:rsample returns requested shape", function()
  local sample = d.StudentT(t(3)):rsample({3})
  assert_shape(sample, {3})
  assert_eq(sample:dtype(), "float64")
end)

test("Weibull:rsample returns non-negative values", function()
  local sample = d.Weibull(t(1), t(2)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() >= 0)
end)

test("new rsample aliases preserve dtypes", function()
  assert_eq(d.Beta(t(2), t(3)):rsample({2}):dtype(), "float64")
  assert_eq(d.Gamma(t(2), t(1)):rsample({2}):dtype(), "float64")
  assert_eq(d.StudentT(t(3)):rsample({2}):dtype(), "float64")
end)

test("new rsample aliases accept numeric shapes", function()
  local dist = d.Gamma(t(2), t(1))
  assert_shape(dist:rsample(2), {2})
end)
