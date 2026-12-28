-- enumerate_support for Bernoulli/Binomial/Categorical/OneHot and
-- straight-through rsample.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Bernoulli enumerate_support expands over batch", function()
  local dist = d.Bernoulli(t({0.3, 0.7}))
  local support = dist:enumerate_support()
  assert_shape(support, {2, 2})
  assert_eq(support:get(1, 1), 0)
  assert_eq(support:get(2, 1), 1)
  local unexpanded = dist:enumerate_support(false)
  assert_shape(unexpanded, {2, 1})
end)

test("Binomial enumerate_support covers 0..total_count", function()
  local dist = d.Binomial(t(3), t({0.3, 0.7}))
  local support = dist:enumerate_support()
  assert_shape(support, {4, 2})
  assert_eq(support:get(1, 1), 0)
  assert_eq(support:get(4, 1), 3)
end)

test("Binomial enumerate_support rejects heterogeneous counts", function()
  local dist = d.Binomial(t({2, 3}), t({0.3, 0.7}))
  assert_error(function() dist:enumerate_support() end, "homogeneous")
end)

test("Categorical enumerate_support enumerates 1..K", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  local support = dist:enumerate_support()
  assert_shape(support, {2, 2})
  assert_eq(support:get(1, 1), 1)
  assert_eq(support:get(2, 1), 2)
  assert_eq(support:dtype(), "int64")
end)

test("OneHotCategorical enumerate_support returns one-hot rows", function()
  local dist = d.OneHotCategorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  local support = dist:enumerate_support()
  assert_shape(support, {2, 2, 2})
  assert_true(support:sum(3):allclose(torch.ones(2, 2), 1e-12, 1e-12))
  local unexpanded = dist:enumerate_support(false)
  assert_shape(unexpanded, {2, 1, 2})
end)

test("OneHotCategoricalStraightThrough rsample returns one-hot samples", function()
  local dist = d.OneHotCategoricalStraightThrough(t({0.3, 0.7}))
  local sample = dist:rsample({2})
  assert_shape(sample, {2, 2})
  assert_true(sample:sum(2):allclose(t({1, 1}), 1e-12, 1e-12))
end)

test("enumerate_support preserves dtypes", function()
  assert_eq(d.Bernoulli(t(0.5)):enumerate_support():dtype(), "float64")
  assert_eq(d.Binomial(t(2), t(0.5)):enumerate_support():dtype(), "float64")
  assert_eq(d.OneHotCategorical(t({0.3, 0.7})):enumerate_support():dtype(),
    "float64")
end)
