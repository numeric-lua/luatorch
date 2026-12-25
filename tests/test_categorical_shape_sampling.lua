-- Explicit sample shapes for Categorical/OneHotCategorical and validation.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Categorical:sample honors explicit shapes", function()
  local dist = d.Categorical(t({0.3, 0.7}))
  local sample = dist:sample({2, 2})
  assert_shape(sample, {2, 2})
  assert_eq(sample:dtype(), "int64")
  assert_true(sample:min():item() >= 1)
  assert_true(sample:max():item() <= 2)
end)

test("Categorical:sample honors batched shapes", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  local sample = dist:sample({2})
  assert_shape(sample, {2, 2})
  assert_true(sample:min():item() >= 1)
end)

test("OneHotCategorical:sample honors explicit shapes", function()
  local dist = d.OneHotCategorical(t({0.3, 0.7}))
  local sample = dist:sample({2, 2})
  assert_shape(sample, {2, 2, 2})
  assert_true(sample:sum(3):allclose(torch.ones(2, 2), 1e-12, 1e-12))
end)

test("OneHotCategorical:sample honors batched shapes", function()
  local dist = d.OneHotCategorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  local sample = dist:sample({2})
  assert_shape(sample, {2, 2, 2})
  assert_true(sample:sum(3):allclose(torch.ones(2, 2), 1e-12, 1e-12))
end)

test("default Categorical/OneHot sample shapes are preserved", function()
  local categorical = d.Categorical(t({0.3, 0.7}))
  assert_eq(categorical:sample():dim(), 0)
  local onehot = d.OneHotCategorical(t({0.3, 0.7}))
  assert_shape(onehot:sample(), {2})
end)

test("distribution sample shape validation rejects invalid inputs", function()
  local dist = d.Gamma(t(2), t(1))
  assert_error(function() dist:sample("bad") end, "number or table")
  assert_error(function() dist:sample({1.5}) end, "integers")
  assert_error(function() dist:sample({-1}) end, "integers")
end)

test("Categorical shape sampling preserves dtype", function()
  local dist = d.Categorical(t({0.3, 0.7}))
  assert_eq(dist:sample({2}):dtype(), "int64")
  local onehot = d.OneHotCategorical(t({0.3, 0.7}))
  assert_eq(onehot:sample({2}):dtype(), "float64")
end)
