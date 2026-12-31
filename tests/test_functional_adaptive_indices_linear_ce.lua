-- adaptive_max_pool*_with_indices, assert_int_or_pair, linear_cross_entropy.

local torch = require("torch")
local F = torch.nn.functional

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("adaptive_max_pool1d_with_indices returns values and indices", function()
  local input = t({{1, 4, 2, 3}})
  local values, indices = F.adaptive_max_pool1d_with_indices(input, 2)
  local expected, expected_indices = F.adaptive_max_pool1d(input, 2, true)
  assert_true(values:allclose(expected, 1e-12, 1e-12))
  assert_true(indices:allclose(expected_indices, 1e-12, 1e-12))
  assert_shape(values, {1, 2})
  assert_shape(indices, {1, 2})
end)

test("adaptive_max_pool2d_with_indices returns values and indices", function()
  local input = torch.arange(1, 17, { dtype = torch.float64 })
    :reshape(1, 1, 4, 4)
  local values, indices = F.adaptive_max_pool2d_with_indices(input, {2, 2})
  local expected, expected_indices = F.adaptive_max_pool2d(input, {2, 2},
    true)
  assert_true(values:allclose(expected, 1e-12, 1e-12))
  assert_true(indices:allclose(expected_indices, 1e-12, 1e-12))
  assert_shape(values, {1, 1, 2, 2})
end)

test("adaptive_max_pool3d_with_indices returns values and indices", function()
  local input = torch.arange(1, 9, { dtype = torch.float64 })
    :reshape(1, 1, 2, 2, 2)
  local values, indices = F.adaptive_max_pool3d_with_indices(input, {1, 1, 1})
  local expected, expected_indices = F.adaptive_max_pool3d(input, {1, 1, 1},
    true)
  assert_true(values:allclose(expected, 1e-12, 1e-12))
  assert_true(indices:allclose(expected_indices, 1e-12, 1e-12))
  assert_near(values:item(), 8, 1e-12)
end)

test("assert_int_or_pair accepts numbers and pairs", function()
  assert_eq(F.assert_int_or_pair(3, "k"), 3)
  local pair = { 2, 4 }
  assert_true(F.assert_int_or_pair(pair, "k") == pair)
end)

test("assert_int_or_pair rejects invalid values with message", function()
  assert_error(function()
    F.assert_int_or_pair({ 1, 2, 3 }, "kernel_size", "{} must be int or pair")
  end, "kernel_size must be int or pair")
  assert_error(function()
    F.assert_int_or_pair("bad", "k")
  end, "k must be an int or pair")
end)

test("linear_cross_entropy matches linear plus cross_entropy", function()
  local input = t({{1, 2}, {3, 4}})
  local weight = t({{0.5, 0.5}, {0.1, 0.2}})
  local bias = t({0.1, -0.1})
  local target = torch.tensor({1, 2}, { dtype = torch.int64 })
  local actual = F.linear_cross_entropy(input, weight, target,
    { linear_bias = bias })
  local expected = F.cross_entropy(F.linear(input, weight, bias), target)
  assert_true(actual:allclose(expected, 1e-12, 1e-12))
end)

test("linear_cross_entropy forwards reduction and validates options", function()
  local input = t({{1, 2}, {3, 4}})
  local weight = t({{0.5, 0.5}, {0.1, 0.2}})
  local target = torch.tensor({1, 2}, { dtype = torch.int64 })
  local summed = F.linear_cross_entropy(input, weight, target,
    { reduction = "sum" })
  local mean = F.linear_cross_entropy(input, weight, target,
    { reduction = "mean" })
  assert_near(summed:item(), 2 * mean:item(), 1e-12)
  assert_error(function()
    F.linear_cross_entropy(input, weight, target, 1)
  end, "options must be a table")
end)
