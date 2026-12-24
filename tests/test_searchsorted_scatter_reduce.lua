-- searchsorted/bucketize and in-place reduce scatter methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:searchsorted locates sorted positions", function()
  local sorted = t({1, 3, 5, 7})
  local values = t({0, 3, 6})
  assert_eq(values:searchsorted(sorted):totable(), {1, 2, 4})
  assert_eq(values:searchsorted(sorted, true):totable(), {1, 3, 4})
end)

test("Tensor:bucketize finds bucket indices", function()
  local input = t({0.2, 2.0, 4.5})
  local boundaries = t({1, 2, 3, 4})
  assert_eq(input:bucketize(boundaries):totable(), {1, 2, 5})
end)

test("Tensor:scatter_reduce_ sums in place", function()
  local input = t({{1, 2}, {3, 4}})
  local index = torch.tensor({{1}, {2}}, { dtype = torch.int64 })
  local source = t({{10}, {20}})
  local result = input:scatter_reduce_(2, index, source, "sum")
  assert_true(result == input)
  assert_eq(input:totable(), {{11, 2}, {3, 24}})
end)

test("Tensor:index_reduce_ applies prod in place", function()
  local input = t({2, 3, 4})
  local index = torch.tensor({1, 3}, { dtype = torch.int64 })
  local source = t({5, 10})
  local result = input:index_reduce_(1, index, source, "prod")
  assert_true(result == input)
  assert_eq(input:totable(), {10, 3, 40})
end)

test("torch.scatter_reduce_ delegates", function()
  local input = t({{1, 2}, {3, 4}})
  local index = torch.tensor({{1}, {2}}, { dtype = torch.int64 })
  local source = t({{10}, {20}})
  torch.scatter_reduce_(input, 2, index, source, "sum")
  assert_eq(input:totable(), {{11, 2}, {3, 24}})
end)

test("reduce methods preserve dtypes", function()
  local input = t({{1, 2}, {3, 4}})
  local index = torch.tensor({{1}, {2}}, { dtype = torch.int64 })
  local source = t({{10}, {20}})
  assert_eq(input:scatter_reduce_(2, index, source, "sum"):dtype(), "float64")
  local vector = t({2, 3})
  local index1 = torch.tensor({1}, { dtype = torch.int64 })
  assert_eq(vector:index_reduce_(1, index1, t({5}), "prod"):dtype(),
    "float64")
end)

test("new methods validate tensor arguments", function()
  local sorted = t({1, 2})
  local values = t({1})
  assert_error(function() values:searchsorted(1) end, "tensor")
  assert_error(function() values:bucketize(1) end, "boundaries")
  assert_error(function() torch.scatter_reduce_(1, 1, 1, 1, "sum") end,
    "tensor")
end)
