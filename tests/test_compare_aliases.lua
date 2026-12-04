-- Comparison aliases: greater, less, greater_equal, less_equal, not_equal.

local torch = require("torch")

test("greater and less compare against scalars", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.greater(x, 2):totable(), {false, false, true})
  assert_eq(torch.less(x, 2):totable(), {true, false, false})
end)

test("greater_equal and less_equal include equality", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.greater_equal(x, 2):totable(), {false, true, true})
  assert_eq(torch.less_equal(x, 2):totable(), {true, true, false})
end)

test("not_equal is the complement of equality", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.not_equal(x, 2):totable(), {true, false, true})
  assert_eq(torch.not_equal(x, 2):dtype(), "bool")
end)

test("comparisons support tensor operands and broadcasting", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local y = torch.tensor({2, 2}, {dtype = torch.float64})
  assert_eq(torch.greater(x, y):totable(), {{false, false}, {true, true}})
  assert_eq(torch.less_equal(x, 2):totable(), {{true, true}, {false, false}})
end)

test("comparisons preserve bool dtype for float16", function()
  local half = torch.tensor({0.5, 1.5}, {dtype = torch.float16})
  assert_eq(torch.greater(half, 1):dtype(), "bool")
  assert_eq(torch.not_equal(half, 1):totable(), {true, true})
end)

test("comparisons handle NaN consistently", function()
  local x = torch.tensor({0 / 0, 1}, {dtype = torch.float64})
  assert_eq(torch.not_equal(x, x):totable(), {true, false})
  assert_eq(torch.greater(x, 0):totable(), {false, true})
end)

test("comparison aliases validate tensors", function()
  assert_error(function() torch.greater(1, 2) end, "expects a tensor")
  assert_error(function() torch.less(1, 2) end, "expects a tensor")
  assert_error(function() torch.greater_equal(1, 2) end, "expects a tensor")
  assert_error(function() torch.less_equal(1, 2) end, "expects a tensor")
  assert_error(function() torch.not_equal(1, 2) end, "expects a tensor")
end)
