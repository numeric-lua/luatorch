-- In-place shape/metadata operations: transpose_, t_, flatten_, resize_,
-- resize_as_.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:transpose_ swaps dimensions in place", function()
  local input = t({{1, 2, 3}, {4, 5, 6}})
  local result = input:transpose_(1, 2)
  assert_true(result == input)
  assert_shape(input, {3, 2})
  assert_eq(input:get(1, 1), 1)
  assert_eq(input:get(1, 2), 4)
  assert_eq(input:get(3, 2), 6)
end)

test("Tensor:t_ transposes 2-D and no-ops for 1-D", function()
  local matrix = t({{1, 2}, {3, 4}})
  assert_shape(matrix:t_(), {2, 2})
  assert_eq(matrix:get(1, 2), 3)
  local vector = t({1, 2, 3})
  assert_shape(vector:t_(), {3})
  assert_true(vector:t_() == vector)
end)

test("Tensor:t_ rejects higher-rank tensors", function()
  assert_error(function() torch.ones(2, 2, 2):t_() end, "at most 2")
end)

test("Tensor:flatten_ flattens in place", function()
  local input = t({{1, 2}, {3, 4}})
  local result = input:flatten_()
  assert_true(result == input)
  assert_shape(input, {4})
  assert_eq(input:totable(), {1, 2, 3, 4})
end)

test("Tensor:resize_ reshapes same number of elements", function()
  local input = t({1, 2, 3, 4})
  local result = input:resize_(2, 2)
  assert_true(result == input)
  assert_shape(input, {2, 2})
  assert_eq(input:get(2, 1), 3)
end)

test("Tensor:resize_as_ adopts another shape", function()
  local input = t({1, 2, 3, 4})
  local other = torch.zeros(2, 2)
  local result = input:resize_as_(other)
  assert_true(result == input)
  assert_shape(input, {2, 2})
end)

test("resize methods validate sizes and element counts", function()
  local input = t({1, 2, 3, 4})
  assert_error(function() input:resize_(2, 3) end, "same number")
  assert_error(function() input:resize_(-1) end, "non-negative")
  assert_error(function() input:resize_as_(torch.zeros(3)) end,
    "same number")
  assert_error(function() input:resize_as_(1) end, "another tensor")
end)
