-- In-place bitwise Tensor methods.

local torch = require("torch")

local function ints(x)
  return torch.tensor(x, { dtype = torch.int64 })
end

test("Tensor:bitwise_and_ mutates in place", function()
  local input = ints({3, 6})
  local result = input:bitwise_and_(ints({1, 3}))
  assert_true(result == input)
  assert_eq(input:totable(), {1, 2})
end)

test("Tensor:bitwise_or_ mutates in place", function()
  local input = ints({3, 4})
  input:bitwise_or_(ints({1, 2}))
  assert_eq(input:totable(), {3, 6})
end)

test("Tensor:bitwise_xor_ mutates in place", function()
  local input = ints({3, 7})
  input:bitwise_xor_(ints({1, 3}))
  assert_eq(input:totable(), {2, 4})
end)

test("Tensor:bitwise_not_ mutates in place", function()
  local input = ints({0, 3})
  input:bitwise_not_()
  assert_eq(input:totable(), {-1, -4})
end)

test("Tensor shift in-place methods", function()
  local input = ints({1, 2, 3})
  input:bitwise_left_shift_(2)
  assert_eq(input:totable(), {4, 8, 12})
  input:bitwise_right_shift_(2)
  assert_eq(input:totable(), {1, 2, 3})
end)

test("in-place methods preserve dtypes", function()
  local input = ints({3, 5})
  assert_eq(input:bitwise_and_(input):dtype(), "int64")
  assert_eq(input:bitwise_left_shift_(1):dtype(), "int64")
end)

test("in-place methods reject incompatible shapes", function()
  local input = ints({1, 2})
  local other = ints({1, 2, 3})
  assert_error(function() input:bitwise_and_(other) end, "shape")
end)
