-- bitwise_not and shift helpers.

local torch = require("torch")

test("torch.bitwise_not", function()
  local input = torch.tensor({0, -1, 5}, { dtype = torch.int64 })
  local output = torch.bitwise_not(input)
  assert_eq(output:get(1), -1)
  assert_eq(output:get(2), 0)
  assert_eq(output:get(3), -6)
end)

test("Tensor:bitwise_not delegates", function()
  local input = torch.tensor({0, 3}, { dtype = torch.int64 })
  assert_eq(input:bitwise_not():totable(), {-1, -4})
end)

test("torch.bitwise_left_shift", function()
  local input = torch.tensor({1, 2, 3}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_left_shift(input, 2):totable(), {4, 8, 12})
end)

test("torch.bitwise_right_shift", function()
  local input = torch.tensor({4, 8, 12}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_right_shift(input, 2):totable(), {1, 2, 3})
end)

test("Tensor shift methods broadcast", function()
  local input = torch.tensor({1, 2}, { dtype = torch.int64 })
  local shifts = torch.tensor({1, 2}, { dtype = torch.int64 })
  assert_eq(input:bitwise_left_shift(shifts):totable(), {2, 8})
  assert_eq(torch.bitwise_right_shift(input, shifts):totable(), {0, 0})
end)

test("bitwise helpers preserve dtypes", function()
  local input = torch.tensor({3, 5}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_not(input):dtype(), "int64")
  assert_eq(torch.bitwise_left_shift(input, 1):dtype(), "int64")
  assert_eq(torch.bitwise_right_shift(input, 1):dtype(), "int64")
end)

test("bitwise helpers validate inputs", function()
  assert_error(function() torch.bitwise_not(1) end, "tensor")
  assert_error(function() torch.bitwise_left_shift(1, 2) end, "tensor")
end)
