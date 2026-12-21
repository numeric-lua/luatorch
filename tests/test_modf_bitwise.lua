-- modf and bitwise helpers.

local torch = require("torch")

test("torch.modf splits integer and fractional parts", function()
  local input = torch.tensor({2.75, -2.75}, { dtype = torch.float64 })
  local integer, fraction = torch.modf(input)
  assert_eq(integer:totable(), {2, -2})
  assert_true(fraction:allclose(
    torch.tensor({0.75, -0.75}, { dtype = torch.float64 })))
end)

test("Tensor:modf delegates", function()
  local input = torch.tensor({1.25}, { dtype = torch.float64 })
  local integer, fraction = input:modf()
  assert_eq(integer:get(1), 1)
  assert_near(fraction:get(1), 0.25, 1e-12)
end)

test("torch.bitwise_and", function()
  local a = torch.tensor({3, 6}, { dtype = torch.int64 })
  local b = torch.tensor({1, 3}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_and(a, b):totable(), {1, 2})
end)

test("torch.bitwise_or", function()
  local a = torch.tensor({3, 4}, { dtype = torch.int64 })
  local b = torch.tensor({1, 2}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_or(a, b):totable(), {3, 6})
end)

test("torch.bitwise_xor", function()
  local a = torch.tensor({3, 7}, { dtype = torch.int64 })
  local b = torch.tensor({1, 3}, { dtype = torch.int64 })
  assert_eq(torch.bitwise_xor(a, b):totable(), {2, 4})
end)

test("modf and bitwise methods preserve dtypes", function()
  local floats = torch.tensor({1.5}, { dtype = torch.float64 })
  local integer, fraction = floats:modf()
  assert_eq(integer:dtype(), "float64")
  assert_eq(fraction:dtype(), "float64")
  local a = torch.tensor({3, 6}, { dtype = torch.int64 })
  assert_eq(a:bitwise_and(a):dtype(), "int64")
end)

test("bitwise helpers validate tensor arguments", function()
  assert_error(function() torch.bitwise_and(1, 2) end, "tensors")
  assert_error(function() torch.modf(1) end, "tensor")
end)
