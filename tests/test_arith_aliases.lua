-- Arithmetic aliases: add, sub, mul, pow, mod.

local torch = require("torch")

test("add and sub support scalars and alpha", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.add(x, 1):totable(), {2, 3, 4})
  assert_eq(torch.add(x, 2, 3):totable(), {7, 8, 9})
  assert_eq(torch.sub(x, 1):totable(), {0, 1, 2})
  assert_eq(torch.sub(x, 2, 2):totable(), {-3, -2, -1})
end)

test("add and sub broadcast tensor operands", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local y = torch.tensor({10, 20}, {dtype = torch.float64})
  assert_eq(torch.add(x, y):totable(), {{11, 22}, {13, 24}})
  assert_eq(torch.sub(x, y):totable(), {{-9, -18}, {-7, -16}})
end)

test("mul and pow apply elementwise", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.mul(x, 2):totable(), {2, 4, 6})
  assert_eq(torch.pow(x, 2):totable(), {1, 4, 9})
  assert_eq(torch.pow(x, 0):totable(), {1, 1, 1})
end)

test("mod follows the divisor sign", function()
  local x = torch.tensor({-5, -4, 4, 5}, {dtype = torch.float64})
  assert_eq(torch.mod(x, 3):totable(), {1, 2, 1, 2})
  assert_eq(torch.mod(x, -3):totable(), {-2, -1, -2, -1})
end)

test("arithmetic aliases preserve integer and float dtypes", function()
  local integers = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_eq(torch.add(integers, 1):dtype(), "int64")
  assert_eq(torch.mul(integers, 2):dtype(), "int64")
  assert_eq(torch.pow(integers, 2):dtype(), "int64")
end)

test("arithmetic aliases remain differentiable", function()
  local x = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  torch.add(x, 2):sum():backward()
  assert_shape(x:grad(), {2})

  local y = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  torch.pow(y, 3):sum():backward()
  assert_shape(y:grad(), {2})
end)

test("arithmetic aliases validate tensors", function()
  assert_error(function() torch.add(1, 2) end, "expects a tensor")
  assert_error(function() torch.sub(1, 2) end, "expects a tensor")
  assert_error(function() torch.mul(1, 2) end, "expects a tensor")
  assert_error(function() torch.pow(1, 2) end, "expects a tensor")
  assert_error(function() torch.mod(1, 2) end, "expects a tensor")
end)
