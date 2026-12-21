-- Arithmetic alias Tensor methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:multiply", function()
  local input = t({2, 3})
  assert_eq(input:multiply(4):totable(), {8, 12})
end)

test("Tensor:subtract", function()
  local input = t({5, 7})
  assert_eq(input:subtract(2):totable(), {3, 5})
end)

test("Tensor:power", function()
  local input = t({2, 3})
  assert_eq(input:power(2):totable(), {4, 9})
end)

test("Tensor:cbrt", function()
  local input = t({8, -27, 0})
  local output = input:cbrt()
  assert_near(output:get(1), 2, 1e-9)
  assert_near(output:get(2), -3, 1e-9)
  assert_near(output:get(3), 0, 1e-9)
end)

test("Tensor:floordiv", function()
  local input = t({7, -7})
  assert_eq(input:floordiv(2):totable(), {3, -4})
end)

test("arithmetic aliases preserve dtypes", function()
  local input = t({2, 3})
  assert_eq(input:multiply(2):dtype(), "float64")
  assert_eq(input:power(2):dtype(), "float64")
  assert_eq(input:cbrt():dtype(), "float64")
end)

test("arithmetic aliases broadcast tensors", function()
  local a = t({{1, 2}, {3, 4}})
  local b = t({2, 3})
  assert_eq(a:multiply(b):totable(), {{2, 6}, {6, 12}})
  assert_eq(a:subtract(b):totable(), {{-1, -1}, {1, 1}})
end)
