-- Top-level arithmetic aliases.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.multiply", function()
  assert_eq(torch.multiply(t({2, 3}), 4):totable(), {8, 12})
end)

test("torch.subtract", function()
  assert_eq(torch.subtract(t({5, 7}), 2):totable(), {3, 5})
end)

test("torch.power", function()
  assert_eq(torch.power(t({2, 3}), 2):totable(), {4, 9})
end)

test("torch.cbrt", function()
  local output = torch.cbrt(t({8, -27, 0}))
  assert_near(output:get(1), 2, 1e-9)
  assert_near(output:get(2), -3, 1e-9)
end)

test("torch.floordiv", function()
  assert_eq(torch.floordiv(t({7, -7}), 2):totable(), {3, -4})
end)

test("aliases preserve dtypes and broadcasting", function()
  local a = t({{1, 2}, {3, 4}})
  assert_eq(torch.multiply(a, t({2, 3})):totable(), {{2, 6}, {6, 12}})
  assert_eq(torch.power(a, 2):dtype(), "float64")
end)

test("aliases validate tensor inputs", function()
  assert_error(function() torch.multiply(1, 2) end, "tensor")
  assert_error(function() torch.cbrt(1) end, "tensor")
  assert_error(function() torch.floordiv(1, 2) end, "tensor")
end)
