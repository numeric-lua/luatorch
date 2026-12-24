-- In-place truediv/matmul/addr/rsub/rdiv methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:truediv_ divides in place", function()
  local input = t({5, 6})
  local result = input:truediv_(2)
  assert_true(result == input)
  assert_eq(input:totable(), {2.5, 3})
end)

test("Tensor:matmul_ multiplies matrices in place", function()
  local input = t({{1, 2}, {3, 4}})
  local result = input:matmul_(t({{1, 0}, {0, 1}}))
  assert_true(result == input)
  assert_true(input:allclose(t({{1, 2}, {3, 4}})))
end)

test("Tensor:addr_ adds outer product in place", function()
  local input = t({{1, 0}, {0, 1}})
  local result = input:addr_(t({1, 0}), t({0, 1}))
  assert_true(result == input)
  assert_true(input:allclose(t({{1, 1}, {0, 1}})))
end)

test("Tensor:rsub_ subtracts from other in place", function()
  local input = t({2, 3})
  local result = input:rsub_(10)
  assert_true(result == input)
  assert_eq(input:totable(), {8, 7})
end)

test("Tensor:rdiv_ divides other by self in place", function()
  local input = t({2, 4})
  local result = input:rdiv_(8)
  assert_true(result == input)
  assert_eq(input:totable(), {4, 2})
end)

test("new in-place methods preserve dtype", function()
  local input = t({{1, 2}, {3, 4}})
  assert_eq(input:truediv_(2):dtype(), "float64")
  assert_eq(input:matmul_(t({{1, 0}, {0, 1}})):dtype(), "float64")
  assert_eq(t({5}):rdiv_(10):dtype(), "float64")
end)

test("new in-place methods validate shapes", function()
  local input = t({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}})
  assert_error(function()
    input:matmul_(t({{1, 2}, {3, 4}}))
  end, "shapes")
end)
