local torch = require("torch")

test("fusion returns multiple outputs", function()
  local a = torch.tensor({ 1.0, 2.0, 3.0 })
  local b = torch.tensor({ 4.0, 5.0, 6.0 })
  local fused = torch.fuse(function(x, y)
    return x + y, x * y, x:sin()
  end)
  local sum, product, sine = fused(a, b)
  local expected_sum, expected_product, expected_sine = a + b, a * b, a:sin()
  for i = 1, 3 do
    assert_near(sum:get(i), expected_sum:get(i), 1e-5)
    assert_near(product:get(i), expected_product:get(i), 1e-5)
    assert_near(sine:get(i), expected_sine:get(i), 1e-5)
  end
  assert_eq(sum:sizes(), { 3 })
  -- Second call uses the cached multi-output kernel and must not overflow.
  local sum2, product2 = fused(a, b)
  assert_true(sum2:allclose(sum, 1e-6))
  assert_true(product2:allclose(product, 1e-6))
end)

test("multi-output fallback still returns all values", function()
  local a = torch.tensor({ 1.0, 2.0 })
  local b = torch.tensor({ 3.0, 4.0 })
  local fused = torch.fuse(function(x, y)
    return x:matmul(y), x + y
  end)
  local first, second = fused(a, b)
  assert_eq(first:numel(), 1)
  assert_eq(second:sizes(), { 2 })
end)

test("multi-output works with the Lua backend", function()
  local a = torch.tensor({ 1.0, 2.0 })
  local fused = torch.fuse(function(x) return x + 1, x * 2 end,
    { backend = "lua" })
  local first, second = fused(a)
  assert_eq(first:totable(), { 2, 3 })
  assert_eq(second:totable(), { 2, 4 })
end)
