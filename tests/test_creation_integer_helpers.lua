-- asarray, scalar_tensor, range, gcd, lcm.

local torch = require("torch")

test("asarray converts tables and preserves tensors", function()
  local a = torch.asarray({1, 2}, torch.float64)
  assert_eq(a:dtype(), "float64")
  assert_eq(a:totable(), {1, 2})
  local original = torch.tensor({3, 4}, {dtype = torch.int64})
  assert_true(torch.asarray(original) == original)
end)

test("scalar_tensor creates a 0-D tensor", function()
  local value = torch.scalar_tensor(5, {dtype = torch.float64})
  assert_eq(value:dim(), 0)
  assert_eq(value:item(), 5)
  assert_eq(value:dtype(), "float64")
end)

test("range includes the endpoint", function()
  assert_eq(torch.range(1, 4):totable(), {1, 2, 3, 4})
  assert_eq(torch.range(4, 1, -1):totable(), {4, 3, 2, 1})
  assert_eq(torch.range(1, 5, 2):totable(), {1, 3, 5})
end)

test("range supports fractional steps", function()
  local values = torch.range(0, 1, 0.5)
  assert_eq(values:totable(), {0, 0.5, 1})
end)

test("gcd computes elementwise greatest common divisor", function()
  local a = torch.tensor({12, 18, 0}, {dtype = torch.int64})
  local b = torch.tensor({8, 12, 5}, {dtype = torch.int64})
  assert_eq(torch.gcd(a, b):totable(), {4, 6, 5})
  assert_eq(torch.gcd(12, 8):item(), 4)
end)

test("lcm computes elementwise least common multiple", function()
  local a = torch.tensor({12, 18, 0}, {dtype = torch.int64})
  local b = torch.tensor({8, 12, 5}, {dtype = torch.int64})
  assert_eq(torch.lcm(a, b):totable(), {24, 36, 0})
end)

test("creation and integer helpers validate inputs", function()
  assert_error(function() torch.scalar_tensor({1}) end, "scalar")
  assert_error(function() torch.range(1, 5, 0) end, "zero")
  assert_error(function() torch.range("a", 2) end, "numeric")
end)
