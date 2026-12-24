-- Top-level logical in-place aliases and torch.radd.

local torch = require("torch")

local function ints(x)
  return torch.tensor(x, { dtype = torch.int64 })
end

test("torch.logical_and_ mutates in place", function()
  local input = ints({0, 1, 2})
  local result = torch.logical_and_(input, ints({0, 0, 1}))
  assert_true(result == input)
  assert_eq(input:totable(), {0, 0, 1})
end)

test("torch.logical_or_ mutates in place", function()
  local input = ints({0, 1, 2})
  torch.logical_or_(input, ints({0, 0, 1}))
  assert_eq(input:totable(), {0, 1, 1})
end)

test("torch.logical_xor_ mutates in place", function()
  local input = ints({0, 1, 2})
  torch.logical_xor_(input, ints({0, 0, 1}))
  assert_eq(input:totable(), {0, 1, 0})
end)

test("torch.logical_not_ mutates in place", function()
  local input = ints({0, 1, 2})
  torch.logical_not_(input)
  assert_eq(input:totable(), {1, 0, 0})
end)

test("torch.radd adds normally", function()
  local input = torch.tensor({1, 2}, { dtype = torch.float64 })
  assert_eq(torch.radd(input, 3):totable(), {4, 5})
end)

test("new aliases preserve dtypes", function()
  local input = ints({1, 0})
  assert_eq(torch.logical_and_(input, ints({1, 1})):dtype(), "int64")
  assert_eq(torch.radd(torch.tensor({1}, { dtype = torch.float64 }), 2):dtype(),
    "float64")
end)

test("new aliases validate tensor inputs", function()
  assert_error(function() torch.logical_and_(1, 2) end, "tensor")
  assert_error(function() torch.logical_not_(1) end, "tensor")
  assert_error(function() torch.radd(1, 2) end, "tensor")
end)
