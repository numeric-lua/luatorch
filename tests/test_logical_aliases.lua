-- Logical aliases: logical_and, logical_or, logical_not, logical_xor, eq.

local torch = require("torch")

local function truth()
  return torch.tensor({true, true, false, false}),
    torch.tensor({true, false, true, false})
end

test("logical_and and logical_or match the truth tables", function()
  local a, b = truth()
  assert_eq(torch.logical_and(a, b):totable(), {true, false, false, false})
  assert_eq(torch.logical_or(a, b):totable(), {true, true, true, false})
end)

test("logical_not negates the mask", function()
  local a = torch.tensor({true, false, true})
  assert_eq(torch.logical_not(a):totable(), {false, true, false})
end)

test("logical_xor matches the exclusive table", function()
  local a, b = truth()
  assert_eq(torch.logical_xor(a, b):totable(), {false, true, true, false})
end)

test("eq compares elementwise", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(torch.eq(x, 2):totable(), {false, true, false})
  assert_eq(torch.eq(x, 2):dtype(), "bool")
end)

test("logical aliases treat non-zero values as true", function()
  local a = torch.tensor({1, 0, 2}, {dtype = torch.float64})
  local b = torch.tensor({0, 3, 0}, {dtype = torch.float64})
  assert_eq(torch.logical_and(a, b):totable(), {false, false, false})
  assert_eq(torch.logical_or(a, b):totable(), {true, true, true})
  assert_eq(torch.logical_xor(a, b):totable(), {true, true, true})
end)

test("logical aliases broadcast and preserve bool dtype", function()
  local a = torch.tensor({{true, false}, {true, false}})
  local b = torch.tensor({true, true})
  assert_eq(torch.logical_and(a, b):totable(),
    {{true, false}, {true, false}})
  assert_eq(torch.logical_xor(a, b):dtype(), "bool")
end)

test("logical aliases validate tensors", function()
  assert_error(function() torch.logical_and(1, 2) end, "expects a tensor")
  assert_error(function() torch.logical_or(1, 2) end, "expects a tensor")
  assert_error(function() torch.logical_not(1) end, "expects a tensor")
  assert_error(function() torch.logical_xor(1, 2) end, "expects a tensor")
  assert_error(function() torch.eq(1, 2) end, "expects a tensor")
end)
