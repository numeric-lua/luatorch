-- Additional padding modules: ReplicationPad1d/3d, CircularPad1d/2d,
-- ConstantPad3d.

local torch = require("torch")
local nn = require("torch.nn")

test("ReplicationPad1d repeats the edge values", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(nn.ReplicationPad1d({2, 1})(input):totable(),
    {1, 1, 1, 2, 3, 3})
  assert_eq(nn.ReplicationPad1d(0)(input):totable(), {1, 2, 3})
end)

test("CircularPad1d wraps values around the last dimension", function()
  local input = torch.tensor({1, 2, 3, 4}, {dtype = torch.float64})
  assert_eq(nn.CircularPad1d({2, 1})(input):totable(),
    {3, 4, 1, 2, 3, 4, 1})
end)

test("CircularPad2d wraps both spatial dimensions", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64})
  assert_eq(nn.CircularPad2d(1)(input):totable(), {
    {6, 4, 5, 6, 4},
    {3, 1, 2, 3, 1},
    {6, 4, 5, 6, 4},
    {3, 1, 2, 3, 1},
  })
end)

test("ConstantPad3d pads the last three dimensions", function()
  local input = torch.ones(1, 1, 1, {dtype = torch.float64})
  local output = nn.ConstantPad3d(1, 5)(input)
  assert_shape(output, {3, 3, 3})
  assert_eq(output:get(1, 1, 1), 5)
  assert_eq(output:get(2, 2, 2), 1)
end)

test("ReplicationPad3d repeats border planes", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}},
    {dtype = torch.float64})
  local output = nn.ReplicationPad3d(1)(input)
  assert_shape(output, {1, 4, 4, 4})
  local center = output:narrow(2, 2, 2):narrow(3, 2, 2):narrow(4, 2, 2)
  assert_eq(center:totable(), input:totable())
end)

test("circular padding preserves gradients through concatenation", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64,
    requires_grad = true})
  nn.CircularPad1d(1)(input):sum():backward()
  assert_shape(input:grad(), {3})
end)

test("new padding modules validate their arguments", function()
  assert_error(function() nn.CircularPad1d(5)(torch.zeros(4)) end,
    "cannot exceed")
  assert_error(function() nn.ConstantPad3d({1, 2, 3}) end, "six values")
  assert_error(function() nn.ReplicationPad3d(-1) end, "non-negative")
  assert_error(function() nn.CircularPad2d({1, 2, 3}) end, "four values")
end)
