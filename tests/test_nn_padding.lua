-- Padding modules: ConstantPad1d/2d, ReflectionPad1d/2d, ReplicationPad2d.

local torch = require("torch")
local nn = require("torch.nn")

test("ConstantPad1d pads the last dimension", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  local output = nn.ConstantPad1d(1, 5)(input)
  assert_eq(output:totable(), {5, 1, 2, 3, 5})
  local pair = nn.ConstantPad1d({1, 2}, -1)(input)
  assert_eq(pair:totable(), {-1, 1, 2, 3, -1, -1})
  local matrix = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_shape(nn.ConstantPad1d(1)(matrix), {2, 4})
end)

test("ConstantPad2d pads the last two dimensions", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local output = nn.ConstantPad2d({1, 2, 1, 0}, 7)(input)
  assert_shape(output, {3, 5})
  assert_eq(output:totable(), {
    {7, 7, 7, 7, 7},
    {7, 1, 2, 7, 7},
    {7, 3, 4, 7, 7},
  })
  assert_eq(nn.ConstantPad2d(1)(input):sizes(), {4, 4})
end)

test("ReflectionPad1d reflects without repeating the edge", function()
  local input = torch.tensor({1, 2, 3, 4}, {dtype = torch.float64})
  assert_eq(nn.ReflectionPad1d({2, 1})(input):totable(),
    {3, 2, 1, 2, 3, 4, 3})
  assert_eq(nn.ReflectionPad1d(0)(input):totable(), {1, 2, 3, 4})
end)

test("ReflectionPad2d reflects rows and columns", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local output = nn.ReflectionPad2d(1)(input)
  assert_eq(output:totable(), {
    {4, 3, 4, 3},
    {2, 1, 2, 1},
    {4, 3, 4, 3},
    {2, 1, 2, 1},
  })
end)

test("ReplicationPad2d repeats border values", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local output = nn.ReplicationPad2d({1, 1, 1, 1})(input)
  assert_eq(output:totable(), {
    {1, 1, 2, 2},
    {1, 1, 2, 2},
    {3, 3, 4, 4},
    {3, 3, 4, 4},
  })
end)

test("padding modules preserve extra dimensions and support gradients", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  assert_shape(nn.ConstantPad2d(1)(input), {1, 1, 4, 4})
  assert_shape(nn.ReflectionPad2d(1)(input), {1, 1, 4, 4})

  local grad_input = torch.ones(1, 1, 2, 2, { dtype = torch.float64,
    requires_grad = true })
  nn.ReflectionPad2d(1)(grad_input):sum():backward()
  assert_shape(grad_input:grad(), {1, 1, 2, 2})
end)

test("padding modules validate sizes and reflection limits", function()
  assert_error(function() nn.ConstantPad1d(-1) end, "non-negative")
  assert_error(function() nn.ConstantPad2d({1, 2, 3}) end, "four values")
  assert_error(function() nn.ReflectionPad1d(4)(torch.zeros(4)) end,
    "smaller")
  assert_error(function() nn.ReplicationPad2d(-1) end, "non-negative")
end)
