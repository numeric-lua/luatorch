-- Functional padding: torch.pad / F.pad, and module delegation to it.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("F.pad constant pads a 2-D tensor", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local output = F.pad(input, {1, 1, 1, 1}, "constant", 0)
  assert_shape(output, {4, 4})
  assert_eq(output:totable(), {
    {0, 0, 0, 0},
    {0, 1, 2, 0},
    {0, 3, 4, 0},
    {0, 0, 0, 0},
  })
  assert_eq(F.pad(input, {1, 0, 0, 1}, "constant", 7):totable(), {
    {7, 1, 2},
    {7, 3, 4},
    {7, 7, 7},
  })
end)

test("F.pad constant accepts negative pads and empty pads", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(F.pad(input, {-1, 0, -1, 0}):totable(), {{4}})
  local same = F.pad(input, {})
  assert_eq(same:totable(), input:totable())
end)

test("F.pad reflects and replicates like the padding modules", function()
  local input = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  assert_eq(F.pad(input, {1, 1, 1, 1}, "reflect"):totable(),
    nn.ReflectionPad2d(1)(input):totable())
  assert_eq(F.pad(input, {1, 1, 1, 1}, "replicate"):totable(),
    nn.ReplicationPad2d(1)(input):totable())
  assert_eq(F.pad(input, {1, 1, 1, 1}, "circular"):totable(),
    nn.CircularPad2d(1)(input):totable())
end)

test("F.pad handles 4-D non-constant padding", function()
  local input = torch.tensor({{{{1, 2, 3}, {4, 5, 6}}}},
    {dtype = torch.float64})
  for _, mode in ipairs({ "reflect", "replicate", "circular" }) do
    local output = F.pad(input, {1, 1, 1, 1}, mode)
    assert_shape(output, {1, 1, 4, 5})
  end
  local circular = F.pad(input, {1, 1, 1, 1}, "circular")
  assert_eq(circular:select(1, 1):select(1, 1):totable(), {
    {6, 4, 5, 6, 4},
    {3, 1, 2, 3, 1},
    {6, 4, 5, 6, 4},
    {3, 1, 2, 3, 1},
  })
end)

test("F.pad circular padding may equal the padded dimension", function()
  local input = torch.tensor({1, 2, 3},
    {dtype = torch.float64}):reshape(1, 1, 3)
  assert_eq(F.pad(input, {3, 3}, "circular"):totable(),
    {{{1, 2, 3, 1, 2, 3, 1, 2, 3}}})
end)

test("F.pad applies the pad table from the last dimension backwards", function()
  local input = torch.ones(2, 1, 1, 1, {dtype = torch.float64})
  local output = F.pad(input, {1, 0, 2, 0}, "constant", 0)
  assert_shape(output, {2, 1, 3, 2})
end)

test("F.pad preserves integer and bool dtypes", function()
  local long = torch.tensor({1, 2}, {dtype = torch.int64})
  local padded = F.pad(long, {1, 1}, "constant", 5)
  assert_dtype(padded, "int64")
  assert_eq(padded:totable(), {5, 1, 2, 5})
  local bool = torch.tensor({true, false}, {dtype = torch.bool})
  local bool_padded = F.pad(bool, {1, 1})
  assert_dtype(bool_padded, "bool")
  assert_eq(bool_padded:totable(), {false, true, false, false})
end)

test("F.pad is differentiable", function()
  local input = torch.tensor({{{1, 2, 3}}},
    {dtype = torch.float64}):requires_grad_(true)
  F.pad(input, {2, 1}, "replicate"):sum():backward()
  assert_eq(input:grad():totable(), {{{3, 1, 2}}})
end)

test("F.pad accepts an options table", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_eq(F.pad(input, {1, 1}, { mode = "constant", value = 9 }):totable(),
    {9, 1, 2, 9})
  assert_eq(torch.pad(input, {1, 1}, "constant", -1):totable(),
    {-1, 1, 2, -1})
end)

test("F.pad validates padding tables and modes", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_error(function() F.pad(input, {1}) end, "divisible by 2")
  assert_error(function() F.pad(input, {1, 2, 3, 4}) end,
    "two times the input dimension")
  assert_error(function() F.pad(input, {1, 2}, "bogus") end,
    "Unrecognised padding mode")
  assert_error(function() F.pad(input, {1.5, 0}) end, "integers")
  assert_error(function() F.pad(input, {1, 2}, "reflect", 5) end,
    "doesn't take in value")
  assert_error(function() F.pad({1, 2}, {1, 1}) end, "expects a tensor")
end)

test("non-constant padding requires an unpadded dimension", function()
  local input1 = torch.ones(4, {dtype = torch.float64})
  assert_error(function() F.pad(input1, {1, 1}, "reflect") end,
    "Only 2D, 3D, 4D, 5D")
  local input2 = torch.ones(2, 2, {dtype = torch.float64})
  assert_error(function() F.pad(input2, {1, 1, 1, 1}, "reflect") end,
    "Only 2D, 3D, 4D, 5D")
  local input3 = torch.ones(2, 2, 2, 2, 2, {dtype = torch.float64})
  assert_error(function() F.pad(input3, {1, 1, 1, 1}, "replicate") end,
    "Only 2D, 3D, 4D, 5D")
  local input4 = torch.ones(1, 1, 1, 1, 1, 2, {dtype = torch.float64})
  assert_error(function() F.pad(input4, {1, 1}, "circular") end,
    "Only 2D, 3D, 4D, 5D")
end)

test("constant padding modules delegate to F.pad", function()
  local input1 = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(nn.ConstantPad1d({1, 2}, 5)(input1):totable(),
    F.pad(input1, {1, 2}, "constant", 5):totable())
  local input2 = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(nn.ConstantPad2d({1, 2, 3, 0}, 7)(input2):totable(),
    F.pad(input2, {1, 2, 3, 0}, "constant", 7):totable())
  local input3 = torch.ones(1, 1, 1, 1, {dtype = torch.float64})
  assert_eq(nn.ConstantPad3d({1, 2, 1, 0, 1, 1}, 5)(input3):totable(),
    F.pad(input3, {1, 2, 1, 0, 1, 1}, "constant", 5):totable())
  local input4 = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  assert_eq(nn.ZeroPad2d({1, 2, 3, 0})(input4):totable(),
    F.pad(input4, {1, 2, 3, 0}, "constant", 0):totable())
end)
