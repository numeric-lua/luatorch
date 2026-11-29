-- Shape modules: Unflatten, PixelShuffle, PixelUnshuffle, ChannelShuffle,
-- ZeroPad2d.

local torch = require("torch")
local nn = require("torch.nn")

test("Unflatten restores a flattened dimension", function()
  local input = torch.tensor({{1, 2, 3, 4}}, {dtype = torch.float64})
  assert_shape(nn.Unflatten(2, {2, 2})(input), {1, 2, 2})
  assert_eq(nn.Unflatten(2, {2, 2})(input):totable(),
    {{{1, 2}, {3, 4}}})
  assert_shape(nn.Unflatten(2, {2, -1})(input), {1, 2, 2})
  assert_error(function() nn.Unflatten(2, {3, 2})(input) end, "multiply")
  assert_error(function() nn.Unflatten(2, {-1, -1})(input) end, "one -1")
end)

test("PixelShuffle rearranges channels into spatial blocks", function()
  local input = torch.tensor({1, 2, 3, 4},
    {dtype = torch.float64}):reshape(1, 4, 1, 1)
  local output = nn.PixelShuffle(2)(input)
  assert_shape(output, {1, 1, 2, 2})
  assert_eq(output:totable(), {{{{1, 2}, {3, 4}}}})
end)

test("PixelUnshuffle inverts PixelShuffle", function()
  local input = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  local down = nn.PixelUnshuffle(2)(input)
  assert_shape(down, {1, 4, 1, 1})
  assert_eq(down:totable(), {{{{1}}, {{2}}, {{3}}, {{4}}}})
  local roundtrip = nn.PixelShuffle(2)(down)
  assert_eq(roundtrip:totable(), input:totable())
end)

test("ChannelShuffle interleaves channel groups", function()
  local input = torch.tensor({1, 2, 3, 4, 5, 6},
    {dtype = torch.float64}):reshape(1, 6, 1, 1)
  local output = nn.ChannelShuffle(2)(input)
  assert_shape(output, {1, 6, 1, 1})
  assert_eq(output:reshape({6}):totable(), {1, 4, 2, 5, 3, 6})
end)

test("ZeroPad2d pads NCHW tensors with zeros", function()
  local input = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  local output = nn.ZeroPad2d(1)(input)
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:totable(), {{{{0, 0, 0, 0}, {0, 1, 2, 0},
    {0, 3, 4, 0}, {0, 0, 0, 0}}}})
  assert_eq(nn.ZeroPad2d({1, 2, 3, 4})(input):sizes(), {1, 1, 9, 5})
end)

test("pixel shape modules preserve gradients", function()
  local input = torch.ones(2, 4, 1, 1, { dtype = torch.float64,
    requires_grad = true })
  local output = nn.PixelShuffle(2)(input)
  output:sum():backward()
  assert_shape(input:grad(), {2, 4, 1, 1})
end)

test("shape modules validate factors and dimensions", function()
  assert_error(function() nn.PixelShuffle(0) end, "positive")
  assert_error(function() nn.PixelUnshuffle(1.5) end, "positive")
  assert_error(function() nn.PixelShuffle(2)(torch.zeros(1, 3, 2, 2)) end,
    "divisible")
  assert_error(function() nn.ChannelShuffle(4)(torch.zeros(1, 6, 1, 1)) end,
    "divisible")
  assert_error(function() nn.ZeroPad2d(-1) end, "non-negative")
end)
