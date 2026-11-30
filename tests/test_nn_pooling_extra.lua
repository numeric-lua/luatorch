-- Additional pooling modules: MaxPool1d, AvgPool1d, AdaptiveAvgPool1d,
-- AdaptiveMaxPool2d, LPPool2d.

local torch = require("torch")
local nn = require("torch.nn")

test("MaxPool1d pools an NCL tensor", function()
  local input = torch.tensor({1, 3, 2, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  assert_eq(nn.MaxPool1d(2)(input):totable(), {{{3, 4}}})
  assert_eq(nn.MaxPool1d(2, 1)(input):totable(), {{{3, 3, 4}}})
  assert_eq(nn.MaxPool1d(2, 1, 1)(input):totable(), {{{1, 3, 3, 4, 4}}})
end)

test("AvgPool1d averages an NCL tensor", function()
  local input = torch.tensor({1, 3, 2, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  assert_eq(nn.AvgPool1d(2)(input):totable(), {{{2, 3}}})
end)

test("AdaptiveAvgPool1d handles non-divisible lengths", function()
  local input = torch.tensor({1, 2, 3, 4, 5, 6},
    {dtype = torch.float64}):reshape(1, 1, 6)
  local output = nn.AdaptiveAvgPool1d(2)(input)
  assert_eq(output:totable(), {{{2, 5}}})
  assert_eq(nn.AdaptiveAvgPool1d(3)(input):totable(), {{{1.5, 3.5, 5.5}}})
end)

test("AdaptiveMaxPool2d produces arbitrary output sizes", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 9},
    {10, 11, 12}}, {dtype = torch.float64}):reshape(1, 1, 4, 3)
  local output = nn.AdaptiveMaxPool2d({2, 2})(input)
  assert_eq(output:totable(), {{{{5, 6}, {11, 12}}}})
end)

test("LPPool2d computes Lp norms over the kernel", function()
  local input = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  assert_near(nn.LPPool2d(2, 2)(input):get(1, 1, 1, 1),
    math.sqrt(30), 1e-10)
  assert_near(nn.LPPool2d(1, 2)(input):get(1, 1, 1, 1), 10, 1e-10)
end)

test("pooling modules preserve batch and channel dimensions", function()
  local sequence = torch.zeros(2, 3, 8, { dtype = torch.float64 })
  assert_shape(nn.MaxPool1d(2)(sequence), {2, 3, 4})
  assert_shape(nn.AvgPool1d(2)(sequence), {2, 3, 4})
  assert_shape(nn.AdaptiveAvgPool1d(2)(sequence), {2, 3, 2})

  local images = torch.zeros(2, 3, 4, 6, { dtype = torch.float64 })
  assert_shape(nn.AdaptiveMaxPool2d({2, 3})(images), {2, 3, 2, 3})
  assert_shape(nn.LPPool2d(2, 2)(images), {2, 3, 2, 3})
end)

test("new pooling modules validate their arguments", function()
  assert_error(function() nn.AdaptiveAvgPool1d(0) end, "positive")
  assert_error(function() nn.AdaptiveMaxPool2d({0, 2}) end, "positive")
  assert_error(function() nn.LPPool2d(0, 2) end, "positive")
  assert_error(function() nn.MaxPool1d(2)(torch.zeros(1, 4)) end, "NCL")
end)
