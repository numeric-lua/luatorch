-- Functional pooling wrappers: max/avg/adaptive/adaptive-max/Lp.

local torch = require("torch")
local F = require("torch.nn.functional")

test("max_pool1d wraps the 2-D kernel", function()
  local input = torch.tensor({1, 3, 2, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  assert_eq(F.max_pool1d(input, 2):totable(), {{{3, 4}}})
  assert_eq(F.max_pool1d(input, 2, 1):totable(), {{{3, 3, 4}}})
  assert_eq(F.max_pool1d(input, 2, 1, 1):totable(), {{{1, 3, 3, 4, 4}}})
end)

test("avg_pool1d wraps average pooling", function()
  local input = torch.tensor({1, 3, 2, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  assert_eq(F.avg_pool1d(input, 2):totable(), {{{2, 3}}})
  assert_eq(F.avg_pool1d(input, 2, 2):totable(), {{{2, 3}}})
end)

test("adaptive_avg_pool1d handles non-divisible lengths", function()
  local input = torch.tensor({1, 2, 3, 4, 5, 6},
    {dtype = torch.float64}):reshape(1, 1, 6)
  assert_eq(F.adaptive_avg_pool1d(input, 2):totable(), {{{2, 5}}})
  assert_eq(F.adaptive_avg_pool1d(input, 3):totable(),
    {{{1.5, 3.5, 5.5}}})
end)

test("adaptive_max_pool2d supports arbitrary output sizes", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 9},
    {10, 11, 12}}, {dtype = torch.float64}):reshape(1, 1, 4, 3)
  assert_eq(F.adaptive_max_pool2d(input, {2, 2}):totable(),
    {{{{5, 6}, {11, 12}}}})
end)

test("lp_pool2d computes Lp norms", function()
  local input = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 2, 2)
  assert_near(F.lp_pool2d(input, 2, 2):get(1, 1, 1, 1),
    math.sqrt(30), 1e-10)
  assert_near(F.lp_pool2d(input, 1, 2):get(1, 1, 1, 1), 10, 1e-10)
end)

test("functional pooling preserves shapes and gradients", function()
  local input = torch.zeros(2, 3, 6, { dtype = torch.float64,
    requires_grad = true })
  assert_shape(F.max_pool1d(input, 2), {2, 3, 3})
  assert_shape(F.adaptive_avg_pool1d(input, 2), {2, 3, 2})

  local image = torch.ones(2, 3, 4, 4, { dtype = torch.float64,
    requires_grad = true })
  F.adaptive_max_pool2d(image, {2, 2}):sum():backward()
  assert_shape(image:grad(), {2, 3, 4, 4})
end)

test("functional pooling validates shapes and arguments", function()
  local vector = torch.zeros(4)
  assert_error(function() F.max_pool1d(vector, 2) end, "NCL")
  assert_error(function() F.adaptive_avg_pool1d(vector, 0) end, "positive")
  assert_error(function() F.adaptive_max_pool2d(vector, 1) end, "NCHW")
  assert_error(function() F.lp_pool2d(torch.zeros(1, 1, 2, 2), 0, 2) end,
    "positive")
end)
