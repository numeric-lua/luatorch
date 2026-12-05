-- 3-D adaptive pooling and functional LPPool1d.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("adaptive_avg_pool3d produces the requested size", function()
  local input = torch.ones(1, 2, 2, 2, 4, {dtype = torch.float64})
  local output = F.adaptive_avg_pool3d(input, {1, 1, 2})
  assert_shape(output, {1, 2, 1, 1, 2})
  assert_true(output:allclose(torch.ones(1, 2, 1, 1, 2,
    {dtype = torch.float64}), 1e-12, 1e-12))
end)

test("adaptive_max_pool3d uses adaptive bins", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 1, 2, 2, 4)
  local output = F.adaptive_max_pool3d(input, {1, 1, 2})
  assert_eq(output:totable(), {{{{{13, 15}}}}})
end)

test("AdaptiveAvgPool3d and AdaptiveMaxPool3d delegate", function()
  local input = torch.ones(1, 1, 2, 2, 4, {dtype = torch.float64})
  assert_shape(nn.AdaptiveAvgPool3d({1, 1, 2})(input), {1, 1, 1, 1, 2})
  assert_shape(nn.AdaptiveMaxPool3d(1)(input), {1, 1, 1, 1, 1})
end)

test("lp_pool1d computes Lp norms", function()
  local input = torch.tensor({1, 2, 3, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  local output = F.lp_pool1d(input, 2, 2)
  assert_near(output:get(1, 1, 1), math.sqrt(5), 1e-10)
  assert_eq(output:get(1, 1, 2), 5)
  assert_near(F.lp_pool1d(input, 1, 2):get(1, 1, 1), 3, 1e-10)
end)

test("3-D pooling preserves gradients and shapes", function()
  local input = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float64,
    requires_grad = true})
  F.adaptive_max_pool3d(input, 1):sum():backward()
  assert_shape(input:grad(), {1, 1, 2, 2, 2})

  local sequence = torch.zeros(2, 3, 6, {dtype = torch.float64})
  assert_shape(F.lp_pool1d(sequence, 2, 2), {2, 3, 3})
end)

test("3-D pooling preserves float16", function()
  local half = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float16})
  assert_eq(F.adaptive_avg_pool3d(half, 1):dtype(), "float16")
  assert_eq(F.adaptive_max_pool3d(half, 1):dtype(), "float16")
  assert_eq(F.lp_pool1d(half:reshape(1, 1, 8), 2, 2):dtype(), "float16")
end)

test("3-D pooling validates shapes and sizes", function()
  local input = torch.zeros(1, 1, 2, 2, 2)
  assert_error(function() F.adaptive_avg_pool3d(torch.zeros(1, 1, 2, 2), 1)
    end, "NCDHW")
  assert_error(function() F.adaptive_max_pool3d(input, {1, 0, 1}) end,
    "positive")
  assert_error(function() F.lp_pool1d(torch.zeros(1, 1, 2, 2), 2, 2) end,
    "NCL")
  assert_error(function() F.lp_pool1d(torch.zeros(1, 1, 4), 0, 2) end,
    "positive")
end)
