-- 3-D pooling: max, average, Lp, and modules.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

local function cube()
  return torch.arange(8, {dtype = torch.float64}):reshape(1, 1, 2, 2, 2)
end

test("max_pool3d reduces the kernel window", function()
  assert_eq(F.max_pool3d(cube(), 2):totable(), {{{{{7}}}}})
  assert_shape(F.max_pool3d(cube(), 2, 1, 1), {1, 1, 3, 3, 3})
end)

test("avg_pool3d averages the kernel window", function()
  assert_near(F.avg_pool3d(cube(), 2):get(1, 1, 1, 1, 1), 3.5, 1e-12)
  assert_shape(F.avg_pool3d(cube(), 2, 1, 1), {1, 1, 3, 3, 3})
  local masked = F.avg_pool3d(torch.ones(1, 1, 2, 2, 2,
    {dtype = torch.float64}), 2, 1, 1, false, false)
  assert_near(masked:get(1, 1, 1, 1, 1), 1, 1e-12)
end)

test("lp_pool3d computes Lp norms", function()
  assert_near(F.lp_pool3d(cube(), 2, 2):get(1, 1, 1, 1, 1),
    math.sqrt(140), 1e-10)
  assert_near(F.lp_pool3d(cube(), 1, 2):get(1, 1, 1, 1, 1), 28, 1e-10)
end)

test("3-D pooling modules delegate to the functions", function()
  assert_eq(nn.MaxPool3d(2)(cube()):totable(), {{{{{7}}}}})
  assert_near(nn.AvgPool3d(2)(cube()):get(1, 1, 1, 1, 1), 3.5, 1e-12)
  assert_near(nn.LPPool3d(2, 2)(cube()):get(1, 1, 1, 1, 1),
    math.sqrt(140), 1e-10)
end)

test("3-D pooling preserves gradients", function()
  local input = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float64,
    requires_grad = true})
  F.max_pool3d(input, 2):sum():backward()
  assert_shape(input:grad(), {1, 1, 2, 2, 2})

  local average = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float64,
    requires_grad = true})
  F.avg_pool3d(average, 2):sum():backward()
  assert_shape(average:grad(), {1, 1, 2, 2, 2})
end)

test("3-D pooling preserves float16 and ceil mode", function()
  local half = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float16})
  assert_eq(F.max_pool3d(half, 2):dtype(), "float16")
  assert_eq(F.avg_pool3d(half, 2):dtype(), "float16")
  assert_shape(F.max_pool3d(half, 2, 1, 0, 1, true), {1, 1, 1, 1, 1})
end)

test("3-D pooling validates shapes and parameters", function()
  local input = torch.zeros(1, 1, 2, 2, 2)
  assert_error(function() F.max_pool3d(torch.zeros(1, 1, 2, 2), 2) end,
    "NCDHW")
  assert_error(function() F.avg_pool3d(input, 0) end, "positive")
  assert_error(function() F.lp_pool3d(input, 0, 2) end, "positive")
  assert_error(function() nn.MaxPool3d(2)(torch.zeros(1, 1, 2, 2)) end,
    "NCDHW")
end)
