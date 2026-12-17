-- More top-level upsample and adaptive pooling aliases.

local torch = require("torch")

test("torch.upsample_nearest", function()
  local input = torch.ones(1, 1, 2, 2)
  assert_shape(torch.upsample_nearest(input, {4, 4}), {1, 1, 4, 4})
end)

test("torch.upsample_bilinear", function()
  local input = torch.ones(1, 1, 2, 2)
  assert_shape(torch.upsample_bilinear(input, {3, 3}), {1, 1, 3, 3})
end)

test("torch.upsample_bicubic", function()
  local input = torch.ones(1, 1, 2, 2)
  assert_shape(torch.upsample_bicubic(input, {3, 3}), {1, 1, 3, 3})
end)

test("torch.adaptive_avg_pool2d", function()
  local input = torch.ones(1, 2, 4, 4)
  local output = torch.adaptive_avg_pool2d(input, {1, 1})
  assert_shape(output, {1, 2, 1, 1})
  assert_eq(output:get(1, 1, 1, 1), 1)
end)

test("torch.adaptive_max_pool2d returns maxima and indices", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local output, indices = torch.adaptive_max_pool2d(input, {1, 1}, true)
  assert_shape(output, {1, 1, 1, 1})
  assert_shape(indices, {1, 1, 1, 1})
  assert_eq(output:get(1, 1, 1, 1), 4)
end)

test("aliases preserve dtypes", function()
  local input = torch.ones(1, 1, 2, 2, {dtype = torch.float64})
  assert_eq(torch.upsample_nearest(input, {3, 3}):dtype(), "float64")
  assert_eq(torch.adaptive_avg_pool2d(input, {1, 1}):dtype(), "float64")
end)

test("aliases validate inputs", function()
  assert_error(function()
    torch.adaptive_avg_pool2d(torch.ones(2, 2), {1, 1})
  end, "dimension")
end)
