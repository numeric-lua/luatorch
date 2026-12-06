-- Additional normalization modules: BatchNorm1d/3d, InstanceNorm2d,
-- LocalResponseNorm, CrossMapLRN2d.

local torch = require("torch")
local nn = require("torch.nn")

test("BatchNorm1d normalizes NC and NCL inputs", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64})
  local output = nn.BatchNorm1d(3)(input)
  assert_true(output:allclose(torch.tensor({{-1, -1, -1}, {1, 1, 1}}, {dtype = torch.float64}), 1e-4, 1e-4))

  local sequence = torch.tensor({{{1, 3}, {2, 4}, {3, 5}}},
    {dtype = torch.float64})
  assert_shape(nn.BatchNorm1d(3)(sequence), {1, 3, 2})
  assert_error(function() nn.BatchNorm1d(2)(input) end, "channels")
end)

test("BatchNorm1d supports affine and running-stat evaluation", function()
  local options = { affine = false, momentum = 0.5 }
  local layer = nn.BatchNorm1d(3, options)
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64})
  local output = layer(input)
  assert_true(output:allclose(torch.tensor({{-1, -1, -1}, {1, 1, 1}}, {dtype = torch.float64}), 1e-4, 1e-4))
  assert_near(layer.running_mean:get(1), 1.25, 1e-12)
  layer:eval()
  local evaluated = layer(input)
  assert_near(evaluated:get(1, 1),
    (1 - 1.25) / math.sqrt(2.75 + 1e-5), 1e-6)
end)

test("BatchNorm3d normalizes NCDHW tensors", function()
  local first = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):reshape(1, 1, 1, 2, 2)
  local second = torch.tensor({{5, 6}, {7, 8}},
    {dtype = torch.float64}):reshape(1, 1, 1, 2, 2)
  local input = torch.cat({first, second}, 2)
  local output = nn.BatchNorm3d(2)(input)
  assert_shape(output, {1, 2, 1, 2, 2})
  assert_near(output:mean():item(), 0, 1e-6)
end)

test("InstanceNorm2d normalizes each sample/channel", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local output = nn.InstanceNorm2d(1)(input)
  assert_near(output:get(1, 1, 1, 1), -1.3416407864998738, 1e-5)
  assert_near(output:get(1, 1, 1, 2), -0.4472135954999579, 1e-5)
  assert_near(output:get(1, 1, 2, 1), 0.4472135954999579, 1e-5)
  assert_near(output:get(1, 1, 2, 2), 1.3416407864998738, 1e-5)
end)

test("LocalResponseNorm applies the channel window", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64}):reshape(1, 2, 1, 1)
  local output = nn.LocalResponseNorm(2)(input)
  local first_scale = ((1e-4 / 2) * 5 + 1) ^ 0.75
  local second_scale = ((1e-4 / 2) * 4 + 1) ^ 0.75
  assert_near(output:get(1, 1, 1, 1), 1 / first_scale, 1e-10)
  assert_near(output:get(1, 2, 1, 1), 2 / second_scale, 1e-10)
  local cross = nn.CrossMapLRN2d(2)(input)
  assert_eq(cross:totable(), output:totable())
end)

test("normalization modules preserve gradients", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64, requires_grad = true})
  local layer = nn.BatchNorm1d(3, { momentum = 0.1 })
  layer(input):sum():backward()
  assert_shape(input:grad(), {2, 3})
  assert_true(layer.weight:grad() ~= nil)

  local image = torch.tensor({{{{1, 2}, {3, 4}}}},
    {dtype = torch.float64, requires_grad = true})
  nn.InstanceNorm2d(1, { affine = true })(image):sum():backward()
  assert_shape(image:grad(), {1, 1, 2, 2})
end)

test("normalization modules validate dimensions and sizes", function()
  assert_error(function()
    nn.BatchNorm1d(3)(torch.zeros(2, 3, 4, 4))
  end, "NC or NCL")
  assert_error(function()
    nn.BatchNorm3d(2)(torch.zeros(2, 2, 2, 2))
  end, "NCDHW")
  assert_error(function()
    nn.InstanceNorm2d(1)(torch.zeros(2, 1, 2))
  end, "expected 1 channels, got 2")
  assert_error(function()
    nn.InstanceNorm2d(2)(torch.zeros(2, 3))
  end, "3-D or 4-D")
  assert_error(function() nn.LocalResponseNorm(0) end, "positive")
end)
