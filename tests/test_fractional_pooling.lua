-- Fractional max pooling functional and modules.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

local function zeros_samples(N, C, rank)
  return torch.zeros(N, C, rank)
end

test("fractional_max_pool2d selects window maxima", function()
  local input = torch.arange(1, 17, {dtype = torch.float64}):reshape(1, 1, 4, 4)
  local output, indices = F.fractional_max_pool2d(input, {2, 2},
    zeros_samples(1, 1, 2))
  assert_eq(output:totable(), {{{{6, 8}, {14, 16}}}})
  assert_eq(indices:totable(), {{{{6, 8}, {14, 16}}}})
end)

test("fractional_max_pool3d selects window maxima", function()
  local input = torch.arange(1, 17, {dtype = torch.float64})
    :reshape(1, 1, 2, 2, 4)
  local output, indices = F.fractional_max_pool3d(input, {1, 1, 2},
    zeros_samples(1, 1, 3))
  assert_shape(output, {1, 1, 1, 1, 2})
  assert_shape(indices, {1, 1, 1, 1, 2})
  assert_eq(output:get(1, 1, 1, 1, 1), 14)
end)

test("FractionalMaxPool2d module returns output", function()
  local input = torch.arange(1, 17):reshape(1, 1, 4, 4)
  local module = nn.FractionalMaxPool2d(2, {2, 2})
  local output = module(input)
  assert_shape(output, {1, 1, 2, 2})
end)

test("FractionalMaxPool3d module supports return_indices", function()
  local input = torch.arange(1, 17):reshape(1, 1, 2, 2, 4)
  local module = nn.FractionalMaxPool3d(2, {1, 1, 2}, true)
  local output, indices = module(input)
  assert_shape(output, {1, 1, 1, 1, 2})
  assert_shape(indices, {1, 1, 1, 1, 2})
end)

test("fractional pooling preserves dtype and indices bounds", function()
  local input = torch.ones(2, 2, 4, 4, {dtype = torch.float32})
  local output, indices = F.fractional_max_pool2d(input, {2, 2})
  assert_eq(output:dtype(), "float32")
  assert_eq(indices:dtype(), "int64")
  assert_true(indices:min():item() >= 1)
  assert_true(indices:max():item() <= input:numel())
end)

test("fractional pooling modules have no parameters", function()
  assert_eq(#nn.FractionalMaxPool2d(2, {2, 2}):parameters(), 0)
  assert_eq(#nn.FractionalMaxPool3d(2, {1, 1, 2}):parameters(), 0)
end)

test("fractional pooling validates inputs", function()
  local input = torch.ones(1, 1, 4, 4)
  assert_error(function()
    F.fractional_max_pool2d(torch.ones(4, 4), {2, 2})
  end, "NCHW")
  assert_error(function()
    F.fractional_max_pool2d(input, {2, 2}, torch.zeros(1, 2, 2))
  end, "shape mismatch")
  assert_error(function()
    F.fractional_max_pool2d(input, {0, 2})
  end, "positive")
end)
