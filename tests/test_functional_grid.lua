-- Functional upsampling, affine grids, and grid sampling.

local torch = require("torch")
local F = require("torch.nn.functional")

local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
local identity = torch.tensor({{{1, 0, 0}, {0, 1, 0}}},
  {dtype = torch.float64})

test("upsample delegates to interpolate", function()
  local output = F.upsample(input, {4, 4}, nil, "nearest")
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:get(1, 1, 1, 1), 1)
  local scaled = F.upsample(input, nil, 2, "nearest")
  assert_shape(scaled, {1, 1, 4, 4})
end)

test("affine_grid builds normalized coordinates", function()
  local grid = F.affine_grid(identity, {1, 1, 2, 2}, true)
  assert_shape(grid, {1, 2, 2, 2})
  assert_eq(grid:get(1, 1, 1, 1), -1)
  assert_eq(grid:get(1, 1, 2, 1), 1)
  assert_eq(grid:get(1, 1, 1, 2), -1)
end)

test("grid_sample identity reproduces the input", function()
  local grid = F.affine_grid(identity, {1, 1, 2, 2}, true)
  local output = F.grid_sample(input, grid, "bilinear", "zeros", true)
  assert_true(output:allclose(input))
end)

test("grid_sample nearest selects the closest pixel", function()
  local grid = torch.tensor({{{{0, 0}, {-1, -1}, {1, 1}, {-1, 1}}}},
    {dtype = torch.float64})
  local output = F.grid_sample(input, grid, "nearest", "zeros", true)
  assert_eq(output:get(1, 1, 1, 1), 4)
  assert_eq(output:get(1, 1, 1, 2), 1)
  assert_eq(output:get(1, 1, 1, 3), 4)
end)

test("grid_sample border padding clamps coordinates", function()
  local grid = torch.tensor({{{{-5, -5}, {5, 5}}}},
    {dtype = torch.float64})
  local output = F.grid_sample(input, grid, "bilinear", "border", true)
  assert_eq(output:get(1, 1, 1, 1), 1)
  assert_eq(output:get(1, 1, 1, 2), 4)
end)

test("grid_sample reflection padding folds coordinates", function()
  local grid = torch.tensor({{{{-3, 0}}}}, {dtype = torch.float64})
  local output = F.grid_sample(input, grid, "nearest", "reflection", true)
  assert_eq(output:get(1, 1, 1, 1), 4)
end)

test("grid helpers validate their arguments", function()
  assert_error(function() F.affine_grid(torch.zeros(1, 2, 2), {1, 1, 2, 2})
  end, "N x 2 x 3")
  assert_error(function() F.grid_sample(torch.zeros(2, 2), torch.zeros(1))
  end, "NCHW")
  local grid = F.affine_grid(identity, {1, 1, 2, 2})
  assert_error(function() F.grid_sample(input, grid, "cubic") end, "mode")
  assert_error(function()
    F.grid_sample(input, grid, "bilinear", "unknown")
  end, "padding_mode")
end)
