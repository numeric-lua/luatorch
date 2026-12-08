-- Max unpooling: 1-D, 2-D, 3-D, and modules.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("max_unpool1d scatters values to flat positions", function()
  local values = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{1, 3}}}, {dtype = torch.int64})
  local output = F.max_unpool1d(values, indices, 4)
  assert_shape(output, {1, 1, 4})
  assert_eq(output:totable(), {{{1, 0, 2, 0}}})
end)

test("max_unpool2d scatters into the spatial grid", function()
  local values = torch.tensor({{{{1, 2}, {3, 4}}}},
    {dtype = torch.float64})
  local indices = torch.tensor({{{{1, 4}, {13, 16}}}},
    {dtype = torch.int64})
  local output = F.max_unpool2d(values, indices, {4, 4})
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:get(1, 1, 1, 1), 1)
  assert_eq(output:get(1, 1, 1, 4), 2)
  assert_eq(output:get(1, 1, 4, 1), 3)
  assert_eq(output:get(1, 1, 4, 4), 4)
end)

test("max_unpool3d scatters into the volume", function()
  local values = torch.tensor({{{{{1, 2}}}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{{{1, 8}}}}}, {dtype = torch.int64})
  local output = F.max_unpool3d(values, indices, {2, 2, 2})
  assert_shape(output, {1, 1, 2, 2, 2})
  assert_eq(output:get(1, 1, 1, 1, 1), 1)
  assert_eq(output:get(1, 1, 2, 2, 2), 2)
end)

test("MaxUnpool modules delegate to the functions", function()
  local values = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{1, 3}}}, {dtype = torch.int64})
  assert_eq(nn.MaxUnpool1d(2)(values, indices, 4):totable(),
    {{{1, 0, 2, 0}}})
  local images = torch.tensor({{{{1}}}}, {dtype = torch.float64})
  local image_indices = torch.tensor({{{{1}}}}, {dtype = torch.int64})
  assert_shape(nn.MaxUnpool2d(2)(images, image_indices, {2, 2}),
    {1, 1, 2, 2})
  local cubes = torch.tensor({{{{{1}}}}}, {dtype = torch.float64})
  local cube_indices = torch.tensor({{{{{1}}}}}, {dtype = torch.int64})
  assert_shape(nn.MaxUnpool3d(2)(cubes, cube_indices, {2, 2, 2}),
    {1, 1, 2, 2, 2})
end)

test("max_unpool preserves dtypes and gradients", function()
  local values = torch.tensor({{{1, 2}}}, {dtype = torch.float64,
    requires_grad = true})
  local indices = torch.tensor({{{1, 3}}}, {dtype = torch.int64})
  local output = F.max_unpool1d(values, indices, 4)
  assert_eq(output:dtype(), "float64")
  output:sum():backward()
  assert_shape(values:grad(), {1, 1, 2})
  assert_eq(values:grad():totable(), {{{1, 1}}})
end)

test("max_unpool supports rectangular output sizes", function()
  local values = torch.tensor({{{{1, 2}}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{{1, 6}}}}, {dtype = torch.int64})
  local output = F.max_unpool2d(values, indices, {2, 3})
  assert_shape(output, {1, 1, 2, 3})
  assert_eq(output:get(1, 1, 1, 1), 1)
  assert_eq(output:get(1, 1, 2, 3), 2)
end)

test("max_unpool validates shapes and indices", function()
  local values = torch.zeros(1, 1, 2)
  local indices = torch.zeros(1, 1, 2, {dtype = torch.int64})
  assert_error(function() F.max_unpool1d(torch.zeros(1, 1), indices, 4) end,
    "N,C,spatial")
  assert_error(function() F.max_unpool1d(values, indices:to("float32"), 4) end,
    "integer")
  assert_error(function() F.max_unpool1d(values, indices, 0) end, "positive")
  assert_error(function() F.max_unpool2d(values, indices, {2, 2}) end,
    "N,C,spatial")
end)
