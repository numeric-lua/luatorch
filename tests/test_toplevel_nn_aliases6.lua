-- Top-level normalization and grid sampling aliases.

local torch = require("torch")

test("torch.batch_norm normalizes a batch", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local output = torch.batch_norm(input, nil, nil, nil, nil, true)
  assert_shape(output, {1, 1, 2, 2})
  assert_near(output:mean():item(), 0, 1e-6)
end)

test("torch.group_norm normalizes groups", function()
  local input = torch.ones(1, 4, 2, 2, {dtype = torch.float64})
  local output = torch.group_norm(input, 2)
  assert_shape(output, {1, 4, 2, 2})
  assert_near(output:sum():item(), 0, 1e-6)
end)

test("torch.instance_norm normalizes instances", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  local output = torch.instance_norm(input, nil, nil, nil, nil, true)
  assert_shape(output, {1, 2, 2, 2})
  assert_near(output:sum():item(), 0, 1e-6)
end)

test("torch.normalize scales vectors", function()
  local input = torch.tensor({{3, 4}}, {dtype = torch.float64})
  local output = torch.normalize(input, 2, 2)
  assert_near(output:get(1, 1), 0.6, 1e-9)
  assert_near(output:get(1, 2), 0.8, 1e-9)
end)

test("torch.grid_sample samples spatial input", function()
  local input = torch.arange(1, 5, {dtype = torch.float64})
    :reshape(1, 1, 2, 2)
  local grid = torch.tensor({{{{0, 0}}}}, {dtype = torch.float64})
  local output = torch.grid_sample(input, grid, "bilinear")
  assert_shape(output, {1, 1, 1, 1})
  assert_true(output:item() == output:item())
end)

test("aliases preserve dtypes", function()
  local input = torch.ones(1, 2, 2, 2, {dtype = torch.float64})
  assert_eq(torch.group_norm(input, 1):dtype(), "float64")
  assert_eq(torch.normalize(torch.ones(1, 2, {dtype = torch.float64}))
    :dtype(), "float64")
end)

test("aliases validate inputs", function()
  local input = torch.ones(2, 2)
  assert_error(function() torch.group_norm(input, 3) end, "divisible")
  assert_error(function() torch.grid_sample(input, input) end,
    "NCHW")
end)
