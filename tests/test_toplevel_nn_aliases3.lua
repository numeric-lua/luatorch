-- Top-level pooling and upsample aliases.

local torch = require("torch")
local F = require("torch.nn.functional")

test("torch.upsample_linear1d", function()
  local input = torch.ones(1, 1, 2)
  assert_shape(torch.upsample_linear1d(input, 4), {1, 1, 4})
end)

test("torch.upsample_trilinear3d", function()
  local input = torch.ones(1, 1, 2, 2, 2)
  assert_shape(torch.upsample_trilinear3d(input, {3, 3, 3}), {1, 1, 3, 3, 3})
end)

test("torch.avg_pool1d", function()
  local input = torch.tensor({{{1, 2, 3, 4}}}, {dtype = torch.float64})
  local output = torch.avg_pool1d(input, 2)
  assert_eq(output:totable(), {{{1.5, 3.5}}})
end)

test("torch.avg_pool3d", function()
  local input = torch.ones(1, 1, 2, 2, 2)
  local output = torch.avg_pool3d(input, 2)
  assert_shape(output, {1, 1, 1, 1, 1})
  assert_eq(output:get(1, 1, 1, 1, 1), 1)
end)

test("torch.max_pool1d returns maxima", function()
  local input = torch.tensor({{{1, 4, 2}}}, {dtype = torch.float64})
  local output = torch.max_pool1d(input, 2)
  assert_eq(output:totable(), {{{4}}})
end)

test("pooling aliases preserve dtypes", function()
  local input = torch.ones(1, 1, 2, 2, 2, {dtype = torch.float64})
  assert_eq(torch.avg_pool3d(input, 2):dtype(), "float64")
  local one_d = torch.ones(1, 1, 2, {dtype = torch.float64})
  assert_eq(torch.max_pool1d(one_d, 2):dtype(), "float64")
end)

test("pooling aliases validate inputs", function()
  local input = torch.ones(1, 1, 2)
  assert_error(function() torch.max_pool1d(input, 0) end, "stride")
  assert_error(function() torch.avg_pool1d(torch.ones(2), 2) end, "pool")
end)
