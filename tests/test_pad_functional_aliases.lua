-- Functional and top-level 3-D/circular pad helpers.

local torch = require("torch")
local F = require("torch.nn.functional")

test("F.reflection_pad3d reflects borders", function()
  local input = torch.ones(1, 1, 2, 2, 2, { dtype = torch.float64 })
  local output = F.reflection_pad3d(input, {1, 1, 1, 1, 1, 1})
  assert_shape(output, {1, 1, 4, 4, 4})
end)

test("F.replication_pad3d replicates borders", function()
  local input = torch.ones(1, 1, 2, 2, 2, { dtype = torch.float64 })
  local output = F.replication_pad3d(input, {1, 0, 1, 0, 1, 0})
  assert_shape(output, {1, 1, 3, 3, 3})
  assert_eq(output:get(1, 1, 1, 1, 1), 1)
end)

test("F.circular_pad wraps borders", function()
  local input = torch.ones(1, 1, 3, 3, { dtype = torch.float64 })
  local output = F.circular_pad(input, {1, 1, 1, 1})
  assert_shape(output, {1, 1, 5, 5})
end)

test("torch.reflection_pad3d delegates", function()
  local input = torch.ones(1, 1, 2, 2, 2, { dtype = torch.float64 })
  assert_shape(torch.reflection_pad3d(input, {1, 1, 1, 1, 1, 1}),
    {1, 1, 4, 4, 4})
end)

test("torch.replication_pad3d delegates", function()
  local input = torch.ones(1, 1, 2, 2, 2, { dtype = torch.float64 })
  assert_shape(torch.replication_pad3d(input, {1, 0, 1, 0, 1, 0}),
    {1, 1, 3, 3, 3})
end)

test("pad helpers preserve dtypes", function()
  local input = torch.ones(1, 1, 2, 2, 2, { dtype = torch.float64 })
  assert_eq(F.reflection_pad3d(input, {1, 1, 1, 1, 1, 1}):dtype(), "float64")
  assert_eq(F.circular_pad(torch.ones(1, 1, 3, 3, { dtype = torch.float64 }),
    {1, 1, 1, 1}):dtype(), "float64")
end)

test("pad helpers validate dimensions", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  assert_error(function()
    F.reflection_pad3d(input, {1, 1, 1, 1, 1, 1})
  end, "dimension")
end)
