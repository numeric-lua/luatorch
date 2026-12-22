-- Functional constant/reflection/replication pad wrappers.

local torch = require("torch")
local F = require("torch.nn.functional")

test("F.constant_pad_nd pads with a value", function()
  local input = torch.ones(1, 1, 2, { dtype = torch.float64 })
  local output = F.constant_pad_nd(input, {1, 1}, 2)
  assert_eq(output:totable(), {{{2, 1, 1, 2}}})
end)

test("F.reflection_pad1d reflects", function()
  local input = torch.tensor({{{1, 2, 3}}}, { dtype = torch.float64 })
  assert_eq(F.reflection_pad1d(input, {1, 1}):totable(),
    {{{2, 1, 2, 3, 2}}})
end)

test("F.reflection_pad2d reflects", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  assert_shape(F.reflection_pad2d(input, {1, 1, 1, 1}), {1, 1, 4, 4})
end)

test("F.replication_pad1d replicates", function()
  local input = torch.tensor({{{1, 2, 3}}}, { dtype = torch.float64 })
  assert_eq(F.replication_pad1d(input, {1, 1}):totable(),
    {{{1, 1, 2, 3, 3}}})
end)

test("F.replication_pad2d replicates", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  assert_shape(F.replication_pad2d(input, {1, 1, 1, 1}), {1, 1, 4, 4})
end)

test("pad wrappers preserve dtypes", function()
  local input = torch.ones(1, 1, 2, { dtype = torch.float64 })
  assert_eq(F.constant_pad_nd(input, {1, 1}):dtype(), "float64")
  assert_eq(F.reflection_pad1d(input, {1, 1}):dtype(), "float64")
  assert_eq(F.replication_pad1d(input, {1, 1}):dtype(), "float64")
end)

test("pad wrappers validate padding", function()
  local input = torch.ones(1, 1, 2)
  assert_error(function() F.constant_pad_nd(input, {1}) end, "Padding")
end)
