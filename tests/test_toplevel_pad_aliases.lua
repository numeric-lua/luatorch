-- Top-level pad aliases.

local torch = require("torch")

test("torch.constant_pad_nd pads with a value", function()
  local input = torch.ones(1, 1, 2, { dtype = torch.float64 })
  local output = torch.constant_pad_nd(input, {1, 1}, 2)
  assert_eq(output:totable(), {{{2, 1, 1, 2}}})
end)

test("torch.reflection_pad1d", function()
  local input = torch.tensor({{{1, 2, 3}}}, { dtype = torch.float64 })
  local output = torch.reflection_pad1d(input, {1, 1})
  assert_eq(output:totable(), {{{2, 1, 2, 3, 2}}})
end)

test("torch.reflection_pad2d", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  assert_shape(torch.reflection_pad2d(input, {1, 1, 1, 1}), {1, 1, 4, 4})
end)

test("torch.replication_pad1d", function()
  local input = torch.tensor({{{1, 2, 3}}}, { dtype = torch.float64 })
  local output = torch.replication_pad1d(input, {1, 1})
  assert_eq(output:totable(), {{{1, 1, 2, 3, 3}}})
end)

test("torch.replication_pad2d", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  assert_shape(torch.replication_pad2d(input, {1, 1, 1, 1}), {1, 1, 4, 4})
end)

test("pad aliases preserve dtypes", function()
  local input = torch.ones(1, 1, 2, { dtype = torch.float64 })
  assert_eq(torch.constant_pad_nd(input, {1, 1}):dtype(), "float64")
  assert_eq(torch.reflection_pad1d(input, {1, 1}):dtype(), "float64")
end)

test("pad aliases validate padding", function()
  local input = torch.ones(1, 1, 2)
  assert_error(function() torch.constant_pad_nd(input, {1}) end,
    "Padding")
end)
