-- Top-level aliases: conv_transpose1d, embedding_bag, max_unpool*.

local torch = require("torch")
local F = require("torch.nn.functional")

test("torch.conv_transpose1d computes transposed convolution", function()
  local input = torch.ones(1, 1, 2)
  local weight = torch.ones(1, 1, 2)
  local output = torch.conv_transpose1d(input, weight)
  assert_shape(output, {1, 1, 3})
  assert_eq(output:get(1, 1, 2), 2)
end)

test("torch.embedding_bag delegates to F.embedding_bag", function()
  local weight = torch.ones(3, 2, {dtype = torch.float64})
  local indices = torch.tensor({1, 1, 2}, {dtype = torch.int64})
  local offsets = torch.tensor({1, 3}, {dtype = torch.int64})
  local output = torch.embedding_bag(indices, weight, offsets)
  assert_shape(output, {2, 2})
  assert_eq(output:get(1, 1), 1)
  assert_eq(output:get(2, 1), 1)
end)

test("torch.max_unpool1d scatters values", function()
  local values = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{1, 3}}}, {dtype = torch.int64})
  assert_eq(torch.max_unpool1d(values, indices, 4):totable(),
    {{{1, 0, 2, 0}}})
end)

test("torch.max_unpool2d scatters values", function()
  local values = torch.tensor({{{{1, 2}, {3, 4}}}},
    {dtype = torch.float64})
  local indices = torch.tensor({{{{1, 4}, {13, 16}}}},
    {dtype = torch.int64})
  local output = torch.max_unpool2d(values, indices, {4, 4})
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:get(1, 1, 4, 4), 4)
end)

test("torch.max_unpool3d scatters values", function()
  local values = torch.tensor({{{{{1, 2}}}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{{{1, 8}}}}}, {dtype = torch.int64})
  local output = torch.max_unpool3d(values, indices, {2, 2, 2})
  assert_shape(output, {1, 1, 2, 2, 2})
  assert_eq(output:get(1, 1, 2, 2, 2), 2)
end)

test("aliases preserve dtypes", function()
  local values = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local indices = torch.tensor({{{1, 3}}}, {dtype = torch.int64})
  assert_eq(torch.max_unpool1d(values, indices, 4):dtype(), "float64")
  local input = torch.ones(1, 1, 2, {dtype = torch.float64})
  local weight = torch.ones(1, 1, 2, {dtype = torch.float64})
  assert_eq(torch.conv_transpose1d(input, weight):dtype(), "float64")
end)

test("aliases validate their inputs", function()
  local values = torch.zeros(1, 1, 2)
  local indices = torch.zeros(1, 1, 2, {dtype = torch.int64})
  assert_error(function()
    torch.max_unpool1d(torch.zeros(1, 1), indices, 4)
  end, "N,C,spatial")
  assert_error(function()
    torch.embedding_bag(torch.tensor({{1}}, {dtype = torch.int64}),
      torch.ones(2, 2), torch.tensor({1}, {dtype = torch.int64}))
  end, "1-D")
end)
