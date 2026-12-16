-- Top-level functional aliases: linear, fold, conv1d, conv3d,
-- conv_transpose3d.

local torch = require("torch")
local F = require("torch.nn.functional")

test("torch.linear matches F.linear", function()
  local input = torch.ones(2, 2)
  local weight = torch.eye(2, 2)
  assert_true(torch.linear(input, weight):allclose(F.linear(input, weight)))
end)

test("torch.fold matches F.fold", function()
  local input = torch.arange(1, 5, {dtype = torch.float64}):reshape(1, 1, 2, 2)
  local columns = F.unfold(input, 2)
  local folded = torch.fold(columns, {2, 2}, 2)
  assert_shape(folded, {1, 1, 2, 2})
  assert_true(folded:allclose(F.fold(columns, {2, 2}, 2)))
end)

test("torch.conv1d computes one-dimensional convolution", function()
  local input = torch.ones(1, 1, 3)
  local weight = torch.ones(1, 1, 2)
  local output = torch.conv1d(input, weight)
  assert_shape(output, {1, 1, 2})
  assert_eq(output:get(1, 1, 1), 2)
end)

test("torch.conv3d computes three-dimensional convolution", function()
  local input = torch.ones(1, 1, 2, 2, 2)
  local weight = torch.ones(1, 1, 1, 1, 1)
  assert_shape(torch.conv3d(input, weight), {1, 1, 2, 2, 2})
end)

test("torch.conv_transpose3d computes transposed convolution", function()
  local input = torch.ones(1, 1, 2, 2, 2)
  local weight = torch.ones(1, 1, 1, 1, 1)
  assert_shape(torch.conv_transpose3d(input, weight), {1, 1, 2, 2, 2})
end)

test("top-level aliases preserve dtypes", function()
  local input = torch.ones(1, 1, 2, 2, {dtype = torch.float64})
  local weight = torch.ones(1, 1, 2, {dtype = torch.float64})
  assert_eq(torch.conv1d(input:reshape(1, 1, 4), weight:reshape(1, 1, 2))
    :dtype(), "float64")
  local linear = torch.linear(input:reshape(1, 4),
    torch.ones(1, 4, { dtype = torch.float64 }))
  assert_eq(linear:dtype(), "float64")
end)

test("top-level aliases validate inputs", function()
  assert_error(function() torch.linear(torch.ones(2), torch.ones(2, 3)) end,
    "shapes")
  assert_error(function() torch.fold(torch.ones(2, 2), {2, 2}, 2) end,
    "fold")
end)
