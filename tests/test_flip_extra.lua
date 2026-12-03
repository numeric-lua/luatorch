-- Array transforms: flip, fliplr, flipud, rot90, broadcast_to.

local torch = require("torch")

local function matrix()
  return torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
end

test("flip reverses one or more dimensions", function()
  assert_eq(torch.flip(matrix(), 1):totable(), {{4, 5, 6}, {1, 2, 3}})
  assert_eq(torch.flip(matrix(), 2):totable(), {{3, 2, 1}, {6, 5, 4}})
  assert_eq(torch.flip(matrix(), {1, 2}):totable(), {{6, 5, 4}, {3, 2, 1}})
end)

test("fliplr and flipud use the first two dimensions", function()
  assert_eq(torch.fliplr(matrix()):totable(), {{3, 2, 1}, {6, 5, 4}})
  assert_eq(torch.flipud(matrix()):totable(), {{4, 5, 6}, {1, 2, 3}})
end)

test("rot90 follows counter-clockwise quarter turns", function()
  assert_eq(torch.rot90(matrix()):totable(), {{3, 6}, {2, 5}, {1, 4}})
  assert_eq(torch.rot90(matrix(), 2):totable(), {{6, 5, 4}, {3, 2, 1}})
  assert_eq(torch.rot90(matrix(), 3):totable(), {{4, 1}, {5, 2}, {6, 3}})
  assert_eq(torch.rot90(matrix(), 4):totable(), matrix():totable())
end)

test("rot90 accepts custom dimensions", function()
  local cube = torch.arange(8, {dtype = torch.float64}):reshape(2, 2, 2)
  assert_shape(torch.rot90(cube, 1, {2, 3}), {2, 2, 2})
  assert_eq(torch.rot90(cube, 1, {2, 3}):get(1, 1, 1), 1)
end)

test("broadcast_to expands singleton dimensions", function()
  local row = torch.tensor({{1, 2, 3}}, {dtype = torch.float64})
  local output = torch.broadcast_to(row, {2, 3})
  assert_eq(output:totable(), {{1, 2, 3}, {1, 2, 3}})
  assert_shape(torch.broadcast_to(torch.ones(1, 1), {2, 4}), {2, 4})
end)

test("transforms preserve dtype and gradients", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.fliplr(x):sum():backward()
  assert_shape(x:grad(), {2, 2})
  assert_eq(torch.rot90(x):dtype(), "float64")
  assert_eq(torch.broadcast_to(torch.ones(1, 2), {3, 2}):dtype(), "float32")
end)

test("transforms validate dimensions and shapes", function()
  assert_error(function() torch.flip(1, 1) end, "expects a tensor")
  assert_error(function() torch.fliplr(torch.zeros(2)) end, "2 dimensions")
  assert_error(function() torch.flipud(1) end, "expects a tensor")
  assert_error(function() torch.rot90(matrix(), 0.5) end, "integer")
  assert_error(function() torch.rot90(matrix(), 1, {1, 1}) end, "distinct")
  assert_error(function() torch.broadcast_to(matrix(), 2) end, "shape")
end)
