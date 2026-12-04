-- Aliases: relu6, mish, row_stack, hsplit, vsplit.

local torch = require("torch")

test("relu6 clamps to the [0, 6] interval", function()
  local x = torch.tensor({-2, 0, 3, 7}, {dtype = torch.float64})
  assert_eq(torch.relu6(x):totable(), {0, 0, 3, 6})
end)

test("mish uses x * tanh(softplus(x))", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local output = torch.mish(x)
  assert_near(output:get(1), -0.3034014668, 1e-8)
  assert_near(output:get(2), 0, 1e-12)
  assert_near(output:get(3), 0.8650983883, 1e-8)
end)

test("row_stack mirrors vstack", function()
  local x = torch.tensor({{1, 2}}, {dtype = torch.float64})
  assert_eq(torch.row_stack({x, x}):totable(), {{1, 2}, {1, 2}})
  assert_eq(torch.row_stack({x, x}):sizes(), torch.vstack({x, x}):sizes())
end)

test("hsplit splits columns or vectors", function()
  local matrix = torch.tensor({{1, 2, 3, 4}, {5, 6, 7, 8}},
    {dtype = torch.float64})
  local parts = torch.hsplit(matrix, 2)
  assert_eq(parts[1]:totable(), {{1, 2}, {5, 6}})
  assert_eq(parts[2]:totable(), {{3, 4}, {7, 8}})

  local vector = torch.tensor({1, 2, 3, 4, 5, 6}, {dtype = torch.float64})
  local halves = torch.hsplit(vector, 2)
  assert_eq(halves[1]:totable(), {1, 2, 3})
  assert_eq(halves[2]:totable(), {4, 5, 6})

  local uneven = torch.hsplit(matrix, {1, 3})
  assert_shape(uneven[1], {2, 1})
  assert_shape(uneven[2], {2, 3})
end)

test("vsplit splits rows", function()
  local matrix = torch.tensor({{1, 2}, {3, 4}, {5, 6}},
    {dtype = torch.float64})
  local parts = torch.vsplit(matrix, 3)
  assert_eq(parts[1]:totable(), {{1, 2}})
  assert_eq(parts[3]:totable(), {{5, 6}})
end)

test("aliases preserve dtype and gradients", function()
  local half = torch.tensor({0.5, 1}, {dtype = torch.float16})
  assert_eq(torch.mish(half):dtype(), "float16")
  local x = torch.tensor({-1, 2}, {dtype = torch.float64,
    requires_grad = true})
  torch.relu6(x):sum():backward()
  assert_shape(x:grad(), {2})
  local matrix = torch.tensor({{1, 2}}, {dtype = torch.float64,
    requires_grad = true})
  torch.hsplit(matrix, 2)[1]:sum():backward()
  assert_shape(matrix:grad(), {1, 2})
end)

test("aliases validate tensors and split arguments", function()
  assert_error(function() torch.relu6(1) end, "expects a tensor")
  assert_error(function() torch.mish(1) end, "expects a tensor")
  assert_error(function() torch.hsplit(1, 2) end, "expects a tensor")
  assert_error(function() torch.vsplit(1, 2) end, "expects a tensor")
end)
