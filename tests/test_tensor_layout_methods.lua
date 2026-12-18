-- Tensor layout/value methods: bilinear, unflatten, rot90, movedim,
-- flipud/fliplr.

local torch = require("torch")

test("Tensor:bilinear evaluates the bilinear form", function()
  local a = torch.ones(1, 2, { dtype = torch.float64 })
  local b = torch.ones(1, 2, { dtype = torch.float64 })
  local weight = torch.ones(2, 2, 2, { dtype = torch.float64 })
  assert_eq(a:bilinear(b, weight):totable(), {{4, 4}})
end)

test("Tensor:unflatten splits a dimension", function()
  local input = torch.zeros(2, 6)
  local output = input:unflatten(2, {2, 3})
  assert_shape(output, {2, 2, 3})
end)

test("Tensor:rot90 rotates matrix dimensions", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  assert_eq(input:rot90(1):totable(), {{2, 4}, {1, 3}})
  assert_eq(input:rot90(2):totable(), {{4, 3}, {2, 1}})
end)

test("Tensor:movedim moves axes", function()
  local input = torch.zeros(2, 3, 4)
  assert_shape(input:movedim(1, 3), {3, 4, 2})
  assert_shape(input:movedim({1, 2}, {2, 3}), {3, 4, 2})
end)

test("Tensor:flipud and Tensor:fliplr", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  assert_eq(input:flipud():totable(), {{3, 4}, {1, 2}})
  assert_eq(input:fliplr():totable(), {{2, 1}, {4, 3}})
end)

test("layout methods preserve dtypes", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_eq(input:flipud():dtype(), "float64")
  assert_eq(input:rot90(1):dtype(), "float64")
  assert_eq(input:movedim(1, 2):dtype(), "float64")
end)

test("layout methods validate tensor arguments", function()
  local input = torch.ones(2)
  assert_error(function() input:bilinear(1, torch.ones(2, 2, 2)) end,
    "tensor")
end)
