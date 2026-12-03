-- Shape/index helpers: argwhere, positive, ravel, swapaxes, swapdims.

local torch = require("torch")

test("argwhere returns 1-based indices of non-zero entries", function()
  local x = torch.tensor({{1, 0}, {0, 2}}, {dtype = torch.float64})
  local indices = torch.argwhere(x)
  assert_eq(indices:totable(), {{1, 1}, {2, 2}})
  assert_eq(indices:dtype(), "int64")
  assert_shape(torch.argwhere(torch.zeros(2, 3)), {0, 2})
end)

test("positive returns an equivalent tensor", function()
  local x = torch.tensor({-2, 0, 3}, {dtype = torch.float64})
  assert_eq(torch.positive(x):totable(), {-2, 0, 3})
  assert_true(torch.positive(x) ~= x)
  local integers = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_eq(torch.positive(integers):dtype(), "int64")
end)

test("ravel flattens in row-major order", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(torch.ravel(x):totable(), {1, 2, 3, 4})
  assert_shape(torch.ravel(x), {4})
  assert_shape(x:ravel(), {4})
end)

test("swapaxes and swapdims transpose dimensions", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
  assert_shape(torch.swapaxes(x, 1, 2), {3, 2})
  assert_shape(torch.swapdims(x, 1, 2), {3, 2})
  assert_eq(torch.swapaxes(x, 1, 2):get(3, 2), 6)
  assert_eq(x:swapdims(1, 2):sizes()[1], 3)
end)

test("shape helpers preserve dtype and values", function()
  local half = torch.tensor({{1, 2}}, {dtype = torch.float16})
  assert_eq(torch.ravel(half):dtype(), "float16")
  assert_eq(torch.swapaxes(half, 1, 2):dtype(), "float16")
  assert_eq(torch.positive(half):dtype(), "float16")
end)

test("shape helpers remain differentiable", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.positive(x):sum():backward()
  assert_shape(x:grad(), {2, 2})

  local y = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.ravel(y):sum():backward()
  assert_shape(y:grad(), {2, 2})
end)

test("shape helpers validate tensors and dimensions", function()
  assert_error(function() torch.argwhere(1) end, "expects a tensor")
  assert_error(function() torch.positive(1) end, "expects a tensor")
  assert_error(function() torch.ravel(1) end, "expects a tensor")
  assert_error(function() torch.swapaxes(1, 1, 2) end, "expects a tensor")
  assert_error(function() torch.swapdims(1, 1, 2) end, "expects a tensor")
  assert_error(function()
    torch.swapaxes(torch.zeros(2, 2), 1, 3)
  end, "dimension")
end)
