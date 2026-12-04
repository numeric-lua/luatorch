-- Module-level aliases: atan, sinh, cosh, floor, ceil.

local torch = require("torch")

test("atan evaluates the inverse tangent", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local values = torch.atan(x)
  assert_near(values:get(1), -math.pi / 4, 1e-12)
  assert_near(values:get(2), 0, 1e-12)
  assert_near(values:get(3), math.pi / 4, 1e-12)
end)

test("sinh and cosh satisfy the hyperbolic identity", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local sinh = torch.sinh(x)
  local cosh = torch.cosh(x)
  assert_near(sinh:get(1), -1.1752011936438014, 1e-12)
  assert_near(cosh:get(1), 1.5430806348152437, 1e-12)
  assert_true(cosh:pow(2):sub(sinh:pow(2)):allclose(
    torch.ones(3, {dtype = torch.float64}), 1e-12, 1e-12))
end)

test("floor and ceil round toward the correct direction", function()
  local x = torch.tensor({-1.2, -0.5, 0, 0.5, 2.9},
    {dtype = torch.float64})
  assert_eq(torch.floor(x):totable(), {-2, -1, 0, 0, 2})
  assert_eq(torch.ceil(x):totable(), {-1, 0, 0, 1, 3})
end)

test("aliases preserve float16 and float32", function()
  local half = torch.tensor({0.5, 1.5}, {dtype = torch.float16})
  assert_eq(torch.floor(half):dtype(), "float16")
  assert_eq(torch.ceil(half):dtype(), "float16")
  assert_eq(torch.atan(half):dtype(), "float16")
  assert_eq(torch.sinh(half):dtype(), "float16")
  assert_eq(torch.cosh(half):dtype(), "float16")
  assert_eq(torch.atan(torch.tensor({0.5}, {dtype = torch.float32}))
    :dtype(), "float32")
end)

test("aliases remain differentiable", function()
  local x = torch.tensor({0.5, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.atan(x):sum():backward()
  assert_shape(x:grad(), {2})

  local y = torch.tensor({0.5, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.sinh(y):sum():backward()
  assert_shape(y:grad(), {2})
end)

test("hyperbolic functions preserve odd/even symmetry", function()
  local x = torch.tensor({0.5, 1}, {dtype = torch.float64})
  assert_true(torch.sinh(x:neg()):allclose(torch.sinh(x):neg(),
    1e-12, 1e-12))
  assert_true(torch.cosh(x:neg()):allclose(torch.cosh(x), 1e-12, 1e-12))
end)

test("aliases validate tensors", function()
  assert_error(function() torch.atan(1) end, "expects a tensor")
  assert_error(function() torch.sinh(1) end, "expects a tensor")
  assert_error(function() torch.cosh(1) end, "expects a tensor")
  assert_error(function() torch.floor(1) end, "expects a tensor")
  assert_error(function() torch.ceil(1) end, "expects a tensor")
end)
