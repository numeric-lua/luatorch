-- Unary aliases: log1p, square, reciprocal, negative, erfcx.

local torch = require("torch")

test("log1p is accurate for small arguments", function()
  local x = torch.tensor({0, 1e-10, 1}, {dtype = torch.float64})
  local values = torch.log1p(x)
  assert_near(values:get(1), 0, 1e-15)
  assert_near(values:get(2), 1e-10, 1e-18)
  assert_near(values:get(3), math.log(2), 1e-12)
  assert_eq(values:dtype(), "float64")
end)

test("square and reciprocal preserve the input dtype", function()
  local integers = torch.tensor({-2, 3}, {dtype = torch.int64})
  assert_eq(torch.square(integers):totable(), {4, 9})
  assert_eq(torch.square(integers):dtype(), "int64")
  local floats = torch.tensor({2, 4}, {dtype = torch.float64})
  assert_eq(torch.reciprocal(floats):totable(), {0.5, 0.25})
end)

test("negative flips the sign", function()
  local x = torch.tensor({-2, 0, 3}, {dtype = torch.float64})
  assert_eq(torch.negative(x):totable(), {2, 0, -3})
  assert_eq(x:neg():totable(), {2, 0, -3})
end)

test("erfcx evaluates exp(x^2) * erfc(x)", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_near(torch.erfcx(x):get(1), 1, 1e-12)
  assert_near(torch.erfcx(x):get(2), 0.427583576155807, 1e-12)
  assert_near(torch.erfcx(x):get(3), 0.255395676310505, 1e-12)
  assert_near(torch.special.erfcx(x):get(2),
    0.427583576155807, 1e-12)
end)

test("unary helpers remain differentiable", function()
  local x = torch.tensor({0.5, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.log1p(x):sum():backward()
  assert_shape(x:grad(), {2})

  local y = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  torch.erfcx(y):sum():backward()
  assert_shape(y:grad(), {2})
end)

test("unary aliases validate tensors and handle zeros", function()
  assert_error(function() torch.log1p(1) end, "expects a tensor")
  assert_error(function() torch.square(1) end, "expects a tensor")
  assert_error(function() torch.reciprocal(1) end, "expects a tensor")
  assert_error(function() torch.negative(1) end, "expects a tensor")
  assert_error(function() torch.erfcx(1) end, "expects a tensor")
  local zero = torch.tensor({0}, {dtype = torch.float64})
  assert_true(torch.reciprocal(zero):get(1) == math.huge)
end)

test("unary helpers support float16 and integer square", function()
  local half = torch.tensor({1, 2}, {dtype = torch.float16})
  assert_eq(torch.square(half):dtype(), "float16")
  assert_eq(torch.negative(half):dtype(), "float16")
  assert_eq(torch.log1p(half):dtype(), "float16")
end)
