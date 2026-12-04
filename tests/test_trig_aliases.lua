-- Module-level trigonometric aliases: cos, sin, tan, acos, asin.

local torch = require("torch")

test("cos and sin evaluate the standard values", function()
  local x = torch.tensor({0, math.pi / 2, math.pi}, {dtype = torch.float64})
  local cosine = torch.cos(x)
  local sine = torch.sin(x)
  assert_near(cosine:get(1), 1, 1e-12)
  assert_near(cosine:get(2), 0, 1e-12)
  assert_near(cosine:get(3), -1, 1e-12)
  assert_near(sine:get(1), 0, 1e-12)
  assert_near(sine:get(2), 1, 1e-12)
  assert_near(sine:get(3), 0, 1e-12)
end)

test("tan evaluates the standard values", function()
  local x = torch.tensor({0, math.pi / 4, -math.pi / 4},
    {dtype = torch.float64})
  local values = torch.tan(x)
  assert_near(values:get(1), 0, 1e-12)
  assert_near(values:get(2), 1, 1e-12)
  assert_near(values:get(3), -1, 1e-12)
end)

test("acos and asin invert cosine and sine", function()
  local angles = torch.tensor({0, 0.5, 1, -1}, {dtype = torch.float64})
  assert_true(torch.cos(torch.acos(angles)):allclose(angles, 1e-12, 1e-12))
  assert_true(torch.sin(torch.asin(angles)):allclose(angles, 1e-12, 1e-12))
  assert_near(torch.acos(torch.tensor(0, {dtype = torch.float64})):item(),
    math.pi / 2, 1e-12)
  assert_near(torch.asin(torch.tensor(1, {dtype = torch.float64})):item(),
    math.pi / 2, 1e-12)
end)

test("trig aliases preserve float16 and gradients", function()
  local half = torch.tensor({0, 1}, {dtype = torch.float16})
  assert_eq(torch.cos(half):dtype(), "float16")
  assert_eq(torch.sin(half):dtype(), "float16")
  assert_eq(torch.tan(half):dtype(), "float16")

  local x = torch.tensor({0.5}, {dtype = torch.float64,
    requires_grad = true})
  torch.sin(x):sum():backward()
  assert_shape(x:grad(), {1})
end)

test("acos and asin return NaN outside the domain", function()
  local values = torch.tensor({2, -2}, {dtype = torch.float64})
  assert_true(torch.acos(values):get(1) ~= torch.acos(values):get(1))
  assert_true(torch.asin(values):get(2) ~= torch.asin(values):get(2))
end)

test("trig aliases are differentiable through the inverse forms", function()
  local x = torch.tensor({0.25}, {dtype = torch.float64,
    requires_grad = true})
  torch.acos(x):backward()
  assert_shape(x:grad(), {1})
  local y = torch.tensor({0.25}, {dtype = torch.float64,
    requires_grad = true})
  torch.asin(y):backward()
  assert_shape(y:grad(), {1})
end)

test("trig aliases validate tensors", function()
  assert_error(function() torch.cos(1) end, "expects a tensor")
  assert_error(function() torch.sin(1) end, "expects a tensor")
  assert_error(function() torch.tan(1) end, "expects a tensor")
  assert_error(function() torch.acos(1) end, "expects a tensor")
  assert_error(function() torch.asin(1) end, "expects a tensor")
end)
