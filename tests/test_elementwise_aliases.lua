-- Module-level elementwise aliases: relu, sigmoid, tanh, exp, log.

local torch = require("torch")

test("relu applies the rectifier", function()
  local x = torch.tensor({-2, 0, 3}, {dtype = torch.float64})
  assert_eq(torch.relu(x):totable(), {0, 0, 3})
  assert_eq(torch.relu(x):dtype(), "float64")
end)

test("sigmoid and tanh match the stable forms", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local sigmoid = torch.sigmoid(x)
  assert_near(sigmoid:get(1), 0.2689414213699951, 1e-12)
  assert_near(sigmoid:get(2), 0.5, 1e-12)
  assert_near(sigmoid:get(3), 0.7310585786300049, 1e-12)
  local tanh = torch.tanh(x)
  assert_near(tanh:get(1), -0.7615941559557649, 1e-12)
  assert_near(tanh:get(3), 0.7615941559557649, 1e-12)
end)

test("exp and log are inverse on positive values", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  local exponentiated = torch.exp(x)
  assert_near(exponentiated:get(1), 1, 1e-12)
  assert_near(exponentiated:get(2), math.exp(1), 1e-12)
  assert_true(torch.log(exponentiated):allclose(x, 1e-12, 1e-12))
end)

test("aliases preserve float16 and integer relu", function()
  local half = torch.tensor({1, 2}, {dtype = torch.float16})
  assert_eq(torch.sigmoid(half):dtype(), "float16")
  assert_eq(torch.tanh(half):dtype(), "float16")
  assert_eq(torch.exp(half):dtype(), "float16")
  local integers = torch.tensor({-1, 2}, {dtype = torch.int64})
  assert_eq(torch.relu(integers):totable(), {0, 2})
end)

test("aliases remain differentiable", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.relu(x):sum():backward()
  assert_shape(x:grad(), {3})

  local y = torch.tensor({0, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.exp(y):sum():backward()
  assert_shape(y:grad(), {2})
end)

test("sigmoid and tanh compose correctly", function()
  local x = torch.tensor({0.5}, {dtype = torch.float64})
  local identity = torch.tanh(x):sub(torch.sigmoid(x:mul(2)):mul(2):sub(1))
  assert_near(identity:get(1), 0, 1e-12)
end)

test("aliases validate tensors", function()
  assert_error(function() torch.relu(1) end, "expects a tensor")
  assert_error(function() torch.sigmoid(1) end, "expects a tensor")
  assert_error(function() torch.tanh(1) end, "expects a tensor")
  assert_error(function() torch.exp(1) end, "expects a tensor")
  assert_error(function() torch.log(1) end, "expects a tensor")
end)
