-- Module-level activation aliases: softmin, logsigmoid, threshold, celu,
-- hardtanh.

local torch = require("torch")

test("softmin normalizes the negated logits", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local output = torch.softmin(x, 1)
  assert_true(output:allclose(torch.softmax(x:neg(), 1), 1e-12, 1e-12))
  assert_near(output:sum():item(), 1, 1e-12)
end)

test("logsigmoid is numerically stable", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local output = torch.logsigmoid(x)
  assert_near(output:get(1), math.log(1 / (1 + math.exp(1))), 1e-12)
  assert_near(output:get(2), -math.log(2), 1e-12)
  assert_near(output:get(3), -math.log(1 + math.exp(-1)), 1e-12)
end)

test("threshold replaces values at or below the threshold", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  assert_eq(torch.threshold(x, 0, -2):totable(), {-2, -2, 1})
end)

test("celu applies the scaled exponential branch", function()
  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local output = torch.celu(x, 1)
  assert_near(output:get(1), math.exp(-1) - 1, 1e-12)
  assert_near(output:get(2), 0, 1e-12)
  assert_near(output:get(3), 1, 1e-12)
end)

test("hardtanh clamps to the requested interval", function()
  local x = torch.tensor({-2, -0.5, 0.5, 2}, {dtype = torch.float64})
  assert_eq(torch.hardtanh(x, -1, 1):totable(), {-1, -0.5, 0.5, 1})
end)

test("aliases preserve dtype and gradients", function()
  local half = torch.tensor({-1, 0, 1}, {dtype = torch.float16})
  assert_eq(torch.logsigmoid(half):dtype(), "float16")
  assert_eq(torch.celu(half, 1):dtype(), "float16")
  assert_eq(torch.hardtanh(half):dtype(), "float16")

  local x = torch.tensor({-1, 0, 1}, {dtype = torch.float64,
    requires_grad = true})
  torch.logsigmoid(x):sum():backward()
  assert_shape(x:grad(), {3})
end)

test("aliases validate tensors", function()
  assert_error(function() torch.softmin(1, 1) end, "expects a tensor")
  assert_error(function() torch.logsigmoid(1) end, "expects a tensor")
  assert_error(function() torch.threshold(1, 0, 0) end, "expects a tensor")
  assert_error(function() torch.celu(1) end, "expects a tensor")
  assert_error(function() torch.hardtanh(1) end, "expects a tensor")
end)
