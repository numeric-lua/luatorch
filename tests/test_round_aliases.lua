-- Module-level aliases: round, trunc, rsqrt, neg, clamp.

local torch = require("torch")

test("round uses the nearest representable integer", function()
  local x = torch.tensor({-1.6, -1.5, -0.5, 0.5, 1.5, 1.6},
    {dtype = torch.float64})
  assert_eq(torch.round(x):totable(), {-2, -2, 0, 0, 2, 2})
end)

test("trunc rounds toward zero", function()
  local x = torch.tensor({-1.9, -0.5, 0.5, 1.9}, {dtype = torch.float64})
  assert_eq(torch.trunc(x):totable(), {-1, 0, 0, 1})
end)

test("rsqrt computes the reciprocal square root", function()
  local x = torch.tensor({1, 4, 9}, {dtype = torch.float64})
  assert_eq(torch.rsqrt(x):totable(), {1, 0.5, 1 / 3})
end)

test("neg flips the sign", function()
  local x = torch.tensor({-2, 0, 3}, {dtype = torch.float64})
  assert_eq(torch.neg(x):totable(), {2, 0, -3})
end)

test("clamp bounds both sides", function()
  local x = torch.tensor({-2, -0.5, 0.5, 2}, {dtype = torch.float64})
  assert_eq(torch.clamp(x, -1, 1):totable(), {-1, -0.5, 0.5, 1})
  assert_eq(torch.clamp(x, 0):totable(), {0, 0, 0.5, 2})
end)

test("aliases preserve dtypes and gradients", function()
  local half = torch.tensor({0.5, 1.5}, {dtype = torch.float16})
  assert_eq(torch.round(half):dtype(), "float16")
  assert_eq(torch.trunc(half):dtype(), "float16")
  assert_eq(torch.rsqrt(half):dtype(), "float16")
  assert_eq(torch.neg(half):dtype(), "float16")
  assert_eq(torch.clamp(half, 0, 1):dtype(), "float16")

  local x = torch.tensor({0.5, 2}, {dtype = torch.float64,
    requires_grad = true})
  torch.rsqrt(x):sum():backward()
  assert_shape(x:grad(), {2})
end)

test("aliases validate tensors", function()
  assert_error(function() torch.round(1) end, "expects a tensor")
  assert_error(function() torch.trunc(1) end, "expects a tensor")
  assert_error(function() torch.rsqrt(1) end, "expects a tensor")
  assert_error(function() torch.neg(1) end, "expects a tensor")
  assert_error(function() torch.clamp(1, 0, 1) end, "expects a tensor")
end)
