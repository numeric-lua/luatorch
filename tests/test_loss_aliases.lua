-- Module-level loss aliases: mse, l1, smooth_l1, huber, hinge_embedding.

local torch = require("torch")

test("mse_loss averages squared differences", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({2, 4}, {dtype = torch.float64})
  assert_near(torch.mse_loss(input, target):item(), 2.5, 1e-12)
  assert_near(torch.mse_loss(input, target, "sum"):item(), 5, 1e-12)
end)

test("l1_loss averages absolute differences", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({2, 4}, {dtype = torch.float64})
  assert_near(torch.l1_loss(input, target):item(), 1.5, 1e-12)
  assert_eq(torch.l1_loss(input, target, "none"):totable(), {1, 2})
end)

test("smooth_l1_loss uses the quadratic branch", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local close = torch.tensor({0.5}, {dtype = torch.float64})
  local far = torch.tensor({2}, {dtype = torch.float64})
  assert_near(torch.smooth_l1_loss(input, close, "mean", 1):item(),
    0.125, 1e-12)
  assert_near(torch.smooth_l1_loss(input, far, "mean", 1):item(),
    1.5, 1e-12)
end)

test("huber_loss uses the linear branch", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local target = torch.tensor({2}, {dtype = torch.float64})
  assert_near(torch.huber_loss(input, target, "mean", 1):item(), 1.5, 1e-12)
  assert_near(torch.huber_loss(input, target, "mean", 3):item(), 2, 1e-12)
end)

test("hinge_embedding_loss handles positive and negative pairs", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({1, -1}, {dtype = torch.float64})
  assert_near(torch.hinge_embedding_loss(input, target):item(), 0.5, 1e-12)
  assert_near(torch.hinge_embedding_loss(input, target, 3):item(), 1,
    1e-12)
end)

test("loss aliases preserve dtypes and gradients", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local target = torch.tensor({2, 4}, {dtype = torch.float64})
  torch.mse_loss(input, target):backward()
  assert_shape(input:grad(), {2})
  assert_eq(torch.l1_loss(input, target):dtype(), "float64")
end)

test("loss aliases validate tensors", function()
  local target = torch.zeros(2)
  assert_error(function() torch.mse_loss(1, target) end, "expects a tensor")
  assert_error(function() torch.l1_loss(1, target) end, "expects a tensor")
  assert_error(function() torch.smooth_l1_loss(1, target) end,
    "expects a tensor")
  assert_error(function() torch.huber_loss(1, target) end, "expects a tensor")
  assert_error(function() torch.hinge_embedding_loss(1, target) end,
    "expects a tensor")
end)
