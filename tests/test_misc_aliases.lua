-- Aliases: poisson_nll_loss, soft_margin_loss,
-- multilabel_soft_margin_loss, dim, dsplit.

local torch = require("torch")

test("poisson_nll_loss defaults to log-input form", function()
  local input = torch.tensor({1}, {dtype = torch.float64})
  local target = torch.tensor({2}, {dtype = torch.float64})
  assert_near(torch.poisson_nll_loss(input, target):item(),
    math.exp(1) - 2, 1e-12)
end)

test("soft_margin_loss uses softplus(-y*x)", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local target = torch.tensor({-1}, {dtype = torch.float64})
  assert_near(torch.soft_margin_loss(input, target):item(), math.log(2),
    1e-12)
end)

test("multilabel_soft_margin_loss averages per-label BCE", function()
  local input = torch.tensor({{0, 1}}, {dtype = torch.float64})
  local target = torch.tensor({{0, 1}}, {dtype = torch.float64})
  assert_near(torch.multilabel_soft_margin_loss(input, target):item(),
    (math.log(2) + math.log(1 + math.exp(-1))) / 2, 1e-12)
end)

test("dim reports the tensor rank", function()
  assert_eq(torch.dim(torch.tensor(1, {dtype = torch.float64})), 0)
  assert_eq(torch.dim(torch.zeros(2, 3)), 2)
  assert_eq(torch.dim(torch.zeros(2, 3, 4)), 3)
end)

test("dsplit splits the third dimension", function()
  local input = torch.arange(16, {dtype = torch.float64}):reshape(2, 2, 4)
  local parts = torch.dsplit(input, 2)
  assert_shape(parts[1], {2, 2, 2})
  assert_shape(parts[2], {2, 2, 2})
  local uneven = torch.dsplit(input, {1, 3})
  assert_shape(uneven[1], {2, 2, 1})
  assert_shape(uneven[2], {2, 2, 3})
end)

test("aliases preserve dtypes and gradients", function()
  local input = torch.tensor({0.5}, {dtype = torch.float64,
    requires_grad = true})
  local target = torch.tensor({1}, {dtype = torch.float64})
  torch.soft_margin_loss(input, target):backward()
  assert_shape(input:grad(), {1})
  assert_eq(torch.poisson_nll_loss(input, target):dtype(), "float64")
end)

test("aliases validate tensors and dimensions", function()
  local target = torch.zeros(2)
  assert_error(function() torch.poisson_nll_loss(1, target) end,
    "expects a tensor")
  assert_error(function() torch.soft_margin_loss(1, target) end,
    "expects a tensor")
  assert_error(function() torch.multilabel_soft_margin_loss(1, target) end,
    "expects a tensor")
  assert_error(function() torch.dim(1) end, "expects a tensor")
  assert_error(function() torch.dsplit(torch.zeros(2, 2), 1) end,
    "3 dimensions")
end)
