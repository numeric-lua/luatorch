-- Additional losses: PoissonNLL, KLDiv, HingeEmbedding, SoftMargin,
-- MultiLabelSoftMargin.

local torch = require("torch")
local nn = require("torch.nn")

test("PoissonNLLLoss supports log-input and raw-input forms", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({2, 3}, {dtype = torch.float64})
  local expected = (math.exp(1) - 2 + math.exp(2) - 6) / 2
  assert_near(nn.PoissonNLLLoss()(input, target):item(), expected, 1e-12)
  local raw = nn.PoissonNLLLoss("mean", false)(input, target)
  assert_near(raw:item(),
    (1 - 2 * math.log(1 + 1e-8) + 2 - 3 * math.log(2 + 1e-8)) / 2,
    1e-8)
  assert_eq(nn.PoissonNLLLoss("none")(input, target):sizes(), {2})
end)

test("KLDivLoss computes pointwise KL and log-target form", function()
  local input = torch.tensor({0, 0}, {dtype = torch.float64})
  local target = torch.tensor({0.5, 0.5}, {dtype = torch.float64})
  assert_near(nn.KLDivLoss()(input, target):item(),
    0.5 * math.log(0.5), 1e-12)
  local log_target = target:log()
  assert_near(nn.KLDivLoss("mean", true)(input, log_target):item(),
    0.5 * math.log(0.5), 1e-12)
  assert_eq(nn.KLDivLoss("none")(input, target):sizes(), {2})
end)

test("HingeEmbeddingLoss uses margin for negative pairs", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({1, -1}, {dtype = torch.float64})
  assert_near(nn.HingeEmbeddingLoss()(input, target):item(), 0.5, 1e-12)
  assert_near(nn.HingeEmbeddingLoss(3)(input, target):item(), 1, 1e-12)
end)

test("SoftMarginLoss is softplus of -y*x", function()
  local input = torch.tensor({0, 1}, {dtype = torch.float64})
  local target = torch.tensor({-1, 1}, {dtype = torch.float64})
  assert_near(nn.SoftMarginLoss()(input, target):item(),
    (math.log(2) + math.log(1 + math.exp(-1))) / 2, 1e-12)
end)

test("MultiLabelSoftMarginLoss averages per-label BCE", function()
  local input = torch.tensor({{0, 1}}, {dtype = torch.float64})
  local target = torch.tensor({{0, 1}}, {dtype = torch.float64})
  assert_near(nn.MultiLabelSoftMarginLoss()(input, target):item(),
    (math.log(2) + math.log(1 + math.exp(-1))) / 2, 1e-12)
end)

test("new losses support reductions and gradients", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local target = torch.tensor({2, 3}, {dtype = torch.float64})
  nn.PoissonNLLLoss("sum")(input, target):backward()
  assert_shape(input:grad(), {2})

  local logits = torch.tensor({0, 1}, {dtype = torch.float64,
    requires_grad = true})
  nn.SoftMarginLoss()(logits, torch.tensor({-1, 1},
    {dtype = torch.float64})):backward()
  assert_shape(logits:grad(), {2})
end)

test("new losses validate reduction names", function()
  assert_error(function() nn.KLDivLoss("bogus") end, "invalid reduction")
  assert_error(function() nn.SoftMarginLoss("bogus") end, "invalid reduction")
end)
