-- Additional losses: SmoothL1, Huber, MarginRanking, CosineEmbedding, Triplet.

local torch = require("torch")
local nn = require("torch.nn")

test("SmoothL1Loss uses beta for the quadratic region", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({0, 2}, {dtype = torch.float64})
  assert_near(nn.SmoothL1Loss()(input, target):item(), 0.25, 1e-12)
  assert_near(nn.SmoothL1Loss("sum", 2)(input, target):item(), 0.25, 1e-12)
  assert_eq(nn.SmoothL1Loss("none")(input, target):totable(), {0.5, 0})
end)

test("HuberLoss switches at delta", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  local target = torch.tensor({0, 2}, {dtype = torch.float64})
  assert_near(nn.HuberLoss()(input, target):item(), 0.25, 1e-12)
  assert_near(nn.HuberLoss("sum", 2)(input, target):item(), 0.5, 1e-12)
  assert_eq(nn.HuberLoss("none")(input, target):totable(), {0.5, 0})
end)

test("MarginRankingLoss penalizes violated margins", function()
  local first = torch.tensor({0}, {dtype = torch.float64})
  local second = torch.tensor({1}, {dtype = torch.float64})
  assert_eq(nn.MarginRankingLoss()(first, second,
    torch.tensor({1}, {dtype = torch.float64})):item(), 1)
  assert_eq(nn.MarginRankingLoss()(first, second,
    torch.tensor({-1}, {dtype = torch.float64})):item(), 0)
  assert_eq(nn.MarginRankingLoss(2)(first, second,
    torch.tensor({1}, {dtype = torch.float64})):item(), 3)
end)

test("CosineEmbeddingLoss rewards similar and penalizes dissimilar pairs", function()
  local first = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local same = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local opposite = torch.tensor({{-1, 0}}, {dtype = torch.float64})
  assert_near(nn.CosineEmbeddingLoss()(first, same,
    torch.tensor({1}, {dtype = torch.float64})):item(), 0, 1e-12)
  assert_near(nn.CosineEmbeddingLoss()(first, opposite,
    torch.tensor({1}, {dtype = torch.float64})):item(), 2, 1e-6)
  assert_near(nn.CosineEmbeddingLoss(0.5)(first, same,
    torch.tensor({-1}, {dtype = torch.float64})):item(), 0.5, 1e-6)
end)

test("TripletMarginLoss compares positive and negative distances", function()
  local anchor = torch.tensor({{0, 0}}, {dtype = torch.float64})
  local far = torch.tensor({{3, 0}}, {dtype = torch.float64})
  local near = torch.tensor({{1, 0}}, {dtype = torch.float64})
  assert_near(nn.TripletMarginLoss()(anchor, far, near):item(), 3, 1e-5)
  assert_eq(nn.TripletMarginLoss()(anchor, near, far):item(), 0)
end)

test("new losses support reductions and gradients", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local target = torch.tensor({0, 2}, {dtype = torch.float64})
  nn.SmoothL1Loss("sum")(input, target):backward()
  assert_shape(input:grad(), {2})

  local anchor = torch.tensor({{0, 0}}, {dtype = torch.float64,
    requires_grad = true})
  local positive = torch.tensor({{3, 0}}, {dtype = torch.float64})
  local negative = torch.tensor({{1, 0}}, {dtype = torch.float64})
  nn.TripletMarginLoss()(anchor, positive, negative):backward()
  assert_shape(anchor:grad(), {1, 2})
end)

test("new losses validate parameters", function()
  local input = torch.tensor({1}, {dtype = torch.float64})
  local target = torch.tensor({0}, {dtype = torch.float64})
  assert_error(function() nn.SmoothL1Loss("mean", 0)(input, target) end,
    "positive")
  assert_error(function() nn.HuberLoss("mean", -1)(input, target) end,
    "positive")
  assert_error(function() nn.MarginRankingLoss()(input, target, 1) end,
    "tensor")
end)
