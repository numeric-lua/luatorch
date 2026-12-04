-- Loss aliases: margin_ranking, cosine_embedding, triplet_margin,
-- binary_cross_entropy, kl_div.

local torch = require("torch")

test("margin_ranking_loss applies the target sign and margin", function()
  local first = torch.tensor({1, 0}, {dtype = torch.float64})
  local second = torch.tensor({0, 1}, {dtype = torch.float64})
  local target = torch.tensor({1, 1}, {dtype = torch.float64})
  assert_near(torch.margin_ranking_loss(first, second, target):item(),
    0.5, 1e-12)
  assert_near(torch.margin_ranking_loss(first, second, target, 2):item(),
    2, 1e-12)
end)

test("cosine_embedding_loss uses the cosine similarity", function()
  local first = torch.tensor({{1, 0}, {1, 0}}, {dtype = torch.float64})
  local second = torch.tensor({{1, 0}, {1, 0}}, {dtype = torch.float64})
  local target = torch.tensor({1, -1}, {dtype = torch.float64})
  assert_near(torch.cosine_embedding_loss(first, second, target):item(),
    0.5, 1e-12)
end)

test("triplet_margin_loss uses pairwise distances", function()
  local anchor = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local positive = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local negative = torch.tensor({{0, 1}}, {dtype = torch.float64})
  assert_near(torch.triplet_margin_loss(anchor, positive, negative):item(),
    0, 1e-12)
  assert_near(torch.triplet_margin_loss(anchor, positive, negative, 3):item(),
    3 - math.sqrt(2 + 1e-6) + math.sqrt(1e-6), 1e-12)
end)

test("binary_cross_entropy computes the probability form", function()
  local input = torch.tensor({0.5}, {dtype = torch.float64})
  local target = torch.tensor({1}, {dtype = torch.float64})
  assert_near(torch.binary_cross_entropy(input, target):item(),
    -math.log(0.5), 1e-12)
end)

test("kl_div computes pointwise relative entropy", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local target = torch.tensor({0.5}, {dtype = torch.float64})
  assert_near(torch.kl_div(input, target):item(), 0.5 * math.log(0.5),
    1e-12)
end)

test("loss aliases preserve gradients and reductions", function()
  local input = torch.tensor({0.5, 0.5}, {dtype = torch.float64,
    requires_grad = true})
  local target = torch.tensor({1, 0}, {dtype = torch.float64})
  torch.binary_cross_entropy(input, target, "sum"):backward()
  assert_shape(input:grad(), {2})
  assert_eq(torch.kl_div(input, target, "none"):sizes(), {2})
end)

test("loss aliases validate tensors", function()
  local target = torch.zeros(2)
  assert_error(function() torch.margin_ranking_loss(1, target, target) end,
    "expects tensors")
  assert_error(function() torch.cosine_embedding_loss(1, target, target) end,
    "expects tensors")
  assert_error(function() torch.triplet_margin_loss(1, target, target) end,
    "expects tensors")
  assert_error(function() torch.binary_cross_entropy(1, target) end,
    "expects a tensor")
  assert_error(function() torch.kl_div(1, target) end, "expects a tensor")
end)
