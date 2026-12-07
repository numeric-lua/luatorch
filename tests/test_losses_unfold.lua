-- Functional losses and unfold: multi_margin, multilabel_margin,
-- gaussian_nll, triplet-with-distance, unfold.

local torch = require("torch")
local F = require("torch.nn.functional")

test("multi_margin_loss applies the class margin", function()
  local input = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
  local target = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_near(F.multi_margin_loss(input, target):item(), 1, 1e-12)
  assert_near(F.multi_margin_loss(input, target, 2):item(), 2, 1e-12)
end)

test("multilabel_margin_loss handles padded target rows", function()
  local input = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
  local target = torch.tensor({{1, -1}, {2, -1}}, {dtype = torch.int64})
  assert_near(F.multilabel_margin_loss(input, target):item(), 1, 1e-12)
end)

test("gaussian_nll_loss evaluates the variance term", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local target = torch.tensor({0}, {dtype = torch.float64})
  assert_near(F.gaussian_nll_loss(input, target,
    torch.tensor({1}, {dtype = torch.float64})):item(), 0, 1e-12)
  assert_near(F.gaussian_nll_loss(input, target,
    torch.tensor({4}, {dtype = torch.float64})):item(),
    0.5 * math.log(4), 1e-12)
end)

test("triplet_margin_with_distance_loss uses the distance callback", function()
  local anchor = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local positive = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local negative = torch.tensor({{0, 1}}, {dtype = torch.float64})
  local l1 = function(a, b) return a:sub(b):abs():sum(-1) end
  assert_near(F.triplet_margin_with_distance_loss(anchor, positive, negative,
    1, l1):item(), 0, 1e-12)
  assert_near(F.triplet_margin_with_distance_loss(anchor, positive, negative,
    3, l1):item(), 1, 1e-12)
end)

test("unfold extracts sliding blocks", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 1, 4, 4)
  local output = F.unfold(input, 2)
  assert_shape(output, {1, 4, 9})
  assert_eq(output:get(1, 1, 1), 0)
  assert_eq(output:get(1, 4, 1), 5)
  assert_eq(output:get(1, 1, 9), 10)
  assert_eq(output:get(1, 4, 9), 15)
end)

test("new losses and unfold preserve gradients", function()
  local input = torch.tensor({{0, 1}}, {dtype = torch.float64,
    requires_grad = true})
  F.multi_margin_loss(input, torch.tensor({1}, {dtype = torch.int64}))
    :backward()
  assert_shape(input:grad(), {1, 2})

  local block = torch.tensor({{0}}, {dtype = torch.float64,
    requires_grad = true})
  F.gaussian_nll_loss(block, block, torch.ones(1, 1,
    {dtype = torch.float64})):backward()
  assert_shape(block:grad(), {1, 1})
end)

test("new losses and unfold validate their inputs", function()
  local input = torch.zeros(2, 2)
  assert_error(function() F.multi_margin_loss(input, torch.tensor({0})) end,
    "target")
  assert_error(function() F.multilabel_margin_loss(input, torch.zeros(2)) end,
    "2-D")
  assert_error(function() F.gaussian_nll_loss(input, input, 0) end,
    "variance")
  assert_error(function() F.unfold(torch.zeros(2, 2), 2) end, "NCHW")
end)
