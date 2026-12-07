-- Modules for the remaining functional losses and Unfold.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("MultiMarginLoss delegates to the functional form", function()
  local input = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
  local target = torch.tensor({1, 2}, {dtype = torch.int64})
  local module = nn.MultiMarginLoss(2, 1, "mean")
  assert_near(module(input, target):item(),
    F.multi_margin_loss(input, target, 2, 1, "mean"):item(), 1e-12)
end)

test("MultiLabelMarginLoss delegates to the functional form", function()
  local input = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
  local target = torch.tensor({{1, -1}, {2, -1}}, {dtype = torch.int64})
  assert_near(nn.MultiLabelMarginLoss()(input, target):item(),
    F.multilabel_margin_loss(input, target, "mean"):item(), 1e-12)
end)

test("GaussianNLLLoss delegates to the functional form", function()
  local input = torch.tensor({0}, {dtype = torch.float64})
  local target = torch.tensor({0}, {dtype = torch.float64})
  local variance = torch.tensor({4}, {dtype = torch.float64})
  assert_near(nn.GaussianNLLLoss()(input, target, variance):item(),
    0.5 * math.log(4), 1e-12)
end)

test("TripletMarginWithDistanceLoss accepts a distance callback", function()
  local anchor = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local positive = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local negative = torch.tensor({{0, 1}}, {dtype = torch.float64})
  local l1 = function(a, b) return a:sub(b):abs():sum(-1) end
  local module = nn.TripletMarginWithDistanceLoss(3, l1)
  assert_near(module(anchor, positive, negative):item(), 1, 1e-12)
end)

test("Unfold extracts NCHW blocks", function()
  local input = torch.arange(16, {dtype = torch.float64})
    :reshape(1, 1, 4, 4)
  local output = nn.Unfold(2)(input)
  assert_shape(output, {1, 4, 9})
  assert_eq(output:get(1, 1, 1), 0)
  assert_eq(output:get(1, 4, 9), 15)
end)

test("new loss modules preserve gradients and dtypes", function()
  local input = torch.tensor({{0, 1}}, {dtype = torch.float64,
    requires_grad = true})
  nn.MultiMarginLoss()(input, torch.tensor({1}, {dtype = torch.int64}))
    :backward()
  assert_shape(input:grad(), {1, 2})

  local block = torch.tensor({{0}}, {dtype = torch.float64,
    requires_grad = true})
  nn.GaussianNLLLoss()(block, block, torch.ones(1, 1,
    {dtype = torch.float64})):backward()
  assert_shape(block:grad(), {1, 1})
end)

test("new modules validate inputs", function()
  local input = torch.zeros(2, 2)
  assert_error(function() nn.MultiMarginLoss()(input, torch.tensor({0})) end,
    "target")
  assert_error(function()
    nn.MultiLabelMarginLoss()(input, torch.zeros(2))
  end, "2-D")
  assert_error(function() nn.GaussianNLLLoss()(input, input, 0) end,
    "variance")
  assert_error(function()
    nn.TripletMarginWithDistanceLoss(1, 3)(torch.zeros(1, 2),
      torch.zeros(1, 2), torch.zeros(1, 2))
  end, "function")
  assert_error(function() nn.Unfold(2)(torch.zeros(2, 2)) end, "NCHW")
end)
