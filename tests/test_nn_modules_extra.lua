-- Modules: Softmax2d, Bilinear, AdaptiveMaxPool1d, LPPool1d; functional
-- mish/relu6.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("Softmax2d normalizes across channels", function()
  local input = torch.tensor({1, 1, 1, 1, 0, 0, 0, 0},
    {dtype = torch.float64}):reshape(1, 2, 2, 2)
  local output = nn.Softmax2d()(input)
  assert_shape(output, {1, 2, 2, 2})
  local sums = output:sum(2)
  assert_true(sums:allclose(torch.ones(1, 1, 2, 2,
    {dtype = torch.float64}), 1e-12, 1e-12))
  assert_near(output:get(1, 1, 1, 1), 0.7310585786300049, 1e-6)
end)

test("Bilinear evaluates the configured form", function()
  local layer = nn.Bilinear(2, 2, 1)
  torch.no_grad(function()
    layer.weight:copy_(torch.tensor({{{1, 2}, {3, 4}}}))
    layer.bias:fill_(3)
  end)
  local output = layer(torch.tensor({{1, 0}}), torch.tensor({{0, 1}}))
  assert_shape(output, {1, 1})
  assert_near(output:get(1, 1), 5, 1e-6)
  assert_true(layer.weight:requires_grad())
end)

test("AdaptiveMaxPool1d uses adaptive bins", function()
  local input = torch.tensor({1, 3, 2, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  assert_eq(nn.AdaptiveMaxPool1d(2)(input):totable(), {{{3, 4}}})
  assert_shape(nn.AdaptiveMaxPool1d(3)(input), {1, 1, 3})
end)

test("LPPool1d computes Lp norms", function()
  local input = torch.tensor({1, 2, 3, 4},
    {dtype = torch.float64}):reshape(1, 1, 4)
  local output = nn.LPPool1d(2, 2)(input)
  assert_near(output:get(1, 1, 1), math.sqrt(5), 1e-10)
  assert_eq(output:get(1, 1, 2), 5)
  assert_near(nn.LPPool1d(1, 2)(input):get(1, 1, 1), 3, 1e-10)
end)

test("F.mish and F.relu6 match the modules", function()
  local values = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  assert_eq(F.mish(values):totable(), nn.Mish()(values):totable())
  assert_eq(F.relu6(values):totable(), {0, 0, 1})
  local in_place = torch.tensor({-1, 7}, {dtype = torch.float64})
  assert_true(F.relu6(in_place, true) == in_place)
  assert_eq(in_place:totable(), {0, 6})
end)

test("new modules preserve float16 and expose formats", function()
  local half = torch.tensor({1, 1, 0, 0}, {dtype = torch.float16}):reshape(1, 2, 1, 2)
  assert_eq(nn.Softmax2d()(half):dtype(), "float16")
  local sequence = torch.ones(1, 1, 4, {dtype = torch.float16})
  assert_eq(nn.AdaptiveMaxPool1d(2)(sequence):dtype(), "float16")
  assert_eq(nn.LPPool1d(2, 2)(sequence):dtype(), "float16")
  assert_true(tostring(nn.Bilinear(3, 4, 5)):find("Bilinear", 1, true) ~= nil)
end)

test("new modules validate dimensions and parameters", function()
  assert_error(function() nn.Softmax2d()(torch.zeros(2, 2)) end, "CHW")
  assert_error(function() nn.AdaptiveMaxPool1d(0) end, "positive")
  assert_error(function() nn.LPPool1d(0, 2) end, "positive")
  assert_error(function() nn.LPPool1d(2, 2)(torch.zeros(2, 2)) end, "NCL")
end)
