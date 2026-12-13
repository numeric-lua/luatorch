-- Bilinear functional and shrink modules.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("F.bilinear evaluates the bilinear form", function()
  local first = torch.ones(1, 2, {dtype = torch.float64})
  local second = torch.ones(1, 2, {dtype = torch.float64})
  local weight = torch.ones(2, 2, 2, {dtype = torch.float64})
  local output = F.bilinear(first, second, weight)
  assert_eq(output:totable(), {{4, 4}})
end)

test("Hardshrink module", function()
  local input = torch.tensor({-2, -0.2, 0.3, 2}, {dtype = torch.float64})
  local output = nn.Hardshrink(0.5)(input)
  assert_eq(output:totable(), {-2, 0, 0, 2})
end)

test("Softshrink module", function()
  local input = torch.tensor({-2, -0.2, 0.3, 2}, {dtype = torch.float64})
  local output = nn.Softshrink(0.5)(input)
  assert_eq(output:totable(), {-1.5, 0, 0, 1.5})
end)

test("Tanhshrink module", function()
  local input = torch.tensor({0, 1}, {dtype = torch.float64})
  local output = nn.Tanhshrink()(input)
  assert_near(output:get(1), 0, 1e-12)
  assert_near(output:get(2), 1 - math.tanh(1), 1e-12)
end)

test("parametrize.reparametrize recomputes values", function()
  local model = nn.Linear(2, 2)
  local scale = 1
  nn.utils.parametrize.register_parametrization(model, "weight",
    function(weight) return weight:mul(scale) end)
  local first = model.weight
  scale = 2
  assert_true(nn.utils.parametrize.reparametrize(model) == model)
  assert_true(model.weight ~= first)
  assert_true(model.weight:allclose(
    model._parametrizations.weight.original:mul(2)))
end)

test("shrink modules preserve dtypes", function()
  local input = torch.tensor({2, -2}, {dtype = torch.float16})
  assert_eq(nn.Hardshrink()(input):dtype(), "float16")
  assert_eq(nn.Softshrink()(input):dtype(), "float16")
  assert_eq(nn.Tanhshrink()(input):dtype(), "float16")
end)

test("bilinear validates its inputs", function()
  assert_error(function()
    F.bilinear(torch.ones(2), torch.ones(2), torch.ones(2))
  end, "bilinear")
end)
