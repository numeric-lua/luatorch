-- NAdam, parametrizations, and uninitialized placeholders.

local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

test("NAdam minimizes a quadratic", function()
  local parameter = torch.tensor({5, -3}, {requires_grad = true})
  local optimizer = optim.NAdam({ parameter }, { lr = 0.1 })
  for _ = 1, 300 do
    optimizer:zero_grad()
    parameter:pow(2):sum():backward()
    optimizer:step()
  end
  assert_true(parameter:abs():max():item() < 1e-4)
end)

test("NAdam applies weight decay", function()
  local parameter = torch.tensor({1, 2}, {requires_grad = true})
  local optimizer = optim.NAdam({ parameter }, { lr = 0.1,
    weight_decay = 0.5 })
  parameter:mul(0):sum():backward()
  optimizer:step()
  assert_true(parameter:get(1) < 1)
end)

test("parametrization replaces and restores parameters", function()
  local model = nn.Linear(2, 2)
  local original = model.weight
  nn.utils.parametrize.register_parametrization(model, "weight",
    function(weight) return weight:mul(2) end)
  assert_true(nn.utils.parametrize.is_parametrized(model, "weight"))
  assert_true(model.weight ~= original)
  assert_true(model.weight:allclose(original:mul(2)))
  nn.utils.parametrize.remove_parametrizations(model, "weight")
  assert_true(model.weight == original)
  assert_eq(nn.utils.parametrize.is_parametrized(model), false)
end)

test("parametrization works through a module", function()
  local model = nn.Linear(2, 2)
  nn.utils.parametrize.register_parametrization(model, "bias",
    function(input) return input:neg() end)
  assert_true(model.bias:allclose(model._parametrizations.bias.original:neg()))
end)

test("parametrization reports state", function()
  local model = nn.Linear(2, 2)
  assert_eq(nn.utils.parametrize.is_parametrized(model), false)
  nn.utils.parametrize.register_parametrization(model, "weight",
    function(weight) return weight end)
  assert_eq(nn.utils.parametrize.is_parametrized(model), true)
  assert_eq(nn.utils.parametrize.is_parametrized(model, "bias"), false)
end)

test("uninitialized placeholders materialize tensors", function()
  local parameter = nn.UninitializedParameter()
  assert_true(parameter.uninitialized)
  local value = parameter:materialize({2, 3}, {dtype = torch.float64})
  assert_shape(value, {2, 3})
  assert_true(value:requires_grad())
  local buffer = nn.UninitializedBuffer()
  assert_shape(buffer:materialize({4}), {4})
end)

test("parametrization validates its arguments", function()
  local model = nn.Linear(2, 2)
  assert_error(function()
    nn.utils.parametrize.register_parametrization(model, "missing",
      function(weight) return weight end)
  end, "no parameter")
  assert_error(function()
    nn.utils.parametrize.remove_parametrizations(model, "weight")
  end, "not parametrized")
end)
