-- nn.utils.parametrizations wrappers and orthogonal parametrization.

local torch = require("torch")
local nn = require("torch.nn")

test("parametrizations namespace exposes wrappers", function()
  local p = nn.utils.parametrizations
  assert_true(type(p.weight_norm) == "function")
  assert_true(type(p.spectral_norm) == "function")
  assert_true(type(p.orthogonal) == "function")
end)

test("parametrizations.weight_norm applies and forwards", function()
  local model = nn.Linear(2, 2)
  assert_true(nn.utils.parametrizations.weight_norm(model) == model)
  assert_shape(model(torch.ones(1, 2)), {1, 2})
  nn.utils.remove_weight_norm(model)
end)

test("parametrizations.spectral_norm applies and forwards", function()
  local model = nn.Linear(2, 2)
  assert_true(nn.utils.parametrizations.spectral_norm(model) == model)
  assert_shape(model(torch.ones(1, 2)), {1, 2})
  nn.utils.remove_spectral_norm(model)
end)

test("orthogonal produces a square orthogonal matrix", function()
  local model = nn.Linear(2, 2)
  nn.utils.orthogonal(model)
  local gram = model.weight:t():mm(model.weight)
  assert_true(gram:allclose(torch.eye(2), 1e-6, 1e-6))
end)

test("orthogonal handles tall rectangular weights", function()
  local model = nn.Linear(2, 3)
  nn.utils.parametrizations.orthogonal(model)
  local gram = model.weight:t():mm(model.weight)
  assert_true(gram:allclose(torch.eye(2), 1e-6, 1e-6))
  assert_shape(model.weight, {3, 2})
end)

test("remove_orthogonal restores the original parameter", function()
  local model = nn.Linear(2, 2)
  local original = model.weight
  nn.utils.orthogonal(model)
  assert_true(model.weight ~= original)
  assert_true(nn.utils.parametrize.is_parametrized(model))
  nn.utils.remove_orthogonal(model)
  assert_true(model.weight == original)
  assert_eq(nn.utils.parametrize.is_parametrized(model), false)
end)

test("orthogonal validates its inputs", function()
  local model = nn.Linear(2, 2)
  assert_error(function() nn.utils.orthogonal(model, "missing") end,
    "no parameter")
  assert_error(function() nn.utils.orthogonal(nil) end, "Module")
end)
