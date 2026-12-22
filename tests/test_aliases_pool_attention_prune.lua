-- lp_pool3d/scaled attention/upsample aliases, random_structured, cached.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")
local prune = nn.utils.prune

test("torch.lp_pool3d pools volumes", function()
  local input = torch.ones(1, 1, 4, 4, 4, { dtype = torch.float64 })
  assert_shape(torch.lp_pool3d(input, 2, 2, 2), {1, 1, 2, 2, 2})
end)

test("torch.scaled_dot_product_attention computes attention", function()
  local q = torch.ones(1, 2, 2, { dtype = torch.float64 })
  local k = torch.ones(1, 2, 2, { dtype = torch.float64 })
  local v = torch.ones(1, 2, 2, { dtype = torch.float64 })
  local output = torch.scaled_dot_product_attention(q, k, v)
  assert_shape(output, {1, 2, 2})
  assert_eq(output:dtype(), "float64")
end)

test("torch.upsample resizes spatially", function()
  local input = torch.ones(1, 1, 2, 2, { dtype = torch.float64 })
  local output = torch.upsample(input, {4, 4}, nil, "nearest")
  assert_shape(output, {1, 1, 4, 4})
end)

test("prune.random_structured prunes along a dimension", function()
  local module = nn.Linear(4, 4)
  prune.random_structured(module, "weight", 0.5, 1)
  local mask = module._prune_state.weight.mask
  local pruned_rows = 0
  for row = 1, 4 do
    if mask:select(1, row):sum():item() == 0 then
      pruned_rows = pruned_rows + 1
    end
  end
  assert_eq(pruned_rows, 2)
  assert_true(prune.is_pruned(module, "weight"))
  prune.remove(module, "weight")
  assert_eq(prune.is_pruned(module, "weight"), false)
end)

test("prune.random_structured validates dimension", function()
  local module = nn.Linear(4, 4)
  assert_error(function()
    nn.utils.prune.random_structured(module, "weight", 0.5, 5)
  end, "out of range")
end)

test("parametrize.cached invokes callback", function()
  local called = false
  local result = nn.utils.parametrize.cached(function()
    called = true
    return 42
  end)
  assert_eq(called, true)
  assert_eq(result, 42)
end)

test("parametrize.cached validates callback", function()
  assert_error(function() nn.utils.parametrize.cached(1) end, "function")
end)
