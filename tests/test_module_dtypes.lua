-- Module dtype conversion helpers: double, half, float, type, cpu.

local torch = require("torch")
local nn = require("torch.nn")

test("double converts parameters and buffers", function()
  local model = nn.Sequential({ nn.Linear(2, 3),
    nn.BatchNorm1d(3) })
  assert_true(model:double() == model)
  for _, parameter in ipairs(model:parameters()) do
    assert_eq(parameter:dtype(), "float64")
  end
  for _, buffer in ipairs(model:buffers()) do
    assert_eq(buffer:dtype(), "float64")
  end
end)

test("half converts parameters", function()
  local model = nn.Linear(2, 3)
  assert_true(model:half() == model)
  assert_eq(model.weight:dtype(), "float16")
  assert_eq(model.bias:dtype(), "float16")
end)

test("float converts back to float32", function()
  local model = nn.Linear(2, 3)
  model:double()
  assert_true(model:float() == model)
  assert_eq(model.weight:dtype(), "float32")
  assert_eq(model.bias:dtype(), "float32")
end)

test("type is a general dtype alias", function()
  local model = nn.Linear(2, 3)
  assert_true(model:type("float64") == model)
  assert_eq(model.weight:dtype(), "float64")
end)

test("cpu is a no-op on the CPU backend", function()
  local model = nn.Linear(2, 3)
  assert_true(model:cpu() == model)
  assert_eq(model.weight:dtype(), "float32")
end)

test("conversions recurse into children", function()
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU(),
    nn.Linear(2, 1) })
  model:double()
  assert_eq(model:get_submodule("1").weight:dtype(), "float64")
  assert_eq(model:get_submodule("3").bias:dtype(), "float64")
end)

test("conversions validate dtype names", function()
  local model = nn.Linear(2, 2)
  assert_error(function() model:type("not-a-dtype") end, "dtype")
end)
