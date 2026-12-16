-- load_state_dict assign option.

local torch = require("torch")
local nn = require("torch.nn")

test("load_state_dict defaults to copying into existing tensors", function()
  local model = nn.Linear(2, 2)
  local weight = model.weight
  local state = model:state_dict()
  model:load_state_dict(state)
  assert_true(model.weight == weight)
end)

test("assign=true replaces parameter tensors", function()
  local model = nn.Linear(2, 2)
  local original = model.weight
  local state = model:state_dict()
  model:load_state_dict(state, true, true)
  assert_true(model.weight ~= original)
  assert_true(model.weight == model._parameters.weight)
  assert_true(model.weight:allclose(state.weight))
end)

test("assign=true replaces buffer tensors", function()
  local model = nn.BatchNorm1d(2)
  local original = model.running_mean
  local state = model:state_dict()
  model:load_state_dict(state, true, true)
  assert_true(model.running_mean ~= original)
  assert_true(model.running_mean == model._buffers.running_mean)
end)

test("assign=true updates child module tensors with dotted names", function()
  local model = nn.Sequential({ nn.Linear(2, 2) })
  local child = model:get_submodule("1")
  local original = child.weight
  model:load_state_dict(model:state_dict(), true, true)
  assert_true(child.weight ~= original)
  assert_true(model:get_parameter("1.weight") == child.weight)
end)

test("assign=true still validates sizes", function()
  local model = nn.Linear(2, 2)
  local bad = { weight = torch.ones(3, 3), bias = torch.ones(2) }
  assert_error(function() model:load_state_dict(bad, true, true) end,
    "size mismatch")
end)

test("assign=true respects strict=false for missing keys", function()
  local model = nn.Linear(2, 2)
  local state = { weight = torch.ones(2, 2) }
  model:load_state_dict(state, false, true)
  assert_true(model.weight == state.weight)
end)

test("load_state_dict validates assign type", function()
  local model = nn.Linear(2, 2)
  assert_error(function()
    model:load_state_dict(model:state_dict(), true, "yes")
  end, "boolean")
end)
