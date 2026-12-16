-- state_dict destination, prefix, and keep_vars options.

local torch = require("torch")
local nn = require("torch.nn")

test("state_dict fills an existing destination table", function()
  local model = nn.Linear(2, 2)
  local destination = { marker = true }
  local result = model:state_dict(destination)
  assert_true(result == destination)
  assert_eq(result.marker, true)
  assert_true(result.weight ~= nil)
  assert_true(result.bias ~= nil)
end)

test("state_dict applies a root prefix", function()
  local model = nn.Linear(2, 2)
  local state = model:state_dict(nil, "model.")
  assert_true(state["model.weight"] ~= nil)
  assert_true(state["model.bias"] ~= nil)
  assert_true(state.weight == nil)
end)

test("state_dict keep_vars returns the original tensors", function()
  local model = nn.Linear(2, 2)
  local state = model:state_dict(nil, nil, true)
  assert_true(state.weight == model.weight)
  assert_true(state.bias == model.bias)
end)

test("state_dict recurses with prefix and destination", function()
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU() })
  local state = model:state_dict({}, "net.")
  assert_true(state["net.1.weight"] ~= nil)
  assert_true(state["net.1.bias"] ~= nil)
end)

test("state_dict hooks still run with options", function()
  local model = nn.Linear(2, 2)
  local events = {}
  model:register_state_dict_pre_hook(function() events[#events + 1] = "pre" end)
  model:register_state_dict_post_hook(function(_, state)
    events[#events + 1] = "post"
    assert_true(state["root.weight"] ~= nil)
  end)
  model:state_dict(nil, "root.")
  assert_eq(events[1], "pre")
  assert_eq(events[2], "post")
end)

test("state_dict applies prefix to child hooks", function()
  local child = nn.Linear(2, 2)
  local seen = 0
  child:register_state_dict_pre_hook(function() seen = seen + 1 end)
  local model = nn.Sequential({ child })
  model:state_dict()
  assert_eq(seen, 1)
end)

test("state_dict validates destination and prefix", function()
  local model = nn.Linear(2, 2)
  assert_error(function() model:state_dict(1) end, "destination")
  assert_error(function() model:state_dict(nil, 1) end, "prefix")
end)
