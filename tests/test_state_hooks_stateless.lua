-- state_dict hooks and stateless functional calls.

local torch = require("torch")
local nn = require("torch.nn")

test("state_dict pre hooks run before collection", function()
  local model = nn.Linear(2, 2)
  local seen = 0
  local handle = model:register_state_dict_pre_hook(function(module)
    assert_true(module == model)
    seen = seen + 1
  end)
  model:state_dict()
  assert_eq(seen, 1)
  handle:remove()
  model:state_dict()
  assert_eq(seen, 1)
end)

test("state_dict post hooks receive the result", function()
  local model = nn.Linear(2, 2)
  local keys = nil
  model:register_state_dict_post_hook(function(_, result)
    keys = result
  end)
  local state = model:state_dict()
  assert_true(keys == state)
  assert_true(keys["weight"] ~= nil)
end)

test("load_state_dict hooks surround the load", function()
  local model = nn.Linear(2, 2)
  local events = {}
  model:register_load_state_dict_pre_hook(function(_, source)
    events[#events + 1] = "pre"
    assert_true(source ~= nil)
  end)
  model:register_load_state_dict_post_hook(function()
    events[#events + 1] = "post"
  end)
  local state = model:state_dict()
  model:load_state_dict(state)
  assert_eq(events[1], "pre")
  assert_eq(events[2], "post")
end)

test("hook removal is idempotent", function()
  local model = nn.Linear(2, 2)
  local count = 0
  local handle = model:register_state_dict_pre_hook(function() count = count + 1 end)
  handle:remove()
  handle:remove()
  model:state_dict()
  assert_eq(count, 0)
end)

test("stateless functional_call swaps parameters", function()
  local model = nn.Linear(2, 2)
  local original = model.weight:clone()
  local weight = torch.ones(2, 2)
  local bias = torch.zeros(2)
  local output = nn.utils.stateless.functional_call(model,
    { weight = weight, bias = bias }, nil, torch.ones(1, 2))
  assert_eq(output:totable(), {{2, 2}})
  assert_true(model.weight:allclose(original))
end)

test("stateless functional_call resolves dotted paths", function()
  local inner = nn.Linear(2, 2)
  local model = nn.Sequential({ inner })
  local weight = torch.ones(2, 2)
  local bias = torch.zeros(2)
  local output = nn.utils.stateless.functional_call(model,
    { ["1.weight"] = weight, ["1.bias"] = bias }, nil, torch.ones(1, 2))
  assert_eq(output:totable(), {{2, 2}})
  assert_true(inner.weight ~= weight)
end)

test("state hooks and functional_call validate inputs", function()
  local model = nn.Linear(2, 2)
  assert_error(function() model:register_state_dict_pre_hook(1) end,
    "function")
  assert_error(function()
    nn.utils.stateless.functional_call(nil, {}, nil)
  end, "module")
end)
