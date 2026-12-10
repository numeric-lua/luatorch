-- Module extras: register_module, _apply, extra state, to_empty.

local torch = require("torch")
local nn = require("torch.nn")

test("register_module is an add_module alias", function()
  local model = nn.Sequential({ nn.ReLU() })
  local child = nn.ReLU()
  assert_true(model:register_module("extra", child) == model)
  assert_true(model:get_submodule("extra") == child)
end)

test("_apply visits children before the parent", function()
  local model = nn.Sequential({ nn.ReLU(), nn.ReLU() })
  local order = {}
  model:_apply(function(module)
    order[#order + 1] = module
  end)
  assert_eq(#order, 3)
  assert_true(order[3] == model)
  assert_true(order[1] ~= model)
  assert_true(order[2] ~= model)
end)

test("extra state round-trips", function()
  local model = nn.Linear(2, 3)
  assert_eq(model:get_extra_state(), nil)
  local state = { version = 2 }
  assert_true(model:set_extra_state(state) == model)
  assert_true(model:get_extra_state() == state)
end)

test("to_empty is a CPU no-op", function()
  local model = nn.Linear(2, 3)
  assert_true(model:to_empty() == model)
  assert_true(model:to_empty("cpu") == model)
end)

test("_apply can mutate parameters", function()
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU() })
  model:_apply(function(module)
    if module.weight ~= nil then
      torch.no_grad(function() module.weight:fill_(1) end)
    end
  end)
  assert_true(model:get_submodule("1").weight:eq(1):all():item())
end)

test("module extras preserve structure", function()
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU() })
  model:register_module("tail", nn.Linear(2, 1))
  assert_eq(#model:children(), 3)
  assert_eq(#model:parameters(), 4)
end)

test("module extras validate arguments", function()
  local model = nn.Sequential({ nn.ReLU() })
  assert_error(function() model:_apply(1) end, "function")
  assert_error(function() model:register_module("x", 1) end, "Module")
  assert_error(function() model:to_empty("cuda") end, "CPU")
end)
