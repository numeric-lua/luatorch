-- Global module forward pre/post hooks.

local torch = require("torch")
local nn = require("torch.nn")

test("global forward pre hook can modify inputs", function()
  local handle = nn.register_module_forward_pre_hook(function(module, input)
    return input:mul(2)
  end)
  local module = nn.Linear(2, 2)
  module.weight = torch.zeros(2, 2)
  module.bias = torch.zeros(2)
  local output = module(torch.ones(1, 2))
  handle:remove()
  assert_eq(output:totable(), {{0, 0}})
end)

test("global forward hook observes outputs", function()
  local seen = {}
  local handle = nn.register_module_forward_hook(function(module, input,
    output)
    seen[#seen + 1] = { module = module, output = output }
  end)
  local module = nn.Linear(2, 2)
  module(torch.ones(1, 2))
  handle:remove()
  assert_eq(#seen, 1)
  assert_true(seen[1].module == module)
  assert_shape(seen[1].output, {1, 2})
end)

test("global hook handle removal is idempotent", function()
  local count = 0
  local handle = nn.register_module_forward_pre_hook(function()
    count = count + 1
  end)
  handle:remove()
  handle:remove()
  nn.Linear(2, 2)(torch.ones(1, 2))
  assert_eq(count, 0)
end)

test("global hooks run for nested modules", function()
  local count = 0
  local handle = nn.register_module_forward_hook(function()
    count = count + 1
  end)
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU() })
  model(torch.ones(1, 2))
  handle:remove()
  assert_eq(count, 3)
end)

test("global and local hooks compose", function()
  local events = {}
  local module = nn.Linear(2, 2)
  local local_handle = module:register_forward_hook(function()
    events[#events + 1] = "local"
  end)
  local global_handle = nn.register_module_forward_hook(function()
    events[#events + 1] = "global"
  end)
  module(torch.ones(1, 2))
  global_handle:remove()
  local_handle:remove()
  assert_eq(#events, 2)
  assert_eq(events[1], "local")
  assert_eq(events[2], "global")
end)

test("global pre hook can replace multiple arguments", function()
  local handle = nn.register_module_forward_pre_hook(function()
    return torch.ones(2), torch.ones(2)
  end)
  local module = nn.Module.new()
  function module:forward(a, b) return a:add(b) end
  local output = module(torch.zeros(2), torch.zeros(2))
  handle:remove()
  assert_eq(output:totable(), {2, 2})
end)

test("global hooks validate callbacks", function()
  assert_error(function()
    nn.register_module_forward_pre_hook(1)
  end, "function")
  assert_error(function()
    nn.register_module_forward_hook(nil)
  end, "function")
end)
