-- Global full backward hooks.

local torch = require("torch")
local nn = require("torch.nn")

test("global full backward hook observes gradients", function()
  local events = {}
  local handle = nn.register_module_full_backward_hook(function(module,
    grad_input, grad_output)
    events[#events + 1] = { module = module, input = grad_input,
      output = grad_output }
  end)
  local module = nn.Linear(2, 2)
  module(torch.ones(1, 2)):sum():backward()
  handle:remove()
  assert_true(#events > 0)
  assert_true(torch.is_tensor(events[#events].output))
end)

test("global full backward pre hook observes grad_output", function()
  local seen = false
  local handle = nn.register_module_full_backward_pre_hook(function(module,
    grad_output)
    seen = torch.is_tensor(grad_output)
  end)
  local module = nn.Module.new()
  function module:forward(x) return x:mul(2) end
  local input = torch.tensor({1}, { dtype = torch.float64,
    requires_grad = true })
  module(input):sum():backward()
  handle:remove()
  assert_eq(seen, true)
  assert_near(input:grad():get(1), 2, 1e-9)
end)

test("global backward hook handles remove idempotently", function()
  local count = 0
  local handle = nn.register_module_full_backward_hook(function() count = count + 1 end)
  handle:remove()
  handle:remove()
  nn.Linear(2, 2)(torch.ones(1, 2)):sum():backward()
  assert_eq(count, 0)
end)

test("global backward hooks run for nested modules", function()
  local count = 0
  local handle = nn.register_module_full_backward_hook(function()
    count = count + 1
  end)
  local model = nn.Sequential({ nn.Linear(2, 2), nn.ReLU() })
  model(torch.ones(1, 2)):sum():backward()
  handle:remove()
  assert_eq(count, 3)
end)

test("global and local backward hooks compose", function()
  local events = {}
  local module = nn.Linear(2, 2)
  local local_handle = module:register_full_backward_hook(function()
    events[#events + 1] = "local"
  end)
  local global_handle = nn.register_module_full_backward_hook(function()
    events[#events + 1] = "global"
  end)
  module(torch.ones(1, 2)):sum():backward()
  global_handle:remove()
  local_handle:remove()
  assert_eq(#events, 2)
  assert_eq(events[1], "local")
  assert_eq(events[2], "global")
end)

test("global backward hooks require gradients", function()
  local count = 0
  local handle = nn.register_module_full_backward_hook(function()
    count = count + 1
  end)
  torch.no_grad(function()
    nn.Linear(2, 2)(torch.ones(1, 2))
  end)
  handle:remove()
  assert_eq(count, 0)
end)

test("global backward hooks validate callbacks", function()
  assert_error(function()
    nn.register_module_full_backward_hook(1)
  end, "function")
  assert_error(function()
    nn.register_module_full_backward_pre_hook(nil)
  end, "function")
end)
