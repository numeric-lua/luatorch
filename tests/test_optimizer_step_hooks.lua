-- Optimizer step pre/post hooks.

local torch = require("torch")
local Optimizer = require("torch.optim.optimizer")
local optim = require("torch.optim")

test("step pre hook observes every step", function()
  local count = 0
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  local handle = optimizer:register_step_pre_hook(function(opt, args, kwargs)
    count = count + 1
    assert_true(opt == optimizer)
    assert_eq(type(args), "table")
    assert_eq(type(kwargs), "table")
  end)
  optimizer:step()
  optimizer:step()
  handle:remove()
  optimizer:step()
  assert_eq(count, 2)
end)

test("step pre hook can replace step arguments", function()
  local Custom = setmetatable({}, { __index = Optimizer })
  Custom.__index = Custom
  function Custom.new()
    return setmetatable(
      Optimizer.new({ torch.ones(1, { requires_grad = true }) }), Custom)
  end
  function Custom:step(value) return value * 2 end
  local optimizer = Custom.new()
  local handle = optimizer:register_step_pre_hook(function()
    return { 10 }
  end)
  assert_eq(optimizer:step(3), 20)
  handle:remove()
  assert_eq(optimizer:step(3), 6)
end)

test("step post hook runs after step", function()
  local events = {}
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  optimizer:register_step_pre_hook(function() events[#events + 1] = "pre" end)
  optimizer:register_step_post_hook(function() events[#events + 1] = "post" end)
  optimizer:step()
  assert_eq(#events, 2)
  assert_eq(events[1], "pre")
  assert_eq(events[2], "post")
end)

test("step hook handles remove idempotently", function()
  local count = 0
  local optimizer = optim.Adam({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.01 })
  local handle = optimizer:register_step_post_hook(function() count = count + 1 end)
  handle:remove()
  handle:remove()
  optimizer:step()
  assert_eq(count, 0)
end)

test("step hooks apply to optimizers with hyperparameters", function()
  local count = 0
  local optimizer = optim.AdamW({ torch.ones(2, { requires_grad = true }) },
    { lr = 0.01 })
  local handle = optimizer:register_step_pre_hook(function()
    count = count + 1
  end)
  optimizer:step()
  optimizer:step()
  handle:remove()
  assert_eq(count, 2)
end)

test("step hooks preserve optimizer return value", function()
  local parameter = torch.ones(1, { requires_grad = true })
  local optimizer = optim.SGD({ parameter }, { lr = 0.1 })
  local handle = optimizer:register_step_pre_hook(function() end)
  assert_true(optimizer:step() == optimizer)
  handle:remove()
end)

test("step hooks validate callbacks", function()
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  assert_error(function()
    optimizer:register_step_pre_hook(1)
  end, "function")
  assert_error(function()
    optimizer:register_step_post_hook(nil)
  end, "function")
end)
