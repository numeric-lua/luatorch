-- Optimizer state_dict/load_state_dict hooks.

local torch = require("torch")
local optim = require("torch.optim")

test("state_dict pre hook runs before serialization", function()
  local count = 0
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  local handle = optimizer:register_state_dict_pre_hook(function(opt)
    count = count + 1
    assert_true(opt == optimizer)
  end)
  optimizer:state_dict()
  handle:remove()
  optimizer:state_dict()
  assert_eq(count, 1)
end)

test("state_dict post hook can replace the dictionary", function()
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  local handle = optimizer:register_state_dict_post_hook(function(opt, state)
    state.extra = true
    return state
  end)
  local state = optimizer:state_dict()
  handle:remove()
  assert_eq(state.extra, true)
end)

test("load_state_dict pre hook can replace the dictionary", function()
  local source = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.5 })
  local saved = source:state_dict()
  local target = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  local count = 0
  local handle = target:register_load_state_dict_pre_hook(
    function(opt, state)
      count = count + 1
      state.param_groups[1].lr = 0.25
      return state
    end)
  target:load_state_dict(saved)
  handle:remove()
  assert_eq(count, 1)
  assert_near(target.param_groups[1].lr, 0.25, 1e-12)
end)

test("load_state_dict post hook runs after restoration", function()
  local source = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.5 })
  local saved = source:state_dict()
  local target = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  local restored_lr = nil
  local handle = target:register_load_state_dict_post_hook(function(opt)
    restored_lr = opt.param_groups[1].lr
  end)
  target:load_state_dict(saved)
  handle:remove()
  assert_near(restored_lr, 0.5, 1e-12)
end)

test("state/load hooks handles remove idempotently", function()
  local count = 0
  local optimizer = optim.Adam({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.01 })
  local handle = optimizer:register_load_state_dict_post_hook(function()
    count = count + 1
  end)
  handle:remove()
  handle:remove()
  optimizer:load_state_dict(optimizer:state_dict())
  assert_eq(count, 0)
end)

test("state hooks honor prepend ordering", function()
  local events = {}
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  optimizer:register_state_dict_pre_hook(function() events[#events + 1] = "a" end)
  optimizer:register_state_dict_pre_hook(function() events[#events + 1] = "b" end,
    true)
  optimizer:state_dict()
  assert_eq(table.concat(events, ","), "b,a")
end)

test("state hooks validate callbacks and prepend flag", function()
  local optimizer = optim.SGD({ torch.ones(1, { requires_grad = true }) },
    { lr = 0.1 })
  assert_error(function()
    optimizer:register_state_dict_pre_hook(1)
  end, "function")
  assert_error(function()
    optimizer:register_load_state_dict_pre_hook(function() end, "yes")
  end, "boolean")
end)
