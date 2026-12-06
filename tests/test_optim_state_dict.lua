-- Optimizer and LR-scheduler state dictionaries: round-trip and exact resume.

local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

-- A small model whose loss is deterministic in (parameter, sample).
local function expect_error(fn, fragment)
  local ok, message = pcall(fn)
  assert_false(ok, "expected an error containing '" .. fragment .. "'")
  message = tostring(message)
  assert_true(message:find(fragment, 1, true) ~= nil, message)
end

local function model_and_inputs(dtype)
  local model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),
    nn.Linear(4, 1))
  model:to(dtype or torch.float64)
  local inputs = {}
  for row = 1, 3 do
    inputs[row] = torch.tensor({
      { 0.1 * row, -0.2 * row, 0.3 },
      { 0.5, 0.25 * row, -0.1 },
    }):to(dtype or torch.float64)
  end
  return model, inputs
end

local function training_step(model, optimizer, scheduler, input, with_scheduler)
  optimizer:zero_grad()
  local loss = model:forward(input):pow(2):mean()
  loss:backward()
  do optimizer:step() end
  if with_scheduler then scheduler:step() end
  return loss:item(), optimizer.lr
end

local function clone_parameters(model)
  local copy = {}
  for index, parameter in ipairs(model:parameters()) do
    copy[index] = parameter:clone():contiguous()
  end
  return copy
end

local function assert_same_parameters(label, left, right)
  assert_true(#left == #right, label .. ": parameter count")
  for index = 1, #left do
    local a = left[index]:contiguous()
    local b = right[index]:contiguous()
    assert_true(a:equal(b), label .. ": parameter " .. index ..
      " differs (" .. table.concat(a:flatten():totable(), ",") .. " vs " ..
      table.concat(b:flatten():totable(), ",") .. ")")
  end
end

-- Exact resume: N steps, snapshot, then M more steps, recording the losses
-- and the optimizer+param_groups learning rates.  A fresh model is restored
-- from the live model's state_dict, and a fresh optimizer and scheduler load
-- the snapshot; the same M steps must reproduce losses, learning rates and
-- parameters bit for bit.
local function exact_resume(label, make_optimizer, make_scheduler,
    model_dtype, boundary)
  local model, inputs = model_and_inputs(model_dtype)
  local optimizer = make_optimizer(model)
  local scheduler = make_scheduler(optimizer)
  local losses = {}
  for step = 1, 19 do
    losses[step] = training_step(model, optimizer, scheduler,
      inputs[step % #inputs + 1], true)
  end
  local snapshot =
    { optimizer = optimizer:state_dict(), scheduler = scheduler:state_dict() }
  local model_state = model:state_dict()
  local parameter_dtype = (model:parameters()[1]):dtype()

  local resumed_model, resumed_inputs = model_and_inputs(model_dtype)
  resumed_model:load_state_dict(model_state)
  local resumed_optimizer = make_optimizer(resumed_model)
  local resumed_scheduler = make_scheduler(resumed_optimizer)
  resumed_optimizer:load_state_dict(snapshot.optimizer)
  resumed_scheduler:load_state_dict(snapshot.scheduler)
  assert_true(resumed_optimizer.lr == optimizer.lr,
    label .. ": resumed learning rate " .. tostring(resumed_optimizer.lr) ..
    " ~= " .. tostring(optimizer.lr))
  assert_true(resumed_scheduler.last_epoch == scheduler.last_epoch,
    label .. ": resumed epoch " .. resumed_scheduler.last_epoch .. " ~= " ..
    scheduler.last_epoch)
  assert_same_parameters(label, resumed_model:parameters(),
    clone_parameters(model))

  local resumed_losses, continued_lrs, resumed_lrs = {}, {}, {}
  local lr_changed = false
  for step = 20, 19 + boundary do
    local previous_lr = optimizer.lr
    local index = step % #inputs + 1
    losses[step] = training_step(model, optimizer, scheduler, inputs[index],
      true)
    resumed_losses[step] = training_step(resumed_model, resumed_optimizer,
      resumed_scheduler, resumed_inputs[index], true)
    if optimizer.lr ~= previous_lr then lr_changed = true end
    continued_lrs[step] = {}
    resumed_lrs[step] = {}
    for group_index, group in ipairs(optimizer.param_groups) do
      continued_lrs[step][group_index] = group.lr
      resumed_lrs[step][group_index] =
        resumed_optimizer.param_groups[group_index].lr
    end
    assert_true(resumed_scheduler.last_epoch == scheduler.last_epoch,
      label .. ": scheduler epoch " .. tostring(resumed_scheduler.last_epoch)
      .. " ~= " .. tostring(scheduler.last_epoch) .. " at step " .. step)
  end
  if not lr_changed then
    error(label .. ": the continued schedule did not change the learning rate")
  end
  for step = 20, 19 + boundary do
    assert_true(resumed_losses[step] == losses[step], label ..
      ": loss at step " .. step .. " differs (" .. tostring(losses[step]) ..
      " vs " .. tostring(resumed_losses[step]) .. ")")
    assert_near(resumed_lrs[step], continued_lrs[step], 0,
      label .. ": learning rate at step " .. step)
  end
  assert_same_parameters(label, resumed_model:parameters(),
    model:parameters())
  assert_dtype(resumed_model:parameters()[1], parameter_dtype)
end

test("Adam + StepLR resumes bit-exactly across a learning-rate drop", function()
  exact_resume("Adam+StepLR",
    function(model)
      return optim.Adam(model:parameters(), { lr = 0.02, betas = { 0.8, 0.9 } })
    end,
    function(optimizer) return optim.lr_scheduler.StepLR(optimizer, 3, 0.5) end,
    torch.float64, 2) -- epoch 19 -> 20 crosses epoch 21
end)

test("Adam on float32 parameters resumes bit-exactly", function()
  -- StepLR at epoch 19 -> 20 crosses epoch 21 inside the window; a cosine
  -- window would not change the rate quickly enough to prove the schedule.
  exact_resume("Adam32",
    function(model) return optim.Adam(model:parameters(), { lr = 0.01 }) end,
    function(optimizer) return optim.lr_scheduler.StepLR(optimizer, 10, 0.5) end,
    torch.float32, 8)
end)

test("SGD momentum resumes bit-exactly", function()
  exact_resume("SGD",
    function(model)
      return optim.SGD(model:parameters(), { lr = 0.05, momentum = 0.9 })
    end,
    function(optimizer)
      return optim.lr_scheduler.ExponentialLR(optimizer, 0.8)
    end,
    torch.float64, 8)
end)

test("AMSGrad and AdamW resume bit-exactly", function()
  exact_resume("AMSGrad",
    function(model)
      return optim.Adam(model:parameters(), { lr = 0.01, amsgrad = true })
    end,
    function(optimizer) return optim.lr_scheduler.StepLR(optimizer, 5, 0.5) end,
    torch.float64, 6)
  exact_resume("AdamW",
    function(model)
      return optim.AdamW(model:parameters(),
        { lr = 0.01, weight_decay = 0.1, amsgrad = true })
    end,
    function(optimizer) return optim.lr_scheduler.StepLR(optimizer, 2, 0.9) end,
    torch.float64, 6)
end)

test("optimizer state_dict is keyed by 1-based position with grammar keys", function()
  local a = torch.tensor({ 1.0 }, { requires_grad = true })
  local b = torch.tensor({ 2.0 }, { requires_grad = true })
  local c = torch.tensor({ 3.0 }, { requires_grad = true })
  local optimizer = optim.Adam({
    { params = { a } },
    { params = { b, c }, lr = 0.5, weight_decay = 0.25 },
  }, { lr = 0.1 })
  for _ = 1, 3 do
    optimizer:zero_grad()
    do (a:pow(2) + b:pow(2) + c:pow(2)):sum():backward() end
    optimizer:step()
  end
  local state = optimizer:state_dict()
  assert_true(#state.param_groups == 2, "group count")
  assert_true(#state.param_groups[1].params == 1, "group 1 params")
  assert_true(state.param_groups[1].params[1] == 1, "group 1 index")
  assert_true(state.param_groups[2].params[1] == 2, "group 2 first index")
  assert_true(state.param_groups[2].params[2] == 3, "group 2 second index")
  assert_near(state.param_groups[1].lr, 0.1, 0)
  assert_true(state.param_groups[1].weight_decay == nil,
    "group 1 has no weight decay")
  assert_near(state.param_groups[2].lr, 0.5, 0)
  assert_near(state.param_groups[2].weight_decay, 0.25, 0)
  assert_true(state.param_groups[1].params ~= state.param_groups[2].params,
    "group param lists are distinct")
  local count = 0
  for index = 1, 3 do
    local entry = state.state[index]
    assert_true(entry ~= nil, "state for parameter " .. index)
    assert_true(entry.parameter == nil, "parameter handle is not exported")
    assert_true(entry.step == 3, "step counter")
    assert_shape(entry.exp_avg, { 1 })
    assert_shape(entry.exp_avg_sq, { 1 })
    count = count + 1
  end
  assert_true(count == 3, "one state entry per parameter")
  for key in pairs(state.state) do
    assert_true(type(key) == "number", "state keys are numeric")
  end
end)

test("optimizer state_dict entries do not alias live state", function()
  local parameter = torch.tensor({ 1.0, -2.0 }, { requires_grad = true })
  local optimizer = optim.Adam({ parameter }, { lr = 0.1, amsgrad = true })
  for _ = 1, 2 do
    optimizer:zero_grad()
    parameter:pow(2):sum():backward()
    optimizer:step()
  end
  local state = optimizer:state_dict()
  local exp_avg = state.state[1].exp_avg:clone()
  local exp_avg_sq = state.state[1].exp_avg_sq:clone()
  local max_exp_avg_sq = state.state[1].max_exp_avg_sq:clone()
  local saved_tensor = state.state[1].exp_avg
  local saved_step = state.state[1].step
  local saved_lr = state.param_groups[1].lr

  -- Mutate the live optimizer after taking the snapshot.
  for _ = 1, 3 do
    optimizer:zero_grad()
    parameter:pow(2):sum():backward()
    optimizer:step()
  end
  optimizer.param_groups[1].lr = 0.001
  local live = optimizer:state_for(parameter)
  live.exp_avg:fill_(7)
  live.exp_avg_sq:fill_(7)
  live.max_exp_avg_sq:fill_(7)
  live.step = 99
  live.extra = torch.ones(2)
  optimizer.state = {}

  assert_true(state.state[1].exp_avg == saved_tensor,
    "snapshot tensor identity is stable")
  assert_true(state.state[1].exp_avg:equal(exp_avg), "exp_avg unchanged")
  assert_true(state.state[1].exp_avg_sq:equal(exp_avg_sq),
    "exp_avg_sq unchanged")
  assert_true(state.state[1].max_exp_avg_sq:equal(max_exp_avg_sq),
    "max_exp_avg_sq unchanged")
  assert_true(state.state[1].step == saved_step, "step unchanged")
  assert_true(state.state[1].extra == nil, "new state keys are not leaked")
  assert_near(state.param_groups[1].lr, saved_lr, 0)

  -- And writing into the snapshot must not reach the optimizer.
  local fresh = torch.tensor({ 1.0, -2.0 }, { requires_grad = true })
  local restored = optim.Adam({ fresh }, { lr = 0.1, amsgrad = true })
  restored:load_state_dict(state)
  restored.state[fresh].exp_avg:fill_(3)
  assert_true(state.state[1].exp_avg:equal(exp_avg),
    "restored optimizer aliases the state dict")
end)

test("optimizer load_state_dict rebuilds identity-keyed state", function()
  local function run(optimizer, parameter)
    for _ = 1, 4 do
      optimizer:zero_grad()
      parameter:pow(2):sum():backward()
      optimizer:step()
    end
  end
  local original = torch.tensor({ 1.0, 2.0 }, { requires_grad = true })
  local optimizers = {
    function(p) return optim.SGD({ p }, { lr = 0.1, momentum = 0.9 }) end,
    function(p) return optim.Adam({ p }, { lr = 0.1 }) end,
    function(p) return optim.Adam({ p }, { lr = 0.1, amsgrad = true }) end,
    function(p) return optim.AdamW({ p }, { lr = 0.1, weight_decay = 0.1 }) end,
    function(p)
      return optim.RMSprop({ p }, { lr = 0.1, momentum = 0.5, centered = true })
    end,
    function(p) return optim.Adagrad({ p }, { lr = 0.1 }) end,
  }
  for index = 1, #optimizers do
    local first = optimizers[index](original)
    run(first, original)
    local state = first:state_dict()
    first:load_state_dict(state)
    assert_true(first.state[original] ~= nil,
      "optimizer " .. index .. " state keyed back by identity")
    assert_true(#first.params == 1)

    -- Two fresh optimizers on copies of the trained parameter: the control
    -- loads the original's current state, the resumed one loads the snapshot.
    -- All three then follow the same updates.
    local control_value = original:detach():clone():requires_grad_(true)
    local control = optimizers[index](control_value)
    control:load_state_dict(first:state_dict())
    local copy = original:detach():clone():requires_grad_(true)
    local resumed = optimizers[index](copy)
    resumed:load_state_dict(state)
    for parameter in pairs(resumed.state) do
      assert_true(parameter == copy, "restored state is keyed by the new tensor")
    end
    assert_same_parameters("optimizer " .. index, { control_value }, { copy })

    -- The restored state is keyed by the new parameter, not the old one.
    local entry = resumed.state[copy]
    assert_true(resumed.state[original] == nil,
      "optimizer " .. index .. " state is not keyed by the old parameter")
    for key, value in pairs(state.state[1]) do
      if torch.is_tensor(value) then
        assert_true(entry[key]:equal(value), "optimizer " .. index ..
          " state '" .. tostring(key) .. "' restored")
      else
        assert_true(entry[key] == value, "optimizer " .. index ..
          " state '" .. tostring(key) .. "' restored")
      end
    end
    run(first, original)
    run(control, control_value)
    run(resumed, copy)
    assert_same_parameters("optimizer " .. index, { original }, { copy })
  end
end)

test("optimizer load_state_dict restores group options", function()
  local parameter = torch.tensor({ 1.0 }, { requires_grad = true })
  local optimizer = optim.SGD({ parameter }, { lr = 0.3, momentum = 0.5 })
  local state = optimizer:state_dict()
  local other = optim.SGD({ parameter }, { lr = 0.01, momentum = 0.9 })
  other:load_state_dict(state)
  assert_near(other.lr, 0.3, 0)
  assert_near(other.param_groups[1].lr, 0.3, 0)
  assert_near(other.param_groups[1].momentum, 0.5, 0)
  -- The dict is copied, not aliased into the group.
  state.param_groups[1].lr = 1
  assert_near(other.lr, 0.3, 0)
end)

test("optimizer load_state_dict validates group and parameter counts", function()
  local a = torch.tensor({ 1.0 }, { requires_grad = true })
  local b = torch.tensor({ 2.0 }, { requires_grad = true })
  local c = torch.tensor({ 3.0 }, { requires_grad = true })
  local optimizer = optim.Adam({
    { params = { a } },
    { params = { b, c } },
  }, { lr = 0.1 })
  optimizer:step()
  local state = optimizer:state_dict()

  expect_error(function() optim.Adam({ a }, { lr = 0.1 }):load_state_dict(state) end,
    "Adam:load_state_dict: parameter group count mismatch (optimizer has 1, " ..
    "state dict has 2)")

  local two = optim.Adam({
    { params = { a } },
    { params = { b } },
  }, { lr = 0.1 })
  expect_error(function() two:load_state_dict(state) end,
    "parameter count mismatch in group 2 (optimizer has 1, state dict has 2)")

  expect_error(function() optimizer:load_state_dict(nil) end,
    "Adam:load_state_dict expects a state dictionary table")
  expect_error(function() optimizer:load_state_dict("adam") end,
    "Adam:load_state_dict expects a state dictionary table")
  expect_error(function() optimizer:load_state_dict({}) end,
    "state dictionary has no param_groups table")
  expect_error(function()
    optimizer:load_state_dict({ state = "x", param_groups = state.param_groups })
  end, "state dictionary `state` must be a table")

  -- Repeated or out-of-range parameter indices.
  local duplicate = optimizer:state_dict()
  duplicate.param_groups[2].params = { 1, 3 }
  expect_error(function() optimizer:load_state_dict(duplicate) end,
    "parameter index 1 appears more than once")
  local range = optimizer:state_dict()
  range.param_groups[2].params = { 2, 4 }
  expect_error(function() optimizer:load_state_dict(range) end,
    "group 2 parameter 2 has invalid index '4' (expected 1..3)")

  -- A state entry that does not belong to any parameter position.
  local stray = optimizer:state_dict()
  stray.state[5] = { step = 1 }
  expect_error(function() optimizer:load_state_dict(stray) end,
    "state key parameter 5 does not match any parameter")
  local non_table = optimizer:state_dict()
  non_table.state[1] = 3
  expect_error(function() optimizer:load_state_dict(non_table) end,
    "state for parameter 1 must be a table")

  -- A failed load leaves the optimizer untouched.
  assert_true(#optimizer.param_groups == 2)
  assert_true(optimizer.param_groups[2].params[2] == c, "group intact")
end)

test("a partially stepped optimizer round-trips through state_dict", function()
  local a = torch.tensor({ 1.0 }, { requires_grad = true })
  local b = torch.tensor({ 2.0 }, { requires_grad = true })
  local optimizer = optim.SGD({ a, b }, { lr = 0.1, momentum = 0.9 })
  -- Only `a` has a gradient, so only `a` has momentum state.
  a:pow(2):sum():backward()
  optimizer:step()
  local state = optimizer:state_dict()
  assert_true(state.state[1] ~= nil, "a has state")
  assert_true(state.state[2] == nil, "b has no state")
  assert_true(state.state[1].step == nil, "SGD keeps no step counter")
  assert_true(state.state[1].first_step == false, "first step consumed")

  local copy_a = a:detach():clone():requires_grad_(true)
  local copy_b = b:detach():clone():requires_grad_(true)
  local resumed = optim.SGD({ copy_a, copy_b }, { lr = 0.1, momentum = 0.9 })
  resumed:load_state_dict(state)
  assert_true(resumed.state[copy_a] ~= nil, "a state restored")
  assert_true(resumed.state[copy_a].first_step == false)
  assert_true(resumed.state[copy_b] == nil, "b stays stateless")
end)

test("scheduler state_dict round-trips every scheduler", function()
  local function base_optimizer()
    return optim.SGD({
      torch.zeros(1, { requires_grad = true }),
      torch.zeros(1, { requires_grad = true }),
    }, { lr = 0.1 })
  end
  local cases = {
    { "StepLR", function(o) return optim.lr_scheduler.StepLR(o, 3, 0.5) end },
    { "MultiStepLR", function(o)
      return optim.lr_scheduler.MultiStepLR(o, { 2, 4 }, 0.5)
    end },
    { "ExponentialLR", function(o)
      return optim.lr_scheduler.ExponentialLR(o, 0.9)
    end },
    { "CosineAnnealingLR", function(o)
      return optim.lr_scheduler.CosineAnnealingLR(o, 10, 0.001)
    end },
    { "LambdaLR", function(o)
      return optim.lr_scheduler.LambdaLR(o, function(epoch) return 1 / (epoch + 1) end)
    end },
    { "ConstantLR", function(o)
      return optim.lr_scheduler.ConstantLR(o, 0.5, 3)
    end },
    { "LinearLR", function(o)
      return optim.lr_scheduler.LinearLR(o, 0.5, 1.5, 4)
    end },
    { "MultiplicativeLR", function(o)
      return optim.lr_scheduler.MultiplicativeLR(o, function() return 0.9 end)
    end },
    { "CosineAnnealingWarmRestarts", function(o)
      return optim.lr_scheduler.CosineAnnealingWarmRestarts(o, 3, 2, 0.0)
    end },
    { "CyclicLR", function(o)
      return optim.lr_scheduler.CyclicLR(o, 0.01, 0.1, 3, 4)
    end },
  }
  for _, case in ipairs(cases) do
    local optimizer = base_optimizer()
    local scheduler = case[2](optimizer)
    for _ = 1, 7 do scheduler:step() end
    local state = scheduler:state_dict()
    assert_true(state.name == case[1], case[1] .. " records its class name")
    assert_true(state.optimizer == nil, case[1] .. " does not export optimizer")
    assert_true(state.last_epoch == 7, case[1] .. " records last_epoch")

    local control_optimizer = base_optimizer()
    local control = case[2](control_optimizer)
    control:load_state_dict(state)
    assert_true(control.last_epoch == scheduler.last_epoch)
    -- A scheduler dict does not carry the optimizer's rates; the restored
    -- optimizer is reloaded from its own dict, as a real resume would.
    control_optimizer:load_state_dict(optimizer:state_dict())
    assert_near(control_optimizer.lr, optimizer.lr, 0, case[1] .. " resumed")
    for step = 1, 5 do
      scheduler:step()
      local expected = {}
      for index, group in ipairs(optimizer.param_groups) do
        expected[index] = group.lr
      end
      control:step()
      assert_near(control_optimizer.lr, expected[1], 0,
        case[1] .. " root lr at " .. step)
      for index, group in ipairs(control_optimizer.param_groups) do
        assert_near(group.lr, expected[index], 0,
          case[1] .. " group " .. index .. " lr at " .. step)
      end
      assert_true(control.last_epoch == scheduler.last_epoch)
    end
  end
end)

test("ReduceLROnPlateau state_dict restores best and counters", function()
  local optimizer = optim.SGD({ torch.zeros(1, { requires_grad = true }) },
    { lr = 1.0 })
  local scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
    { patience = 1, factor = 0.5, mode = "min" })
  scheduler:step(1.0) -- best = 1.0
  scheduler:step(2.0) -- bad 1
  scheduler:step(3.0) -- bad 2 > patience: drops to 0.5, cooldown 0
  local state = scheduler:state_dict()
  assert_near(state.best, 1.0, 0)
  assert_true(state.num_bad_epochs == 0)

  local restored_optimizer = optim.SGD(
    { torch.zeros(1, { requires_grad = true }) }, { lr = 3.0 })
  local restored = optim.lr_scheduler.ReduceLROnPlateau(restored_optimizer,
    { patience = 1, factor = 0.5, mode = "min" })
  restored:load_state_dict(state)
  restored_optimizer:load_state_dict(optimizer:state_dict())
  restored:step(5.0)
  scheduler:step(5.0)
  assert_near(restored_optimizer.lr, optimizer.lr, 0)
  assert_true(restored_optimizer.lr == 0.5,
    "restored ReduceLROnPlateau lr " .. tostring(restored_optimizer.lr))
end)

test("scheduler load_state_dict rejects other classes and bad input", function()
  local function optimizer()
    return optim.SGD({ torch.zeros(1, { requires_grad = true }) }, { lr = 0.1 })
  end
  local step = optim.lr_scheduler.StepLR(optimizer(), 3, 0.5)
  step:step()
  local state = step:state_dict()

  local cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer(), 10)
  expect_error(function() cosine:load_state_dict(state) end,
    "CosineAnnealingLR:load_state_dict: state dict is for scheduler " ..
    "'StepLR', not 'CosineAnnealingLR'")
  assert_true(cosine.last_epoch == 0, "failed load leaves state untouched")

  expect_error(function() step:load_state_dict(nil) end,
    "StepLR:load_state_dict expects a state dictionary table")
  expect_error(function() step:load_state_dict({}) end,
    "state dict is for scheduler 'nil', not 'StepLR'")

  -- Loading into the same class works and copies (no aliasing).
  local other = optim.lr_scheduler.StepLR(optimizer(), 3, 0.5)
  other:load_state_dict(state)
  state.base_lrs[1] = 99
  assert_near(other.base_lrs[1], 0.1, 0)
  assert_true(other.optimizer ~= nil and other.optimizer.lr == 0.1)

  -- A scheduler dict alone also gives a fresh optimizer the saved rate, even
  -- when the scheduler was built with a different one.
  local used = optimizer()
  local cosine = optim.lr_scheduler.CosineAnnealingLR(used, 4)
  for _ = 1, 2 do do cosine:step() end end
  local saved_lr = used.lr
  local fresh = optimizer()
  local restored = optim.lr_scheduler.CosineAnnealingLR(fresh, 4)
  restored:load_state_dict(cosine:state_dict())
  assert_near(fresh.lr, saved_lr, 1e-12)
  assert_true(restored.last_epoch == cosine.last_epoch)
end)
