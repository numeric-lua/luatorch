-- Additional LR schedulers: ConstantLR, LinearLR, MultiplicativeLR,
-- CosineAnnealingWarmRestarts, CyclicLR.

local torch = require("torch")
local optim = require("torch.optim")

local function optimizer(lr)
  local parameter = torch.zeros(1, { requires_grad = true })
  return optim.SGD({ parameter }, { lr = lr or 0.1 })
end

test("ConstantLR holds a factor for total_iters then restores", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.ConstantLR(o, 0.5, 2)
  scheduler:step()
  assert_near(o.lr, 0.05, 1e-12)
  scheduler:step()
  assert_near(o.lr, 0.05, 1e-12)
  scheduler:step()
  assert_near(o.lr, 0.1, 1e-12)
end)

test("LinearLR interpolates between the factors", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.LinearLR(o, 0.5, 1.5, 4)
  local expected = { 0.075, 0.1, 0.125, 0.15, 0.15 }
  for i = 1, #expected do
    scheduler:step()
    assert_near(o.lr, expected[i], 1e-12)
  end
end)

test("MultiplicativeLR applies the lambda each step", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.MultiplicativeLR(o, function()
    return 0.5
  end)
  scheduler:step()
  assert_near(o.lr, 0.05, 1e-12)
  scheduler:step()
  assert_near(o.lr, 0.025, 1e-12)
end)

test("CosineAnnealingWarmRestarts restarts and changes the period", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(o, 2, 2, 0)
  local expected = { 0.05, 0.1, 0.08535533905932738, 0.05 }
  for i = 1, #expected do
    scheduler:step()
    assert_near(o.lr, expected[i], 1e-12)
  end
end)

test("CyclicLR follows the triangular cycle", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.CyclicLR(o, 0.1, 0.2, 2, 2)
  local expected = { 0.1, 0.15, 0.2, 0.15, 0.1 }
  for i = 1, #expected do
    scheduler:step()
    assert_near(o.lr, expected[i], 1e-12)
  end
end)

test("scheduler state formats and reports the last learning rate", function()
  local o = optimizer()
  local scheduler = optim.lr_scheduler.ConstantLR(o, 0.5, 1)
  scheduler:step()
  assert_near(scheduler:get_last_lr(), 0.05, 1e-12)
  assert_true(tostring(scheduler):find("ConstantLR", 1, true) ~= nil)
end)

test("new schedulers validate their arguments", function()
  assert_error(function()
    optim.lr_scheduler.ConstantLR(optimizer(), 0)
  end, "positive")
  assert_error(function()
    optim.lr_scheduler.LinearLR(optimizer(), 0.5, 1, -1)
  end, "non-negative")
  assert_error(function()
    optim.lr_scheduler.MultiplicativeLR(optimizer(), 1)
  end, "function")
  assert_error(function()
    optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer(), 0)
  end, "positive")
  assert_error(function()
    optim.lr_scheduler.CyclicLR(optimizer(), 0.2, 0.1)
  end, "base_lr")
end)
