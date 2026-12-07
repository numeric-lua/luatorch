local torch = require("torch")
local optim = require("torch.optim")

test("OneCycleLR warms up, anneals and finishes at final_lr", function()
  local parameter = torch.zeros(1):requires_grad_()
  local optimizer = optim.SGD({ parameter }, { lr = 0.1 })
  local scheduler = optim.lr_scheduler.OneCycleLR(optimizer, {
    max_lr = 0.1, total_steps = 10, pct_start = 0.3, div_factor = 10,
    final_div_factor = 100, anneal_strategy = "linear",
  })
  assert_near(optimizer.lr, 0.01, 1e-9)
  scheduler:step()
  scheduler:step()
  scheduler:step()
  assert_near(optimizer.lr, 0.1, 1e-6)
  for _ = 4, 10 do scheduler:step() end
  assert_near(optimizer.lr, 0.0001, 1e-9)
  assert_error(function()
    optim.lr_scheduler.OneCycleLR(optimizer, { max_lr = 0, total_steps = 10 })
  end, "max_lr")
end)
