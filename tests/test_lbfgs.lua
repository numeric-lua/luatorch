local torch = require("torch")
local optim = require("torch.optim")

test("LBFGS minimizes a quadratic with a closure", function()
  local x = torch.tensor({ 3.0, -2.0 }):requires_grad_()
  local optimizer = optim.LBFGS({ x }, { lr = 0.5, max_iter = 5 })
  local initial = (x * x):sum():item()
  local final
  for _ = 1, 5 do
    final = optimizer:step(function()
      optimizer:zero_grad()
      local loss = (x * x):sum()
      loss:backward()
      return loss
    end)
  end
  assert_true(final:item() < initial)
  assert_near(x:get(1), 0, 0.1)
  assert_near(x:get(2), 0, 0.1)
  assert_error(function() optimizer:step() end, "closure")
end)
