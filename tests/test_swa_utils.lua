-- Stochastic weight averaging utilities.

local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

test("SWA average function", function()
  local average = optim.swa_utils.get_swa_avg_fn()
  local first = torch.tensor({1, 2}, {dtype = torch.float64})
  local second = torch.tensor({3, 4}, {dtype = torch.float64})
  local result = average(first, second, 2)
  assert_eq(result:totable(), {2, 3})
end)

test("EMA average function", function()
  local average = optim.swa_utils.get_ema_avg_fn(0.9)
  local first = torch.tensor({1, 1}, {dtype = torch.float64})
  local second = torch.tensor({2, 3}, {dtype = torch.float64})
  local result = average(first, second, 2)
  assert_near(result:get(1), 1.1, 1e-12)
  assert_near(result:get(2), 1.2, 1e-12)
end)

test("multi average helpers", function()
  local swa = optim.swa_utils.get_swa_multi_avg_fn()
  local first = torch.tensor({1}, {dtype = torch.float64})
  local second = torch.tensor({3}, {dtype = torch.float64})
  assert_eq(swa(first, second, 2):totable(), {2})
  local ema = optim.swa_utils.get_ema_multi_avg_fn(0.5)
  assert_eq(ema(first, second, 2):totable(), {2})
end)

test("AveragedModel accumulates parameters", function()
  local model = nn.Linear(2, 2)
  local averaged = optim.swa_utils.AveragedModel(model)
  torch.no_grad(function() model.weight:fill_(1) end)
  averaged:update_parameters(model)
  torch.no_grad(function() model.weight:fill_(3) end)
  averaged:update_parameters(model)
  assert_eq(averaged.n_averaged, 2)
  assert_near(averaged._average["weight"]:mean():item(), 2, 1e-12)
end)

test("AveragedModel forward uses and restores averaged weights", function()
  local model = nn.Linear(2, 2)
  torch.no_grad(function()
    model.weight:fill_(1)
    model.bias:fill_(0)
  end)
  local averaged = optim.swa_utils.AveragedModel(model)
  averaged:update_parameters(model)
  torch.no_grad(function()
    model.weight:fill_(5)
    model.bias:fill_(0)
  end)
  local input = torch.tensor({{1, 1}})
  local output = averaged(input)
  assert_near(output:get(1, 1), 2, 1e-12)
  assert_near(model.weight:get(1, 1), 5, 1e-12)
end)

test("update_bn runs batches through the model", function()
  local model = nn.Sequential({ nn.BatchNorm1d(2) })
  local batches = {
    torch.ones(2, 2),
    torch.zeros(2, 2),
  }
  local seen = 0
  local original = model.forward
  model.forward = function(self, input)
    seen = seen + 1
    return original(self, input)
  end
  optim.swa_utils.update_bn(batches, model)
  assert_eq(seen, 2)
end)

test("average helpers expose callable functions", function()
  assert_eq(type(optim.swa_utils.get_swa_avg_fn()), "function")
  assert_eq(type(optim.swa_utils.get_ema_avg_fn()), "function")
  assert_eq(type(optim.swa_utils.get_swa_multi_avg_fn()), "function")
  assert_eq(type(optim.swa_utils.get_ema_multi_avg_fn()), "function")
  assert_true(optim.swa_utils.AveragedModel ~= nil)
end)
