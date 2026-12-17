-- SparseAdam dense-gradient fallback.

local torch = require("torch")
local optim = require("torch.optim")

test("SparseAdam minimizes a quadratic", function()
  local parameter = torch.tensor({5, -3}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter }, { lr = 0.1 })
  for _ = 1, 300 do
    optimizer:zero_grad()
    parameter:pow(2):sum():backward()
    optimizer:step()
  end
  assert_true(parameter:abs():max():item() < 1e-4)
end)

test("SparseAdam initializes moment buffers lazily", function()
  local parameter = torch.tensor({1, 2}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter })
  parameter:sum():backward()
  optimizer:step()
  local state = optimizer:state_for(parameter)
  assert_eq(state.step, 1)
  assert_shape(state.exp_avg, {2})
  assert_shape(state.exp_avg_sq, {2})
end)

test("SparseAdam skips parameters without gradients", function()
  local parameter = torch.tensor({1, 2}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter })
  optimizer:step()
  assert_eq(parameter:totable(), {1, 2})
  assert_eq(optimizer:state_for(parameter).step, nil)
end)

test("SparseAdam applies weight decay", function()
  local parameter = torch.tensor({1, 2}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter }, { lr = 0.1,
    weight_decay = 0.5 })
  parameter:mul(0):sum():backward()
  optimizer:step()
  assert_true(parameter:get(1) < 1)
end)

test("SparseAdam supports parameter groups", function()
  local first = torch.tensor({1}, { requires_grad = true })
  local second = torch.tensor({1}, { requires_grad = true })
  local optimizer = optim.SparseAdam({
    { params = { first }, lr = 0.01 },
    { params = { second }, lr = 0.1 },
  })
  first:sum():backward()
  second:sum():backward()
  optimizer:step()
  assert_true(second:get(1) < first:get(1))
end)

test("SparseAdam serializes state", function()
  local parameter = torch.tensor({1}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter })
  parameter:sum():backward()
  optimizer:step()
  local state = optimizer:state_dict()
  assert_true(state.state ~= nil)
  assert_true(state.param_groups ~= nil)
end)

test("SparseAdam exposes metadata", function()
  local parameter = torch.tensor({1}, { requires_grad = true })
  local optimizer = optim.SparseAdam({ parameter }, 0.05)
  assert_eq(optimizer.lr, 0.05)
  assert_true(tostring(optimizer):find("SparseAdam", 1, true) ~= nil)
end)
