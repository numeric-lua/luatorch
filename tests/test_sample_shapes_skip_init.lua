-- Explicit sample shapes for distributions and nn.utils.skip_init.

local torch = require("torch")
local distributions = require("torch.distributions")
local nn = require("torch.nn")

test("Binomial sample accepts an explicit shape", function()
  local dist = distributions.Binomial(torch.tensor(3),
    torch.tensor(0.5, { dtype = torch.float64 }))
  local sample = dist:sample({2, 2})
  assert_shape(sample, {2, 2})
  assert_true(sample:min():item() >= 0)
  assert_true(sample:max():item() <= 3)
end)

test("Multinomial sample accepts an explicit shape", function()
  local dist = distributions.Multinomial(torch.tensor({3}),
    torch.tensor({0.3, 0.7}, { dtype = torch.float64 }))
  local sample = dist:sample({2})
  assert_shape(sample, {2, 2})
end)

test("Wishart sample accepts an explicit shape", function()
  local scale = torch.eye(2, 2, { dtype = torch.float64 })
  local dist = distributions.Wishart(torch.tensor(4), scale)
  local sample = dist:sample({2, 3})
  assert_shape(sample, {2, 3, 2, 2})
end)

test("LKJCholesky sample accepts an explicit shape", function()
  local dist = distributions.LKJCholesky(3, 1.5)
  local sample = dist:sample({2})
  assert_shape(sample, {2, 3, 3})
  local batched = distributions.LKJCholesky(3,
    torch.tensor({1, 2}, { dtype = torch.float64 }))
  assert_shape(batched:sample(), {2, 3, 3})
  assert_error(function() batched:sample({2}) end, "batched concentration")
end)

test("nn.utils.skip_init returns a module with uninitialized parameters", function()
  local model = nn.utils.skip_init(nn.Linear, 2, 3)
  assert_shape(model.weight, {3, 2})
  assert_shape(model.bias, {3})
  assert_true(model.weight == model._parameters.weight)
  assert_true(model.bias == model._parameters.bias)
  assert_true(model.weight:requires_grad())
  assert_shape(model(torch.ones(2)), {3})
end)

test("skip_init preserves buffers and modules without parameters", function()
  local relu = nn.utils.skip_init(nn.ReLU)
  assert_shape(relu(torch.ones(2)), {2})
  local batch = nn.utils.skip_init(nn.BatchNorm1d, 2)
  assert_shape(batch.running_mean, {2})
end)

test("sample-shape helpers validate inputs", function()
  local dist = distributions.Multinomial(torch.tensor({3}),
    torch.tensor({0.3, 0.7}, { dtype = torch.float64 }))
  assert_error(function() dist:sample("bad") end, "number or table")
  assert_error(function() nn.utils.skip_init(1) end, "module class")
end)
