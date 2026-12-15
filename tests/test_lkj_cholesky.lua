-- LKJCholesky distribution.

local torch = require("torch")
local distributions = require("torch.distributions")

test("LKJCholesky validates dimension and concentration", function()
  assert_error(function() distributions.LKJCholesky(1, 1) end, "dim")
  assert_error(function() distributions.LKJCholesky(3, 0) end, "positive")
  assert_error(function()
    distributions.LKJCholesky(3, torch.tensor({-1, 1}))
  end, "positive")
end)

test("LKJCholesky sample is a valid correlation Cholesky factor", function()
  local dist = distributions.LKJCholesky(3, 1.5)
  local factor = dist:sample()
  assert_shape(factor, {3, 3})
  for row = 1, 3 do
    for column = row + 1, 3 do
      assert_eq(factor:get(row, column), 0)
    end
    assert_true(factor:get(row, row) > 0)
  end
  local correlation = factor:mm(factor:t())
  for i = 1, 3 do
    assert_near(correlation:get(i, i), 1, 1e-9)
  end
end)

test("LKJCholesky log_prob is finite", function()
  local dist = distributions.LKJCholesky(3, 1.5)
  local factor = dist:sample()
  local log_prob = dist:log_prob(factor)
  assert_true(log_prob:item() == log_prob:item())
  assert_true(log_prob:item() < math.huge)
end)

test("LKJCholesky follows the 2-D closed-form normalization", function()
  local dist = distributions.LKJCholesky(2, 1.0)
  local factor = torch.tensor({{1, 0}, {0.5, math.sqrt(0.75)}},
    {dtype = torch.float64})
  assert_near(dist:log_prob(factor):item(), -math.log(2), 1e-9)
end)

test("LKJCholesky supports batched concentration", function()
  local concentration = torch.tensor({0.5, 2.0}, {dtype = torch.float64})
  local dist = distributions.LKJCholesky(3, concentration)
  local sample = dist:sample()
  assert_shape(sample, {2, 3, 3})
  local log_prob = dist:log_prob(sample)
  assert_shape(log_prob, {2})
end)

test("LKJCholesky rejects malformed values", function()
  local dist = distributions.LKJCholesky(3, 1)
  assert_error(function() dist:log_prob(torch.ones(2, 2)) end, "d x d")
  assert_error(function() dist:sample({2}) end, "explicit shape")
end)

test("LKJCholesky log_prob changes with concentration", function()
  local factor = torch.tensor({{1, 0}, {0.25, math.sqrt(0.9375)}},
    {dtype = torch.float64})
  local first = distributions.LKJCholesky(2, 1.5):log_prob(factor):item()
  local second = distributions.LKJCholesky(2, 3.0):log_prob(factor):item()
  assert_true(first ~= second)
end)
