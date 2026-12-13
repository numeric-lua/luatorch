-- Relaxed categorical distributions and continuous Bernoulli CDF.

local torch = require("torch")
local distributions = require("torch.distributions")

local probs = torch.tensor({0.5, 0.5}, {dtype = torch.float64})
local temperature = torch.tensor({0.5}, {dtype = torch.float64})

test("ContinuousBernoulli cdf and quantile", function()
  local dist = distributions.ContinuousBernoulli(
    torch.tensor({0.3}, {dtype = torch.float64}))
  local x = torch.tensor({0.4}, {dtype = torch.float64})
  local cdf = dist:cdf(x)
  assert_true(cdf:item() > 0 and cdf:item() < 1)
  assert_near(dist:cdf(dist:icdf(x)):item(), x:item(), 1e-8)
end)

test("ContinuousBernoulli entropy is finite", function()
  local dist = distributions.ContinuousBernoulli(
    torch.tensor({0.3}, {dtype = torch.float64}))
  assert_true(dist:entropy():item() == dist:entropy():item())
  assert_true(dist:entropy():item() < math.huge)
end)

test("ExpRelaxedCategorical samples log-simplex values", function()
  local dist = distributions.ExpRelaxedCategorical(temperature, probs)
  local sample = dist:sample()
  assert_shape(sample, {2})
  assert_near(sample:exp():sum():item(), 1, 1e-9)
end)

test("RelaxedOneHotCategorical samples the simplex", function()
  local dist = distributions.RelaxedOneHotCategorical(temperature, probs)
  local sample = dist:sample()
  assert_shape(sample, {2})
  assert_near(sample:sum():item(), 1, 1e-9)
  assert_true(sample:min():item() > 0)
end)

test("RelaxedOneHotCategorical log_prob is finite", function()
  local dist = distributions.RelaxedOneHotCategorical(temperature, probs)
  local value = torch.tensor({0.4, 0.6}, {dtype = torch.float64})
  local log_prob = dist:log_prob(value)
  assert_true(log_prob:item() == log_prob:item())
  assert_true(log_prob:item() < math.huge)
end)

test("relaxed distributions preserve shapes and dtypes", function()
  local batch = torch.tensor({{0.25, 0.75}, {0.5, 0.5}},
    {dtype = torch.float64})
  local dist = distributions.RelaxedOneHotCategorical(
    torch.tensor({0.5}, {dtype = torch.float64}), batch)
  assert_shape(dist:sample(), {2, 2})
  assert_shape(dist:log_prob(batch), {2})
  assert_eq(dist:sample():dtype(), "float64")
end)

test("relaxed distributions validate parameters", function()
  assert_error(function()
    distributions.ExpRelaxedCategorical(torch.tensor({0}), probs)
  end, "positive")
  assert_error(function()
    distributions.RelaxedOneHotCategorical(temperature,
      torch.tensor({-1, 2}, {dtype = torch.float64}))
  end, "non-negative")
end)
