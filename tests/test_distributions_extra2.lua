-- Distributions: Kumaraswamy, HalfCauchy, Multinomial, RelaxedBernoulli,
-- Rademacher.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Kumaraswamy with unit parameters is uniform", function()
  local dist = distributions.Kumaraswamy(one, one)
  assert_near(dist:log_prob(half):item(), 0, 1e-12)
  assert_near(dist:cdf(half):item(), 0.5, 1e-12)
  assert_near(dist:mean():item(), 0.5, 1e-12)
  assert_near(dist:variance():item(), 1 / 12, 1e-12)
  assert_near(dist:entropy():item(), 0, 1e-12)
  local sample = dist:sample():item()
  assert_true(sample > 0 and sample < 1)
end)

test("HalfCauchy evaluates its density and cdf", function()
  local dist = distributions.HalfCauchy(one)
  assert_near(dist:log_prob(one):item(), -1.1447298858494002, 1e-12)
  assert_near(dist:cdf(one):item(), 0.5, 1e-12)
  assert_true(dist:mean():item() == math.huge)
  assert_true(dist:variance():item() == math.huge)
  assert_true(dist:sample():item() >= 0)
end)

test("Multinomial samples counts and evaluates probabilities", function()
  local probs = torch.tensor({0.5, 0.5}, {dtype = torch.float64})
  local dist = distributions.Multinomial(
    torch.tensor({5}, {dtype = torch.float64}), probs)
  local sample = dist:sample()
  assert_eq(sample:sum():item(), 5)
  assert_near(dist:log_prob(torch.tensor({2, 3},
    {dtype = torch.float64})):item(), math.log(10) - 5 * math.log(2),
    1e-12)
  assert_near(dist:mean():get(1), 2.5, 1e-12)
  assert_near(dist:variance():get(1), 1.25, 1e-12)
end)

test("RelaxedBernoulli includes the temperature", function()
  local dist = distributions.RelaxedBernoulli(half, half)
  assert_near(dist:log_prob(half):item(), -math.log(2), 1e-12)
  local sample = dist:sample():item()
  assert_true(sample > 0 and sample < 1)
end)

test("Rademacher samples ±1", function()
  local dist = distributions.Rademacher()
  local sample = dist:sample({ 32 })
  for i = 1, 32 do
    assert_true(sample:get(i) == -1 or sample:get(i) == 1)
  end
  assert_near(dist:log_prob(half):item(), -math.log(2), 1e-12)
  assert_near(dist:mean():item(), 0, 1e-12)
  assert_near(dist:variance():item(), 1, 1e-12)
end)

test("new distributions preserve shapes and dtypes", function()
  local parameter = torch.tensor({{1, 2}}, {dtype = torch.float64})
  assert_shape(distributions.Kumaraswamy(parameter, parameter):sample(),
    {1, 2})
  assert_shape(distributions.HalfCauchy(parameter):sample(), {1, 2})
  assert_shape(distributions.Multinomial(
    torch.tensor({{2, 3}}, {dtype = torch.float64}), parameter):sample(),
    {1, 2})
  assert_shape(distributions.RelaxedBernoulli(parameter:div(3),
    parameter:div(3)):sample(), {1, 2})
  assert_eq(distributions.Rademacher():sample({2}):dtype(), "float32")
end)

test("new distributions validate parameters", function()
  assert_error(function()
    distributions.Kumaraswamy(torch.tensor({0}), one)
  end, "positive")
  assert_error(function()
    distributions.HalfCauchy(torch.tensor({0}))
  end, "positive")
  assert_error(function()
    distributions.Multinomial(torch.tensor({-1}), half)
  end, "non-negative")
  assert_error(function()
    distributions.RelaxedBernoulli(torch.tensor({0}), half)
  end, "positive")
  assert_error(function()
    distributions.RelaxedBernoulli(half, torch.tensor({1}))
  end, "probs")
end)
