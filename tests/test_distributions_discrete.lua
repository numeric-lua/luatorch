-- Distributions: Binomial, NegativeBinomial, Dirichlet, OneHotCategorical,
-- ContinuousBernoulli.

local torch = require("torch")
local distributions = require("torch.distributions")

local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Binomial evaluates counts and moments", function()
  local dist = distributions.Binomial(
    torch.tensor({5}, {dtype = torch.float64}), half)
  local expected = math.log(10) - 5 * math.log(2)
  assert_near(dist:log_prob(torch.tensor({2},
    {dtype = torch.float64})):item(), expected, 1e-12)
  assert_near(dist:mean():item(), 2.5, 1e-12)
  assert_near(dist:variance():item(), 1.25, 1e-12)
  local sample = dist:sample():item()
  assert_true(sample >= 0 and sample <= 5 and sample % 1 == 0)
end)

test("NegativeBinomial evaluates counts and moments", function()
  local dist = distributions.NegativeBinomial(
    torch.tensor({5}, {dtype = torch.float64}), half)
  assert_near(dist:log_prob(torch.tensor({2},
    {dtype = torch.float64})):item(), -2.144, 1e-3)
  assert_near(dist:mean():item(), 5, 1e-12)
  assert_near(dist:variance():item(), 10, 1e-12)
  assert_true(dist:sample():item() >= 0)
end)

test("Dirichlet with unit concentration is uniform on the simplex", function()
  local dist = distributions.Dirichlet(
    torch.tensor({1, 1}, {dtype = torch.float64}))
  assert_near(dist:log_prob(torch.tensor({0.5, 0.5},
    {dtype = torch.float64})):item(), 0, 1e-12)
  assert_near(dist:mean():get(1), 0.5, 1e-12)
  assert_near(dist:entropy():item(), 0, 1e-12)
  local sample = dist:sample()
  assert_near(sample:sum():item(), 1, 1e-12)
end)

test("OneHotCategorical samples a one-hot vector", function()
  local dist = distributions.OneHotCategorical(
    torch.tensor({0.25, 0.75}, {dtype = torch.float64}))
  local sample = dist:sample()
  assert_near(sample:sum():item(), 1, 1e-12)
  assert_near(dist:log_prob(torch.tensor({0, 1},
    {dtype = torch.float64})):item(), math.log(0.75), 1e-12)
  assert_near(dist:mean():get(2), 0.75, 1e-12)
  assert_near(dist:variance():get(2), 0.1875, 1e-12)
end)

test("ContinuousBernoulli includes its normalizing constant", function()
  local dist = distributions.ContinuousBernoulli(half)
  assert_near(dist:log_prob(torch.tensor({0.5},
    {dtype = torch.float64})):item(), 0, 1e-12)
  assert_near(dist:mean():item(), 0.5, 1e-12)
  assert_near(dist:variance():item(), 0.25, 1e-12)
  local sample = dist:sample():item()
  assert_true(sample >= 0 and sample <= 1)
end)

test("new distributions preserve shapes and dtypes", function()
  local probs = torch.tensor({{0.5, 0.5}}, {dtype = torch.float64})
  local counts = torch.tensor({{2, 3}}, {dtype = torch.float64})
  assert_shape(distributions.Binomial(counts, probs):sample(), {1, 2})
  assert_shape(distributions.NegativeBinomial(counts, probs):sample(),
    {1, 2})
  assert_eq(distributions.Dirichlet(
    torch.tensor({1, 2}, {dtype = torch.float64})):mean():dtype(),
    "float64")
  assert_shape(distributions.OneHotCategorical(probs):sample(), {1, 2})
end)

test("new distributions validate parameters", function()
  assert_error(function()
    distributions.Binomial(torch.tensor({-1}), half)
  end, "non-negative")
  assert_error(function()
    distributions.Binomial(torch.tensor({5}), torch.tensor({1.5}))
  end, "probs")
  assert_error(function()
    distributions.NegativeBinomial(torch.tensor({0}), half)
  end, "positive")
  assert_error(function()
    distributions.Dirichlet(torch.tensor({1, 0}))
  end, "positive")
  assert_error(function()
    distributions.ContinuousBernoulli(torch.tensor({1}))
  end, "probs")
end)
