-- Distributions: Exponential, Poisson, Laplace, Cauchy, Geometric.

local torch = require("torch")
local distributions = require("torch.distributions")

test("Exponential exposes its density and moments", function()
  local dist = distributions.Exponential(
    torch.tensor({2}, {dtype = torch.float64}))
  assert_near(dist:log_prob(torch.tensor({1},
    {dtype = torch.float64})):item(), math.log(2) - 2, 1e-12)
  assert_near(dist:cdf(torch.tensor({1},
    {dtype = torch.float64})):item(), 1 - math.exp(-2), 1e-12)
  assert_near(dist:mean():item(), 0.5, 1e-12)
  assert_near(dist:variance():item(), 0.25, 1e-12)
  assert_true(dist:sample():item() >= 0)
end)

test("Poisson evaluates counts and moments", function()
  local dist = distributions.Poisson(
    torch.tensor({2}, {dtype = torch.float64}))
  local expected = 2 * math.log(2) - 2 - math.log(2)
  assert_near(dist:log_prob(torch.tensor({2},
    {dtype = torch.float64})):item(), expected, 1e-12)
  assert_near(dist:mean():item(), 2, 1e-12)
  local sample = dist:sample():item()
  assert_true(sample >= 0 and sample % 1 == 0)
end)

test("Laplace evaluates its density and cdf", function()
  local loc = torch.tensor({0}, {dtype = torch.float64})
  local scale = torch.tensor({2}, {dtype = torch.float64})
  local dist = distributions.Laplace(loc, scale)
  assert_near(dist:log_prob(torch.tensor({0},
    {dtype = torch.float64})):item(), -math.log(4), 1e-12)
  assert_near(dist:cdf(torch.tensor({0},
    {dtype = torch.float64})):item(), 0.5, 1e-12)
  assert_near(dist:mean():item(), 0, 1e-12)
  assert_near(dist:variance():item(), 8, 1e-12)
end)

test("Cauchy has heavy tails and undefined moments", function()
  local dist = distributions.Cauchy(torch.tensor({0}, {dtype = torch.float64}),
    torch.tensor({1}, {dtype = torch.float64}))
  assert_near(dist:log_prob(torch.tensor({0},
    {dtype = torch.float64})):item(), -math.log(math.pi), 1e-12)
  assert_near(dist:cdf(torch.tensor({0},
    {dtype = torch.float64})):item(), 0.5, 1e-12)
  assert_true(dist:mean():get(1) ~= dist:mean():get(1))
end)

test("Geometric evaluates support and moments", function()
  local dist = distributions.Geometric(
    torch.tensor({0.5}, {dtype = torch.float64}))
  assert_near(dist:log_prob(torch.tensor({2},
    {dtype = torch.float64})):item(), 3 * math.log(0.5), 1e-12)
  assert_near(dist:cdf(torch.tensor({2},
    {dtype = torch.float64})):item(), 0.875, 1e-12)
  assert_near(dist:mean():item(), 1, 1e-12)
  assert_true(dist:sample():item() >= 0)
end)

test("distributions preserve shapes and dtypes", function()
  local rate = torch.tensor({{1, 2}}, {dtype = torch.float64})
  local exp = distributions.Exponential(rate)
  assert_shape(exp:sample(), {1, 2})
  assert_eq(exp:mean():dtype(), "float64")
  assert_shape(distributions.Laplace(rate, rate):sample(), {1, 2})
  assert_shape(distributions.Cauchy(rate, rate):sample(), {1, 2})
  assert_shape(distributions.Geometric(rate:div(3)):sample(), {1, 2})
end)

test("new distributions validate parameters", function()
  assert_error(function()
    distributions.Exponential(torch.tensor({0}))
  end, "positive")
  assert_error(function()
    distributions.Poisson(torch.tensor({-1}))
  end, "non-negative")
  assert_error(function()
    distributions.Laplace(torch.tensor({0}), torch.tensor({0}))
  end, "positive")
  assert_error(function()
    distributions.Cauchy(torch.tensor({0}), torch.tensor({-1}))
  end, "positive")
  assert_error(function()
    distributions.Geometric(torch.tensor({1}))
  end, "(0, 1)")
end)
