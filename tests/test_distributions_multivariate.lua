-- Distributions: VonMises, MultivariateNormal, LowRankMultivariateNormal,
-- Wishart, and MVN KL divergence.

local torch = require("torch")
local distributions = require("torch.distributions")

local zero = torch.tensor({0}, {dtype = torch.float64})
local one = torch.tensor({1}, {dtype = torch.float64})

test("VonMises evaluates its density and circular variance", function()
  local dist = distributions.VonMises(zero, one)
  assert_near(dist:log_prob(zero):item(), -1.0738, 1e-4)
  assert_near(dist:mean():item(), 0, 1e-12)
  assert_near(dist:variance():item(), 0.3543, 1e-4)
  assert_true(dist:sample():item() >= -math.pi and
    dist:sample():item() <= math.pi)
end)

test("MultivariateNormal evaluates density and entropy", function()
  local loc = torch.tensor({0, 0}, {dtype = torch.float64})
  local covariance = torch.tensor({{1, 0}, {0, 2}},
    {dtype = torch.float64})
  local dist = distributions.MultivariateNormal(loc, covariance)
  local expected = -0.5 * (2 * math.log(2 * math.pi) + math.log(2))
  assert_near(dist:log_prob(loc):item(), expected, 1e-12)
  assert_near(dist:mean():get(1), 0, 1e-12)
  assert_eq(dist:variance():totable(), {1, 2})
  assert_near(dist:entropy():item(), expected * -1 + 1, 1e-12)
end)

test("LowRankMultivariateNormal matches its covariance", function()
  local loc = torch.tensor({0, 0}, {dtype = torch.float64})
  local factor = torch.tensor({{1}, {0}}, {dtype = torch.float64})
  local diagonal = torch.tensor({1, 2}, {dtype = torch.float64})
  local dist = distributions.LowRankMultivariateNormal(loc, factor, diagonal)
  assert_eq(dist:variance():totable(), {2, 2})
  assert_true(dist:log_prob(loc):item() < 0)
  assert_near(dist:entropy():item(), 3.531, 1e-3)
end)

test("Wishart has the expected mean and variance", function()
  local covariance = torch.tensor({{1, 0}, {0, 2}},
    {dtype = torch.float64})
  local dist = distributions.Wishart(
    torch.tensor({4}, {dtype = torch.float64}), covariance)
  assert_eq(dist:mean():totable(), {{4, 0}, {0, 8}})
  assert_eq(dist:variance():totable(), {{8, 8}, {8, 32}})
  local sample = dist:sample()
  assert_near(sample:get(1, 2), sample:get(2, 1), 1e-12)
  assert_true(dist:log_prob(covariance):item() < 0)
end)

test("MultivariateNormal KL divergence is non-negative", function()
  local loc = torch.tensor({0, 0}, {dtype = torch.float64})
  local first = distributions.MultivariateNormal(loc,
    torch.tensor({{1, 0}, {0, 1}}, {dtype = torch.float64}))
  local second = distributions.MultivariateNormal(loc,
    torch.tensor({{2, 0}, {0, 2}}, {dtype = torch.float64}))
  local value = distributions.kl_divergence(first, second)
  assert_near(value:item(), 0.193147, 1e-5)
  assert_near(distributions.kl_divergence(first, first):item(), 0, 1e-12)
end)

test("multivariate distributions validate their parameters", function()
  local identity = torch.tensor({{1, 0}, {0, 1}},
    {dtype = torch.float64})
  assert_error(function()
    distributions.VonMises(zero, torch.tensor({0}))
  end, "positive")
  assert_error(function()
    distributions.MultivariateNormal(torch.tensor({0, 0}),
      torch.tensor({{1, 0}}))
  end, "square")
  assert_error(function()
    distributions.LowRankMultivariateNormal(torch.tensor({0, 0}),
      torch.tensor({{1}, {0}}), torch.tensor({0, 1}))
  end, "positive")
  assert_error(function()
    distributions.Wishart(torch.tensor({1}), identity)
  end, "exceed")
end)

test("multivariate distributions preserve dtypes", function()
  local loc = torch.tensor({0, 0}, {dtype = torch.float64})
  local covariance = torch.tensor({{1, 0}, {0, 2}},
    {dtype = torch.float64})
  assert_eq(distributions.MultivariateNormal(loc, covariance):sample():dtype(),
    "float64")
  assert_eq(distributions.Wishart(torch.tensor({4}, {dtype = torch.float64}),
    covariance):sample():dtype(), "float64")
  assert_eq(distributions.VonMises(zero, one):sample():dtype(), "float64")
end)
