-- Quantiles and CDF for Poisson, Geometric, HalfNormal, HalfCauchy,
-- Kumaraswamy.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})
local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Poisson cdf and discrete quantile", function()
  local dist = distributions.Poisson(two)
  assert_near(dist:cdf(torch.tensor({2}, {dtype = torch.float64})):item(),
    0.676676, 1e-6)
  assert_eq(dist:icdf(half):item(), 2)
  assert_eq(dist:cdf(torch.tensor({-1}, {dtype = torch.float64})):item(), 0)
end)

test("Geometric quantile is a ceiling", function()
  local dist = distributions.Geometric(
    torch.tensor({0.5}, {dtype = torch.float64}))
  assert_eq(dist:icdf(half):item(), 1)
  assert_eq(dist:icdf(torch.tensor({0.75}, {dtype = torch.float64})):item(),
    2)
end)

test("HalfNormal quantile inverts the CDF", function()
  local dist = distributions.HalfNormal(one)
  local quantile = dist:icdf(torch.tensor({0.8}, {dtype = torch.float64}))
  assert_near(dist:cdf(quantile):item(), 0.8, 1e-10)
end)

test("HalfCauchy quantile inverts the CDF", function()
  local dist = distributions.HalfCauchy(one)
  assert_near(dist:icdf(half):item(), 1, 1e-12)
  local quantile = dist:icdf(torch.tensor({0.75}, {dtype = torch.float64}))
  assert_near(dist:cdf(quantile):item(), 0.75, 1e-10)
end)

test("Kumaraswamy quantile inverts the CDF", function()
  local dist = distributions.Kumaraswamy(one, one)
  assert_near(dist:icdf(half):item(), 0.5, 1e-12)
  local quantile = dist:icdf(torch.tensor({0.9}, {dtype = torch.float64}))
  assert_near(dist:cdf(quantile):item(), 0.9, 1e-10)
end)

test("quantiles preserve shapes and dtypes", function()
  local quantiles = torch.tensor({{0.25, 0.5}, {0.75, 0.9}},
    {dtype = torch.float64})
  assert_shape(distributions.Poisson(two):icdf(quantiles), {2, 2})
  assert_shape(distributions.Geometric(
    torch.tensor({0.5}, {dtype = torch.float64})):icdf(quantiles), {2, 2})
  assert_shape(distributions.HalfNormal(one):icdf(quantiles), {2, 2})
  assert_shape(distributions.HalfCauchy(one):icdf(quantiles), {2, 2})
  assert_shape(distributions.Kumaraswamy(one, one):icdf(quantiles), {2, 2})
  assert_eq(distributions.Poisson(two):icdf(half):dtype(), "float64")
end)

test("new quantiles validate probabilities", function()
  assert_error(function()
    distributions.Poisson(two):icdf(torch.tensor({1.1}))
  end, "[0, 1]")
  assert_error(function()
    distributions.Geometric(torch.tensor({0.5})):icdf(torch.tensor({-0.1}))
  end, "[0, 1]")
  assert_error(function()
    distributions.HalfNormal(one):icdf(torch.tensor({1.2}))
  end, "[0, 1]")
  assert_error(function()
    distributions.HalfCauchy(one):icdf(torch.tensor({-0.2}))
  end, "[0, 1]")
  assert_error(function()
    distributions.Kumaraswamy(one, one):icdf(torch.tensor({2}))
  end, "[0, 1]")
end)
