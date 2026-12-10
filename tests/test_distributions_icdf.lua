-- Quantile functions for Uniform, Exponential, Laplace, Gamma, and Chi2.

local torch = require("torch")
local distributions = require("torch.distributions")

local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Uniform exposes cdf, quantile, mean, and variance", function()
  local dist = distributions.Uniform(0, 2)
  assert_near(dist:cdf(torch.tensor({1}, {dtype = torch.float64})):item(),
    0.5, 1e-12)
  assert_near(dist:icdf(half):item(), 1, 1e-12)
  assert_near(dist:mean():item(), 1, 1e-12)
  assert_near(dist:variance():item(), 1 / 3, 1e-6)
end)

test("Exponential quantile inverts the CDF", function()
  local dist = distributions.Exponential(
    torch.tensor({2}, {dtype = torch.float64}))
  local quantile = dist:icdf(half)
  assert_near(quantile:item(), math.log(2) / 2, 1e-12)
  assert_near(dist:cdf(quantile):item(), 0.5, 1e-12)
end)

test("Laplace quantile is piecewise", function()
  local dist = distributions.Laplace(
    torch.tensor({0}, {dtype = torch.float64}),
    torch.tensor({1}, {dtype = torch.float64}))
  local values = dist:icdf(torch.tensor({0.25, 0.75},
    {dtype = torch.float64}))
  assert_near(values:get(1), -math.log(2), 1e-12)
  assert_near(values:get(2), math.log(2), 1e-12)
end)

test("Gamma quantile inverts the CDF", function()
  local dist = distributions.Gamma(
    torch.tensor({2}, {dtype = torch.float64}),
    torch.tensor({1}, {dtype = torch.float64}))
  local quantile = dist:icdf(torch.tensor({0.8}, {dtype = torch.float64}))
  assert_near(dist:cdf(quantile):item(), 0.8, 1e-8)
end)

test("Chi2 quantile matches the Gamma median", function()
  local dist = distributions.Chi2(torch.tensor({2}, {dtype = torch.float64}))
  assert_near(dist:icdf(half):item(), 2 * math.log(2), 1e-8)
  local quantile = dist:icdf(torch.tensor({0.9}, {dtype = torch.float64}))
  assert_near(dist:cdf(quantile):item(), 0.9, 1e-8)
end)

test("quantiles preserve shapes and dtypes", function()
  local dist = distributions.Uniform(0, 1)
  local quantiles = torch.tensor({{0.25, 0.5}, {0.75, 0.9}},
    {dtype = torch.float64})
  local values = dist:icdf(quantiles)
  assert_shape(values, {2, 2})
  assert_eq(values:dtype(), "float64")
  local gamma = distributions.Gamma(
    torch.tensor({2}, {dtype = torch.float64}),
    torch.tensor({1}, {dtype = torch.float64}))
  assert_shape(gamma:icdf(quantiles), {2, 2})
end)

test("quantiles validate their probabilities", function()
  local uniform = distributions.Uniform(0, 1)
  assert_error(function()
    uniform:icdf(torch.tensor({-0.1}, {dtype = torch.float64}))
  end, "[0, 1]")
  local exponential = distributions.Exponential(1)
  assert_error(function()
    exponential:icdf(torch.tensor({1}, {dtype = torch.float64}))
  end, "[0, 1)")
  local gamma = distributions.Gamma(1, 1)
  assert_error(function()
    gamma:icdf(torch.tensor({1.5}, {dtype = torch.float64}))
  end, "[0, 1]")
end)
