-- Binomial/NegativeBinomial CDFs, discrete quantiles, Multinomial covariance.

local torch = require("torch")
local distributions = require("torch.distributions")

local four = torch.tensor({4}, {dtype = torch.float64})
local half = torch.tensor({0.5}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})

test("Binomial cdf and quantile", function()
  local dist = distributions.Binomial(four, half)
  assert_near(dist:cdf(two):item(), 0.6875, 1e-12)
  assert_eq(dist:icdf(half):item(), 2)
  assert_eq(dist:cdf(torch.tensor({-1}, {dtype = torch.float64})):item(), 0)
  assert_eq(dist:cdf(torch.tensor({4}, {dtype = torch.float64})):item(), 1)
end)

test("NegativeBinomial cdf and quantile", function()
  local dist = distributions.NegativeBinomial(four, half)
  assert_near(dist:cdf(two):item(), 0.34375, 1e-12)
  assert_eq(dist:icdf(torch.tensor({0.5}, {dtype = torch.float64})):item(),
    4)
  assert_eq(dist:cdf(torch.tensor({-1}, {dtype = torch.float64})):item(), 0)
end)

test("Multinomial covariance is singular", function()
  local probs = torch.tensor({0.5, 0.5}, {dtype = torch.float64})
  local dist = distributions.Multinomial(four, probs)
  local covariance = dist:covariance()
  assert_eq(covariance:totable(), {{1, -1}, {-1, 1}})
  assert_near(covariance:get(1, 2), covariance:get(2, 1), 1e-12)
  assert_near(covariance:sum():item(), 0, 1e-12)
end)

test("discrete CDFs preserve shapes and dtypes", function()
  local values = torch.tensor({{0, 1}, {2, 3}}, {dtype = torch.float64})
  local binomial = distributions.Binomial(four, half)
  local cdf = binomial:cdf(values)
  assert_shape(cdf, {2, 2})
  assert_eq(cdf:dtype(), "float64")
  assert_shape(binomial:icdf(torch.tensor({{0.25, 0.5}, {0.75, 0.9}},
    {dtype = torch.float64})), {2, 2})
  local negative = distributions.NegativeBinomial(four, half)
  assert_shape(negative:cdf(values), {2, 2})
end)

test("discrete CDFs handle endpoints", function()
  local binomial = distributions.Binomial(four, half)
  assert_near(binomial:cdf(torch.tensor({0}, {dtype = torch.float64})):item(),
    1 / 16, 1e-12)
  assert_near(binomial:cdf(torch.tensor({3}, {dtype = torch.float64})):item(),
    15 / 16, 1e-12)
  assert_eq(binomial:icdf(torch.tensor({0}, {dtype = torch.float64})):item(), 0)
end)

test("quantiles are monotone", function()
  local dist = distributions.Binomial(four, torch.tensor({0.3},
    {dtype = torch.float64}))
  local low = dist:icdf(torch.tensor({0.1}, {dtype = torch.float64})):item()
  local high = dist:icdf(torch.tensor({0.9}, {dtype = torch.float64})):item()
  assert_true(low <= high)
end)

test("discrete CDFs validate probabilities", function()
  local dist = distributions.Binomial(four, half)
  assert_error(function() dist:icdf(torch.tensor({1.2})) end, "[0, 1]")
  local negative = distributions.NegativeBinomial(four, half)
  assert_error(function() negative:icdf(torch.tensor({-0.1})) end, "[0, 1]")
  assert_error(function()
    distributions.Multinomial(four, torch.tensor({{0.5, 0.5}})):covariance()
  end, "1-D")
end)
