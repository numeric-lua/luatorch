-- Beta, StudentT, and FisherSnedecor CDF/quantile support.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local half = torch.tensor({0.5}, {dtype = torch.float64})

test("Beta uniform CDF and quantile", function()
  local dist = distributions.Beta(one, one)
  assert_near(dist:cdf(half):item(), 0.5, 1e-10)
  assert_near(dist:icdf(half):item(), 0.5, 1e-10)
  assert_near(dist:cdf(torch.tensor({0.25}, {dtype = torch.float64})):item(),
    0.25, 1e-10)
end)

test("Beta non-uniform CDF is monotone", function()
  local dist = distributions.Beta(torch.tensor({2}, {dtype = torch.float64}),
    torch.tensor({3}, {dtype = torch.float64}))
  local low = dist:cdf(torch.tensor({0.25}, {dtype = torch.float64})):item()
  local high = dist:cdf(torch.tensor({0.75}, {dtype = torch.float64})):item()
  assert_true(low > 0 and low < high and high < 1)
  local quantile = dist:icdf(torch.tensor({0.5}, {dtype = torch.float64}))
  assert_true(quantile:item() > 0.25 and quantile:item() < 0.75)
end)

test("StudentT CDF is symmetric", function()
  local dist = distributions.StudentT(
    torch.tensor({3}, {dtype = torch.float64}))
  assert_near(dist:cdf(torch.tensor({0}, {dtype = torch.float64})):item(),
    0.5, 1e-10)
  local positive = dist:cdf(one):item()
  local negative = dist:cdf(torch.tensor({-1}, {dtype = torch.float64}))
    :item()
  assert_near(positive + negative, 1, 1e-8)
  assert_near(positive, 0.8045, 1e-4)
end)

test("StudentT quantile inverts the CDF", function()
  local dist = distributions.StudentT(
    torch.tensor({5}, {dtype = torch.float64}))
  local quantile = dist:icdf(torch.tensor({0.9}, {dtype = torch.float64}))
  local restored = dist:cdf(quantile)
  assert_near(restored:item(), 0.9, 1e-8)
end)

test("FisherSnedecor CDF", function()
  local five = torch.tensor({5}, {dtype = torch.float64})
  local dist = distributions.FisherSnedecor(five, five)
  assert_near(dist:cdf(one):item(), 0.5, 1e-8)
  local low = dist:cdf(torch.tensor({0.5}, {dtype = torch.float64})):item()
  local high = dist:cdf(torch.tensor({2}, {dtype = torch.float64})):item()
  assert_true(low < 0.5 and high > 0.5)
end)

test("CDFs preserve shapes and dtypes", function()
  local dist = distributions.Beta(one, one)
  local values = torch.tensor({{0.25, 0.5}, {0.75, 0.9}},
    {dtype = torch.float64})
  local cdf = dist:cdf(values)
  assert_shape(cdf, {2, 2})
  assert_eq(cdf:dtype(), "float64")
  local quantiles = dist:icdf(values)
  assert_shape(quantiles, {2, 2})
end)

test("CDFs handle tails", function()
  local dist = distributions.Beta(one, one)
  assert_near(dist:cdf(torch.tensor({0}, {dtype = torch.float64})):item(),
    0, 1e-12)
  assert_near(dist:cdf(torch.tensor({1}, {dtype = torch.float64})):item(),
    1, 1e-12)
  local student = distributions.StudentT(one)
  assert_true(student:cdf(torch.tensor({-5}, {dtype = torch.float64}))
    :item() < 0.1)
end)
