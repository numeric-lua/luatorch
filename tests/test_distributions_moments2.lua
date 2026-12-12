-- Standard deviations, Dirichlet covariance, and Wishart entropy.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})

test("Gamma and Chi2 standard deviations", function()
  local gamma = distributions.Gamma(two, one)
  assert_near(gamma:stddev():item(), math.sqrt(2), 1e-12)
  assert_near(gamma:stddev():item(), math.sqrt(gamma:variance():item()),
    1e-12)
  local chi = distributions.Chi2(two)
  assert_near(chi:stddev():item(), 2, 1e-12)
end)

test("Beta standard deviation", function()
  local beta = distributions.Beta(one, one)
  assert_near(beta:stddev():item(), math.sqrt(1 / 12), 1e-12)
  local general = distributions.Beta(torch.tensor({2}, {dtype = torch.float64}),
    torch.tensor({3}, {dtype = torch.float64}))
  assert_near(general:stddev():item(),
    math.sqrt(general:variance():item()), 1e-12)
end)

test("Dirichlet covariance is symmetric and singular", function()
  local dist = distributions.Dirichlet(
    torch.tensor({1, 1}, {dtype = torch.float64}))
  local covariance = dist:covariance()
  assert_shape(covariance, {2, 2})
  assert_near(covariance:get(1, 1), 1 / 12, 1e-12)
  assert_near(covariance:get(1, 2), -1 / 12, 1e-12)
  assert_near(covariance:get(1, 2), covariance:get(2, 1), 1e-12)
  assert_near(covariance:sum():item(), 0, 1e-12)
end)

test("Wishart entropy is positive", function()
  local covariance = torch.tensor({{1, 0}, {0, 2}},
    {dtype = torch.float64})
  local dist = distributions.Wishart(
    torch.tensor({4}, {dtype = torch.float64}), covariance)
  assert_true(dist:entropy():item() > 0)
  assert_near(dist:entropy():item(), 6.59161, 1e-4)
end)

test("new moments preserve shapes and dtypes", function()
  local parameter = torch.tensor({{1, 2}}, {dtype = torch.float64})
  assert_shape(distributions.Gamma(parameter, parameter):stddev(), {1, 2})
  assert_shape(distributions.Chi2(parameter):stddev(), {1, 2})
  assert_eq(distributions.Beta(parameter, parameter):stddev():dtype(),
    "float64")
  local dirichlet = distributions.Dirichlet(
    torch.tensor({1, 2, 3}, {dtype = torch.float64}))
  assert_shape(dirichlet:covariance(), {3, 3})
end)

test("Dirichlet covariance matches the variance diagonal", function()
  local dist = distributions.Dirichlet(
    torch.tensor({2, 3}, {dtype = torch.float64}))
  local covariance = dist:covariance()
  for i = 1, 2 do
    assert_near(covariance:get(i, i), dist:variance():get(i), 1e-12)
  end
end)

test("new moments validate their distributions", function()
  assert_error(function()
    distributions.Gamma(torch.tensor({0}), one)
  end, "positive")
  assert_error(function()
    distributions.Dirichlet(torch.tensor({1, 0}))
  end, "positive")
end)
