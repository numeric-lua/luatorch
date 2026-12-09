-- KL divergence for Dirichlet, Wishart, Weibull, Pareto, and Rademacher.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})

test("Dirichlet KL divergence", function()
  local first = distributions.Dirichlet(
    torch.tensor({1, 1}, {dtype = torch.float64}))
  local second = distributions.Dirichlet(
    torch.tensor({2, 2}, {dtype = torch.float64}))
  assert_near(distributions.kl_divergence(first, second):item(), 3.7918, 1e-4)
end)

test("Wishart KL divergence vanishes for equal parameters", function()
  local scale = torch.eye(2, 2, {dtype = torch.float64})
  local first = distributions.Wishart(
    torch.tensor({4}, {dtype = torch.float64}), scale)
  local second = distributions.Wishart(
    torch.tensor({4}, {dtype = torch.float64}), scale)
  assert_near(distributions.kl_divergence(first, second):item(), 0, 1e-12)
end)

test("Weibull KL divergence", function()
  local first = distributions.Weibull(one, one)
  local second = distributions.Weibull(two, one)
  assert_near(distributions.kl_divergence(first, second):item(),
    math.log(2) - 0.5, 1e-12)
end)

test("Pareto KL divergence", function()
  local first = distributions.Pareto(one,
    torch.tensor({3}, {dtype = torch.float64}))
  local second = distributions.Pareto(one, two)
  assert_near(distributions.kl_divergence(first, second):item(),
    math.log(1.5) - 1 + 2 / 3, 1e-12)
end)

test("Rademacher KL divergence is zero", function()
  assert_near(distributions.kl_divergence(distributions.Rademacher(),
    distributions.Rademacher()):item(), 0, 1e-12)
end)

test("new KL divergences are non-negative", function()
  local value = distributions.kl_divergence(
    distributions.Weibull(one, one), distributions.Weibull(two, one))
  assert_true(value:item() >= 0)
  assert_eq(value:dtype(), "float64")
  local dirichlet = distributions.kl_divergence(
    distributions.Dirichlet(torch.tensor({1, 1}, {dtype = torch.float64})),
    distributions.Dirichlet(torch.tensor({2, 2}, {dtype = torch.float64})))
  assert_true(dirichlet:item() >= 0)
end)

test("KL divergence rejects mixed families", function()
  assert_error(function()
    distributions.kl_divergence(distributions.Weibull(one, one),
      distributions.Pareto(one, one))
  end, "same family")
end)
