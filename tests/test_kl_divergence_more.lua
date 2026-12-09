-- KL divergence for Exponential, Laplace, Poisson, Gamma, and Beta.

local torch = require("torch")
local distributions = require("torch.distributions")

local one = torch.tensor({1}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})

test("Exponential KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.Exponential(one), distributions.Exponential(two))
  assert_near(value:item(), math.log(0.5) + 1, 1e-12)
end)

test("Laplace KL divergence", function()
  local zero = torch.tensor({0}, {dtype = torch.float64})
  local value = distributions.kl_divergence(
    distributions.Laplace(zero, one), distributions.Laplace(one, two))
  local expected = math.log(2) + 0.5 + 0.5 * math.exp(-0.5) - 1
  assert_near(value:item(), expected, 1e-12)
end)

test("Poisson KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.Poisson(one), distributions.Poisson(two))
  assert_near(value:item(), 1 + math.log(0.5), 1e-12)
end)

test("Gamma KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.Gamma(one, one), distributions.Gamma(two, two))
  assert_near(value:item(), 0.1909213, 1e-6)
end)

test("Beta KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.Beta(one, one), distributions.Beta(two, two))
  assert_near(value:item(), 0.2082405, 1e-6)
end)

test("KL divergence is non-negative and preserves dtypes", function()
  local value = distributions.kl_divergence(
    distributions.Gamma(one, one), distributions.Gamma(two, two))
  assert_true(value:item() >= 0)
  assert_eq(value:dtype(), "float64")
  local same = distributions.kl_divergence(
    distributions.Beta(one, one), distributions.Beta(one, one))
  assert_near(same:item(), 0, 1e-12)
end)

test("KL divergence validates families", function()
  assert_error(function()
    distributions.kl_divergence(distributions.Normal(0, 1),
      distributions.Exponential(1))
  end, "same family")
end)
