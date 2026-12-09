-- KL divergence for LogNormal, HalfNormal, Chi2, Geometric, and
-- LowRankMultivariateNormal.

local torch = require("torch")
local distributions = require("torch.distributions")

local zero = torch.tensor({0}, {dtype = torch.float64})
local one = torch.tensor({1}, {dtype = torch.float64})
local two = torch.tensor({2}, {dtype = torch.float64})

test("LogNormal KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.LogNormal(zero, one),
    distributions.LogNormal(zero, two))
  assert_near(value:item(), math.log(2) - 3 / 8, 1e-12)
end)

test("HalfNormal KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.HalfNormal(one), distributions.HalfNormal(two))
  assert_near(value:item(), math.log(2) - 3 / 8, 1e-12)
end)

test("Chi2 KL divergence matches Gamma", function()
  local value = distributions.kl_divergence(
    distributions.Chi2(one), distributions.Chi2(two))
  assert_near(value:item(), 0.4093901, 1e-6)
end)

test("Geometric KL divergence", function()
  local value = distributions.kl_divergence(
    distributions.Geometric(torch.tensor({0.5}, {dtype = torch.float64})),
    distributions.Geometric(torch.tensor({0.25}, {dtype = torch.float64})))
  assert_near(value:item(), math.log(2) + math.log(2 / 3), 1e-12)
end)

test("LowRankMultivariateNormal KL delegates to its dense base", function()
  local loc = torch.tensor({0, 0}, {dtype = torch.float64})
  local factor = torch.tensor({{1}, {0}}, {dtype = torch.float64})
  local diagonal = torch.tensor({1, 2}, {dtype = torch.float64})
  local first = distributions.LowRankMultivariateNormal(loc, factor, diagonal)
  local second = distributions.LowRankMultivariateNormal(loc, factor, diagonal)
  assert_near(distributions.kl_divergence(first, first):item(), 0, 1e-12)
  assert_near(distributions.kl_divergence(first, second):item(), 0, 1e-12)
end)

test("new KL divergences are non-negative", function()
  local value = distributions.kl_divergence(
    distributions.LogNormal(zero, one),
    distributions.LogNormal(zero, two))
  assert_true(value:item() >= 0)
  assert_eq(value:dtype(), "float64")
end)

test("KL divergence still rejects mixed families", function()
  assert_error(function()
    distributions.kl_divergence(distributions.LogNormal(zero, one),
      distributions.HalfNormal(one))
  end, "same family")
end)
