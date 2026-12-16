-- Additional KL divergence branches.

local torch = require("torch")
local distributions = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("ContinuousBernoulli KL is nonnegative and zero on self", function()
  local p = distributions.ContinuousBernoulli(t({0.3}))
  local q = distributions.ContinuousBernoulli(t({0.6}))
  assert_near(distributions.kl_divergence(p, p):item(), 0, 1e-10)
  assert_true(distributions.kl_divergence(p, q):item() > 0)
end)

test("Binomial KL equals total_count times Bernoulli KL", function()
  local count = torch.tensor({5})
  local pp, qp = t({0.3}), t({0.6})
  local p = distributions.Binomial(count, pp)
  local q = distributions.Binomial(count, qp)
  local bernoulli = distributions.kl_divergence(
    distributions.Bernoulli(pp), distributions.Bernoulli(qp))
  assert_near(distributions.kl_divergence(p, q):item(),
    bernoulli:mul(5):item(), 1e-10)
end)

test("Binomial KL requires equal total_count", function()
  local p = distributions.Binomial(torch.tensor({5}), t({0.3}))
  local q = distributions.Binomial(torch.tensor({6}), t({0.6}))
  assert_error(function() distributions.kl_divergence(p, q) end,
    "equal Binomial")
end)

test("Multinomial KL equals total_count times Categorical KL", function()
  local probs = { t({0.3, 0.7}), t({0.5, 0.5}) }
  local p = distributions.Multinomial(torch.tensor({5}), probs[1])
  local q = distributions.Multinomial(torch.tensor({5}), probs[2])
  local categorical = distributions.kl_divergence(
    distributions.Categorical(probs[1]), distributions.Categorical(probs[2]))
  assert_near(distributions.kl_divergence(p, q):item(),
    categorical:mul(5):item(), 1e-10)
end)

test("OneHotCategorical KL matches Categorical KL", function()
  local probs1, probs2 = t({0.3, 0.7}), t({0.5, 0.5})
  local one_hot = distributions.kl_divergence(
    distributions.OneHotCategorical(probs1),
    distributions.OneHotCategorical(probs2))
  local categorical = distributions.kl_divergence(
    distributions.Categorical(probs1), distributions.Categorical(probs2))
  assert_near(one_hot:item(), categorical:item(), 1e-10)
end)

test("Uniform KL checks support containment", function()
  assert_near(distributions.kl_divergence(
    distributions.Uniform(0, 1), distributions.Uniform(0, 2)):item(),
    math.log(2), 1e-6)
  assert_eq(distributions.kl_divergence(
    distributions.Uniform(0, 2), distributions.Uniform(0, 1)):item(),
    math.huge)
  assert_eq(distributions.kl_divergence(
    distributions.Uniform(0, 2), distributions.Uniform(0.5, 1.5)):item(),
    math.huge)
end)

test("KL still rejects mixed families", function()
  assert_error(function()
    distributions.kl_divergence(distributions.Uniform(0, 1),
      distributions.Normal(0, 1))
  end, "same family")
end)
