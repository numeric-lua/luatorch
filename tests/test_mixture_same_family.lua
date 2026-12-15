-- MixtureSameFamily over Categorical mixtures.

local torch = require("torch")
local distributions = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

local function make_mixture()
  local mixture = distributions.Categorical(t({0.25, 0.75}))
  local component = distributions.Normal(t({-1, 1}), t({1, 1}))
  return distributions.MixtureSameFamily(mixture, component), component,
    mixture
end

test("Normal exposes variance", function()
  local normal = distributions.Normal(t({2}), t({3}))
  assert_eq(normal:variance():item(), 9)
end)

test("MixtureSameFamily validates inputs", function()
  local component = distributions.Normal(t({0, 1}), t({1, 1}))
  local mixture = distributions.Categorical(t({0.5, 0.5}))
  assert_error(function()
    distributions.MixtureSameFamily(nil, component)
  end, "mixture")
  assert_error(function()
    distributions.MixtureSameFamily(component, component)
  end, "Categorical")
end)

test("MixtureSameFamily mean and variance", function()
  local dist = make_mixture()
  assert_near(dist:mean():item(), 0.5, 1e-12)
  assert_near(dist:variance():item(), 1.75, 1e-12)
end)

test("MixtureSameFamily samples from a component", function()
  local dist = make_mixture()
  local sample = dist:sample()
  assert_eq(sample:dim(), 0)
  assert_true(sample:item() == sample:item())
end)

test("MixtureSameFamily log_prob matches manual mixture", function()
  local dist, component, mixture = make_mixture()
  local x = t({0})
  local expected = component:log_prob(t({0, 0})):add(
    mixture.probs:clamp_min(1e-20):log()):logsumexp(1)
  assert_near(dist:log_prob(x):item(), expected:item(), 1e-12)
end)

test("MixtureSameFamily handles batched mixtures", function()
  local mixture = distributions.Categorical(t({{0.5, 0.5}, {0.25, 0.75}}))
  local component = distributions.Normal(t({{-1, 1}, {0, 2}}),
    t({{1, 1}, {1, 1}}))
  local dist = distributions.MixtureSameFamily(mixture, component)
  local x = t({0, 1})
  assert_shape(dist:log_prob(x), {2})
  assert_shape(dist:mean(), {2})
  assert_shape(dist:variance(), {2})
  assert_shape(dist:sample(), {2})
end)

test("MixtureSameFamily rejects explicit sample shapes", function()
  local dist = make_mixture()
  assert_error(function() dist:sample({2}) end, "explicit shape")
end)
