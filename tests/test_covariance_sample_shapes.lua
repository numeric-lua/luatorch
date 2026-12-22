-- Covariance methods and remaining explicit sample shapes.

local torch = require("torch")
local distributions = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("MultivariateNormal covariance", function()
  local covariance = t({{2, 1}, {1, 3}})
  local dist = distributions.MultivariateNormal(t({0, 0}), covariance)
  assert_true(dist:covariance():allclose(covariance))
end)

test("LowRankMultivariateNormal covariance matches factor + diag", function()
  local factor = t({{1}, {2}})
  local diag = t({3, 4})
  local dist = distributions.LowRankMultivariateNormal(t({0, 0}), factor, diag)
  local expected = factor:mm(factor:t()):add(torch.diag(diag))
  assert_true(dist:covariance():allclose(expected))
end)

test("LowRankMultivariateNormal sample shape", function()
  local dist = distributions.LowRankMultivariateNormal(t({0, 0}),
    t({{1}, {2}}), t({3, 4}))
  local sample = dist:sample({2, 3})
  assert_shape(sample, {2, 3, 2})
end)

test("MixtureSameFamily sample shape", function()
  local mixture = distributions.Categorical(t({0.25, 0.75}))
  local component = distributions.Normal(t({-1, 1}), t({1, 1}))
  local dist = distributions.MixtureSameFamily(mixture, component)
  local sample = dist:sample({3})
  assert_shape(sample, {3})
  local scalar = dist:sample(2)
  assert_shape(scalar, {2})
end)

test("LKJCholesky batched sample with shape", function()
  local dist = distributions.LKJCholesky(3, t({1, 2}))
  local sample = dist:sample({2})
  assert_shape(sample, {2, 2, 3, 3})
end)

test("new sample shapes validate arguments", function()
  local low_rank = distributions.LowRankMultivariateNormal(t({0, 0}),
    t({{1}, {2}}), t({3, 4}))
  assert_error(function() low_rank:sample("bad") end, "number or table")
  local mixture = distributions.Categorical(t({{0.5, 0.5}, {0.5, 0.5}}))
  local component = distributions.Normal(t({{-1, 1}, {-1, 1}}),
    t({{1, 1}, {1, 1}}))
  local batched = distributions.MixtureSameFamily(mixture, component)
  assert_shape(batched:sample({2}), {2, 2})
  assert_error(function() batched:sample("bad") end, "number or table")
end)

test("LKJCholesky sample shape validation", function()
  local dist = distributions.LKJCholesky(2, t(1))
  assert_error(function() dist:sample("bad") end, "number or table")
end)
