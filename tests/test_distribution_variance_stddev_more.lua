-- Bernoulli variance/stddev, Multinomial/Mixture stddev, Independent variance.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Bernoulli variance and stddev", function()
  local dist = d.Bernoulli(t(0.3))
  assert_near(dist:variance():item(), 0.21, 1e-12)
  assert_near(dist:stddev():item(), math.sqrt(0.21), 1e-12)
end)

test("Bernoulli variance broadcasts probs", function()
  local dist = d.Bernoulli(t({0.2, 0.5}))
  assert_near(dist:variance():get(1), 0.16, 1e-12)
  assert_near(dist:variance():get(2), 0.25, 1e-12)
end)

test("Multinomial stddev matches sqrt variance", function()
  local dist = d.Multinomial(t(3), t({0.3, 0.7}))
  assert_true(dist:stddev():allclose(dist:variance():sqrt(), 1e-12, 1e-12))
end)

test("MixtureSameFamily stddev matches sqrt variance", function()
  local mixture = d.Categorical(t({0.5, 0.5}))
  local component = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.MixtureSameFamily(mixture, component)
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Independent variance delegates to base", function()
  local base = d.Normal(t({0, 1}), t({1, 2}))
  local dist = d.Independent(base, 1)
  assert_true(dist:variance():allclose(t({1, 4}), 1e-12, 1e-12))
end)

test("new moments preserve shapes and dtypes", function()
  assert_shape(d.Bernoulli(t({0.2, 0.5})):stddev(), {2})
  assert_eq(d.Bernoulli(t(0.3)):variance():dtype(), "float64")
  assert_shape(d.Independent(d.Normal(t({0, 1}), t({1, 2})), 1):variance(),
    {2})
end)

test("Independent variance validates base support", function()
  local base = { log_prob = function() end }
  local dist = d.Independent(setmetatable(base, {}), 1)
  assert_error(function() dist:variance() end, "no variance")
end)
