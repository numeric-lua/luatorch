-- Wishart/MVN/LowRank/Kumaraswamy mode and Independent enumerate_support.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Wishart mode scales covariance by df-p-1", function()
  local scale = t({{2, 0}, {0, 3}})
  local dist = d.Wishart(t(4), scale)
  local mode = dist:mode()
  assert_near(mode:get(1, 1), 2, 1e-12)
  assert_near(mode:get(2, 2), 3, 1e-12)
  local invalid = d.Wishart(t(3), scale):mode()
  assert_true(invalid:isnan():all():item())
end)

test("MultivariateNormal mode returns loc", function()
  local loc = t({1, 2})
  local dist = d.MultivariateNormal(loc, torch.eye(2,
    { dtype = torch.float64 }))
  assert_eq(dist:mode():totable(), {1, 2})
end)

test("LowRankMultivariateNormal mode returns loc", function()
  local loc = t({1, 2})
  local dist = d.LowRankMultivariateNormal(loc, t({{1}, {2}}), t({1, 1}))
  assert_eq(dist:mode():totable(), {1, 2})
end)

test("Kumaraswamy mode follows closed-form formula", function()
  local dist = d.Kumaraswamy(t(2), t(3))
  assert_near(dist:mode():item(), 1 / math.sqrt(5), 1e-12)
  local batched = d.Kumaraswamy(t({2, 3}), t({3, 2}))
  assert_shape(batched:mode(), {2})
  assert_near(batched:mode():get(1), 1 / math.sqrt(5), 1e-12)
end)

test("Kumaraswamy mode is nan when concentrations <= 1", function()
  local dist = d.Kumaraswamy(t(2), t(0.5))
  assert_true(dist:mode():isnan():item())
end)

test("Independent enumerate_support delegates when ndims is zero", function()
  local base = d.Categorical(t({0.2, 0.3, 0.5}))
  local dist = d.Independent(base, 0)
  local support = dist:enumerate_support()
  assert_shape(support, {3})
  assert_near(support:get(1), 1, 1e-12)
  assert_near(support:get(3), 3, 1e-12)
end)

test("Independent enumerate_support rejects reinterpreted dims", function()
  local base = d.Bernoulli(t({0.3, 0.7}))
  local dist = d.Independent(base, 1)
  assert_error(function() dist:enumerate_support() end, "cartesian product")
end)
