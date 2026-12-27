-- Metadata for GeneralizedPareto, LowRankMultivariateNormal,
-- ExpRelaxedCategorical, Independent, MixtureSameFamily.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("GeneralizedPareto support and shapes", function()
  local dist = d.GeneralizedPareto(t(0), t(1), t(0))
  assert_eq(dist:batch_shape(), {})
  assert_eq(#dist:event_shape(), 0)
  assert_eq(dist:support():check(t({0, 1})):totable(), {true, true})
  assert_eq(dist:support():check(t({-1})):totable(), {false})
end)

test("LowRankMultivariateNormal support and shapes", function()
  local dist = d.LowRankMultivariateNormal(t({0, 0}), t({{1}, {2}}),
    t({1, 1}))
  assert_true(dist:support() == d.constraints.real_vector)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("ExpRelaxedCategorical support and shapes", function()
  local dist = d.ExpRelaxedCategorical(t(0.5), t({0.3, 0.7}))
  assert_true(dist:support() == d.constraints.real_vector)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("Independent derives metadata from base", function()
  local base = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.Independent(base, 1)
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {2})
end)

test("MixtureSameFamily derives support and shapes", function()
  local mixture = d.Categorical(t({0.5, 0.5}))
  local component = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.MixtureSameFamily(mixture, component)
  assert_true(dist:support() == d.constraints.real)
  assert_eq(dist:batch_shape(), {})
  assert_eq(dist:event_shape(), {})
end)

test("batched mixture metadata keeps batch dimension", function()
  local mixture = d.Categorical(t({{0.5, 0.5}, {0.2, 0.8}}))
  local component = d.Normal(t({{0, 1}, {2, 3}}), t({{1, 1}, {1, 1}}))
  local dist = d.MixtureSameFamily(mixture, component)
  assert_eq(dist:batch_shape(), {2})
end)

test("metadata returns fresh tables", function()
  local dist = d.LowRankMultivariateNormal(t({0, 0}), t({{1}, {2}}),
    t({1, 1}))
  local event = dist:event_shape()
  event[1] = 99
  assert_eq(dist:event_shape()[1], 2)
end)
