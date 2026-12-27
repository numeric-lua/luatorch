-- Distribution:expand for GeneralizedPareto, InverseGamma, Multinomial,
-- RelaxedOneHotCategorical, LogisticNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("GeneralizedPareto:expand broadcasts parameters", function()
  local expanded = d.GeneralizedPareto(t(0), t(1), t(0.5)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("InverseGamma:expand broadcasts concentration and rate", function()
  local expanded = d.InverseGamma(t(3), t(2)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_eq(expanded:sample():dtype(), "float64")
end)

test("Multinomial:expand broadcasts count and probs", function()
  local expanded = d.Multinomial(t(3), t({0.3, 0.7})):expand({2})
  local sample = expanded:sample()
  assert_shape(sample, {2, 2})
  assert_true(sample:sum(2):allclose(t({3, 3}), 1e-9, 1e-9))
end)

test("RelaxedOneHotCategorical:expand broadcasts temperature/probs", function()
  local expanded = d.RelaxedOneHotCategorical(t(0.5),
    t({0.3, 0.7})):expand({2})
  assert_shape(expanded:sample(), {2, 2})
end)

test("LogisticNormal:expand broadcasts loc and scale", function()
  local expanded = d.LogisticNormal(t({0, 0}), t({1, 1})):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2, 3})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.InverseGamma(t({3, 3}), t({2, 2}))
  local expanded = dist:expand({4, 2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.rate, {4, 2})
  assert_shape(dist:sample(), {2})
end)

test("expand validates shape table and broadcastability", function()
  local dist = d.InverseGamma(t({3, 3}), t({2, 2}))
  assert_error(function() dist:expand(2) end, "shape table")
  assert_error(function() dist:expand({3}) end, "expand")
end)
