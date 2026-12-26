-- Distribution:expand for Beta, Gamma, Gumbel, Cauchy, LogNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Beta:expand broadcasts concentrations", function()
  local expanded = d.Beta(t(2), t(3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("Gamma:expand broadcasts concentration and rate", function()
  local expanded = d.Gamma(t(2), t(1)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_eq(expanded:sample():dtype(), "float64")
end)

test("Gumbel:expand broadcasts loc and scale", function()
  local expanded = d.Gumbel(t(0), t(1)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:entropy(), {2, 2})
end)

test("Cauchy:expand broadcasts loc and scale", function()
  local expanded = d.Cauchy(t(0), t(1)):expand({3})
  assert_shape(expanded:sample(), {3})
end)

test("LogNormal:expand broadcasts loc and scale", function()
  local expanded = d.LogNormal(t(0), t(1)):expand({2, 3})
  assert_shape(expanded:sample(), {2, 3})
  assert_shape(expanded:log_prob(torch.ones(2, 3)), {2, 3})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.Beta(t({2, 3}), t({1, 1}))
  local expanded = dist:expand({4, 2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.concentration1, {4, 2})
  assert_shape(dist:sample(), {2})
end)

test("expand validates shape table and broadcastability", function()
  local dist = d.Gamma(t({2, 3}), t({1, 1}))
  assert_error(function() dist:expand(2) end, "shape table")
  assert_error(function() dist:expand({3}) end, "expand")
end)
