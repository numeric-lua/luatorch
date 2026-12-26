-- Distribution:expand for HalfNormal, HalfCauchy, Weibull, Pareto, StudentT.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("HalfNormal:expand broadcasts scale", function()
  local expanded = d.HalfNormal(t(1)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("HalfCauchy:expand broadcasts scale", function()
  local expanded = d.HalfCauchy(t(1)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_eq(expanded:sample():dtype(), "float64")
end)

test("Weibull:expand broadcasts scale and concentration", function()
  local expanded = d.Weibull(t(1), t(2)):expand({2, 3})
  assert_shape(expanded:sample(), {2, 3})
  assert_shape(expanded:mean(), {2, 3})
end)

test("Pareto:expand broadcasts scale and alpha", function()
  local expanded = d.Pareto(t(1), t(2)):expand({2})
  assert_shape(expanded:sample(), {2})
  assert_shape(expanded:log_prob(torch.ones(2)), {2})
end)

test("StudentT:expand broadcasts df", function()
  local expanded = d.StudentT(t(3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.Weibull(t({1, 2}), t({2, 2}))
  local expanded = dist:expand({4, 2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.scale, {4, 2})
  assert_shape(dist:sample(), {2})
end)

test("expand validates shape table and broadcastability", function()
  local dist = d.Pareto(t({1, 2}), t({2, 2}))
  assert_error(function() dist:expand(2) end, "shape table")
  assert_error(function() dist:expand({3}) end, "expand")
end)
