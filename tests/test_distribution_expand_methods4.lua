-- Distribution:expand for Chi2, Geometric, NegativeBinomial, Poisson,
-- ContinuousBernoulli.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Chi2:expand broadcasts df", function()
  local expanded = d.Chi2(t(3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("Geometric:expand broadcasts probs", function()
  local expanded = d.Geometric(t(0.5)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_eq(expanded:sample():dtype(), "float64")
end)

test("NegativeBinomial:expand broadcasts count and probs", function()
  local expanded = d.NegativeBinomial(t(2), t(0.5)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("Poisson:expand broadcasts rate", function()
  local expanded = d.Poisson(t(2)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_shape(expanded:log_prob(torch.ones(3)), {3})
end)

test("ContinuousBernoulli:expand broadcasts probs", function()
  local expanded = d.ContinuousBernoulli(t(0.3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:log_prob(torch.full({2, 2}, 0.5)), {2, 2})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.NegativeBinomial(t({2, 2}), t({0.5, 0.5}))
  local expanded = dist:expand({4, 2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.total_count, {4, 2})
  assert_shape(dist:sample(), {2})
end)

test("expand validates shape table and broadcastability", function()
  local dist = d.Poisson(t({1, 2}))
  assert_error(function() dist:expand(2) end, "shape table")
  assert_error(function() dist:expand({3}) end, "expand")
end)
