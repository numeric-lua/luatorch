-- Distribution:expand for Binomial, FisherSnedecor, Kumaraswamy, VonMises,
-- RelaxedBernoulli.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Binomial:expand broadcasts count and probs", function()
  local expanded = d.Binomial(t(3), t(0.5)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("FisherSnedecor:expand broadcasts degrees of freedom", function()
  local expanded = d.FisherSnedecor(t(2), t(3)):expand({3})
  assert_shape(expanded:sample(), {3})
  assert_eq(expanded:sample():dtype(), "float64")
end)

test("Kumaraswamy:expand broadcasts concentrations", function()
  local expanded = d.Kumaraswamy(t(2), t(3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:mean(), {2, 2})
end)

test("VonMises:expand broadcasts loc and concentration", function()
  local expanded = d.VonMises(t(0), t(1)):expand({2})
  assert_shape(expanded:sample(), {2})
end)

test("RelaxedBernoulli:expand broadcasts temperature and probs", function()
  local expanded = d.RelaxedBernoulli(t(0.5), t(0.3)):expand({2, 2})
  assert_shape(expanded:sample(), {2, 2})
  assert_shape(expanded:log_prob(torch.full({2, 2}, 0.5)), {2, 2})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.FisherSnedecor(t({2, 2}), t({3, 3}))
  local expanded = dist:expand({4, 2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.df1, {4, 2})
  assert_shape(dist:sample(), {2})
end)

test("expand validates shape table and broadcastability", function()
  local dist = d.Binomial(t({3, 3}), t({0.5, 0.5}))
  assert_error(function() dist:expand(2) end, "shape table")
  assert_error(function() dist:expand({3}) end, "expand")
end)
