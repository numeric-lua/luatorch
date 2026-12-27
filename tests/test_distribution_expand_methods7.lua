-- Distribution:expand for Categorical, OneHotCategorical, StraightThrough,
-- Dirichlet, and ExpRelaxedCategorical, plus batched Dirichlet support.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Categorical:expand broadcasts probs preserving K", function()
  local expanded = d.Categorical(t({0.3, 0.7})):expand({2})
  assert_shape(expanded.probs, {2, 2})
  assert_shape(expanded:sample(), {2})
end)

test("OneHotCategorical:expand broadcasts probs preserving K", function()
  local expanded = d.OneHotCategorical(t({0.3, 0.7})):expand({2})
  assert_shape(expanded:sample(), {2, 2})
end)

test("OneHotCategoricalStraightThrough:expand delegates", function()
  local expanded = d.OneHotCategoricalStraightThrough(
    t({0.3, 0.7})):expand({2})
  assert_shape(expanded:sample(), {2, 2})
  assert_near(expanded:mean():sum(-1):mean():item(), 1, 1e-6)
end)

test("Dirichlet:expand supports batched concentration", function()
  local expanded = d.Dirichlet(t({1, 2, 3})):expand({2})
  local sample = expanded:sample()
  assert_shape(sample, {2, 3})
  assert_shape(expanded:mean(), {2, 3})
  assert_shape(expanded:log_prob(torch.full({2, 3}, 0.5,
    { dtype = torch.float64 })), {2})
  assert_shape(expanded:entropy(), {2})
end)

test("ExpRelaxedCategorical:expand broadcasts probs and temperature", function()
  local expanded = d.ExpRelaxedCategorical(t(0.5),
    t({0.3, 0.7})):expand({2})
  assert_shape(expanded:sample(), {2, 2})
end)

test("expanded distributions preserve dtypes and original params", function()
  local dist = d.Dirichlet(t({1, 2, 3}))
  local expanded = dist:expand({2})
  assert_eq(expanded:sample():dtype(), "float64")
  assert_shape(expanded.concentration, {2, 3})
  assert_shape(dist:sample(), {3})
  local categorical = d.Categorical(t({0.3, 0.7}))
  assert_shape(categorical.probs, {2})
end)

test("expand validates shape tables and constructor limits", function()
  local cat = d.Categorical(t({0.3, 0.7}))
  assert_error(function() cat:expand(2) end, "shape table")
  assert_error(function() cat:expand({2, 2}) end, "1-D or 2-D")
  local dirichlet = d.Dirichlet(t({1, 2, 3}))
  assert_error(function() dirichlet:expand(2) end, "shape table")
end)
