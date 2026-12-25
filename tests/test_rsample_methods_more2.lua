-- More rsample aliases: Exponential, HalfCauchy, relaxed categoricals.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Exponential:rsample returns non-negative samples", function()
  local sample = d.Exponential(t(2)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() >= 0)
end)

test("HalfCauchy:rsample returns samples", function()
  local sample = d.HalfCauchy(t(1)):rsample({2})
  assert_shape(sample, {2})
  assert_eq(sample:dtype(), "float64")
end)

test("RelaxedBernoulli:rsample returns samples in (0, 1)", function()
  local dist = d.RelaxedBernoulli(t(0.5), t(0.3))
  local sample = dist:rsample({4})
  assert_shape(sample, {4})
  assert_true(sample:min():item() > 0)
  assert_true(sample:max():item() < 1)
end)

test("RelaxedOneHotCategorical:rsample returns simplex samples", function()
  local dist = d.RelaxedOneHotCategorical(t(0.5), t({0.3, 0.7}))
  local sample = dist:rsample()
  assert_shape(sample, {2})
  assert_near(sample:sum():item(), 1, 1e-6)
end)

test("ExpRelaxedCategorical:rsample matches shape", function()
  local dist = d.ExpRelaxedCategorical(t(0.5), t({0.3, 0.7}))
  local sample = dist:rsample()
  assert_shape(sample, {2})
end)

test("relaxed rsample preserves dtype", function()
  local sample = d.RelaxedBernoulli(t(0.5), t(0.3)):rsample({2})
  assert_eq(sample:dtype(), "float64")
end)

test("new rsample methods validate shapes", function()
  local dist = d.Exponential(t(1))
  assert_error(function() dist:rsample("bad") end, "table expected")
end)
