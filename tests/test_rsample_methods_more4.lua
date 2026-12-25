-- rsample aliases: FisherSnedecor, Kumaraswamy, VonMises, Pareto,
-- ContinuousBernoulli.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("FisherSnedecor:rsample returns positive samples", function()
  local sample = d.FisherSnedecor(t(2), t(3)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() > 0)
end)

test("Kumaraswamy:rsample returns values in (0, 1)", function()
  local sample = d.Kumaraswamy(t(2), t(3)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() > 0)
  assert_true(sample:max():item() < 1)
end)

test("VonMises:rsample returns requested shape", function()
  local sample = d.VonMises(t(0), t(1)):rsample({2})
  assert_shape(sample, {2})
  assert_eq(sample:dtype(), "float64")
end)

test("Pareto:rsample returns requested shape", function()
  local sample = d.Pareto(t(1), t(2)):rsample({3})
  assert_shape(sample, {3})
  assert_true(sample:min():item() > 0)
end)

test("ContinuousBernoulli:rsample returns values in (0, 1)", function()
  local sample = d.ContinuousBernoulli(t(0.3)):rsample({4})
  assert_shape(sample, {4})
  assert_true(sample:min():item() > 0)
  assert_true(sample:max():item() < 1)
end)

test("new rsample aliases preserve dtypes", function()
  assert_eq(d.FisherSnedecor(t(2), t(3)):rsample({2}):dtype(), "float64")
  assert_eq(d.Kumaraswamy(t(2), t(3)):rsample({2}):dtype(), "float64")
  assert_eq(d.VonMises(t(0), t(1)):rsample({2}):dtype(), "float64")
  assert_eq(d.Pareto(t(1), t(2)):rsample({2}):dtype(), "float64")
end)

test("new rsample aliases accept numeric shapes", function()
  assert_shape(d.Pareto(t(1), t(2)):rsample(2), {2})
  assert_shape(d.ContinuousBernoulli(t(0.3)):rsample(2), {2})
end)
