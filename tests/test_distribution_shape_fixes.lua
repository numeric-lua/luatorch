-- Explicit multi-dimensional sample shapes after fixing shape packing.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Cauchy sample accepts multi-dimensional shapes", function()
  local sample = d.Cauchy(t(0), t(1)):sample({2, 2})
  assert_shape(sample, {2, 2})
  assert_eq(sample:dtype(), "float64")
end)

test("univariate samplers accept multi-dimensional shapes", function()
  assert_shape(d.Exponential(t(1)):sample({2, 3}), {2, 3})
  assert_shape(d.Geometric(t(0.5)):sample({2, 3}), {2, 3})
  assert_shape(d.Laplace(t(0), t(1)):sample({2, 3}), {2, 3})
  assert_shape(d.LogNormal(t(0), t(1)):sample({2, 3}), {2, 3})
end)

test("half distributions accept explicit shapes", function()
  assert_shape(d.HalfNormal(t(1)):sample({2, 2}), {2, 2})
  assert_shape(d.HalfCauchy(t(1)):sample({2, 2}), {2, 2})
end)

test("Weibull and Pareto accept explicit shapes", function()
  assert_shape(d.Weibull(t(1), t(1)):sample({2, 2}), {2, 2})
  assert_shape(d.Pareto(t(1), t(2)):sample({2, 2}), {2, 2})
end)

test("relaxed categoricals apply explicit shapes", function()
  local relaxed = d.RelaxedOneHotCategorical(t(0.5), t({0.3, 0.7}))
  assert_shape(relaxed:sample({2}), {2, 2})
  local exp_relaxed = d.ExpRelaxedCategorical(t(0.5), t({0.3, 0.7}))
  assert_shape(exp_relaxed:sample({2}), {2, 2})
end)

test("Normal sample accepts explicit shapes", function()
  assert_shape(d.Normal(t(0), t(1)):sample({2, 3}), {2, 3})
end)

test("shape fixes preserve dtypes", function()
  assert_eq(d.Cauchy(t(0), t(1)):sample({2, 2}):dtype(), "float64")
  assert_eq(d.HalfNormal(t(1)):sample({2, 2}):dtype(), "float64")
  assert_eq(d.Normal(t(0), t(1)):sample({2, 2}):dtype(), "float64")
end)
