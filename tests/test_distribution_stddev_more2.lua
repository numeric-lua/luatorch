-- stddev for Gumbel, HalfNormal, HalfCauchy, StudentT, InverseGamma.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Gumbel stddev matches sqrt variance", function()
  local dist = d.Gumbel(t(0), t(1))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("HalfNormal stddev matches sqrt variance", function()
  local dist = d.HalfNormal(t(2))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("HalfCauchy stddev propagates infinite variance", function()
  local dist = d.HalfCauchy(t(1))
  assert_true(dist:stddev():isinf():item())
end)

test("StudentT stddev matches sqrt variance", function()
  local dist = d.StudentT(t(4))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("InverseGamma stddev matches sqrt variance", function()
  local dist = d.InverseGamma(t(3), t(2))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("stddev preserves shapes and dtypes", function()
  local dist = d.Gumbel(t(0), t({1, 2}))
  assert_shape(dist:stddev(), {2})
  assert_eq(dist:stddev():dtype(), "float64")
  assert_eq(d.InverseGamma(t(3), t(2)):stddev():dtype(), "float64")
end)

test("stddev propagates infinite StudentT variance", function()
  local dist = d.StudentT(t(1))
  local value = dist:stddev()
  assert_true(value:isinf():item() or value:isnan():item())
end)
