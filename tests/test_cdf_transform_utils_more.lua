-- CumulativeDistributionTransform, _sum_rightmost, _standard_normal,
-- transform_to positive_definite/less_than.

local torch = require("torch")
local d = require("torch.distributions")
local u = d.utils
local tr = d.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("CumulativeDistributionTransform forwards via icdf", function()
  local cdt = tr.CumulativeDistributionTransform(d.Normal(t(0), t(1)))
  local x = t(0.5)
  local y = cdt.forward(x)
  assert_near(y:item(), 0, 1e-9)
  assert_near(cdt.inverse(y):item(), 0.5, 1e-9)
end)

test("CumulativeDistributionTransform logdet is negative log pdf", function()
  local normal = d.Normal(t(0), t(1))
  local cdt = tr.CumulativeDistributionTransform(normal)
  local x = t(0.5)
  local y = cdt.forward(x)
  local expected = -normal:log_prob(y):item()
  assert_near(cdt.log_abs_det_jacobian(x, y):item(), expected, 1e-9)
end)

test("_sum_rightmost sums rightmost dimensions keeping dims", function()
  local input = torch.ones(2, 3, 4, { dtype = torch.float64 })
  local result = u._sum_rightmost(input, 2)
  assert_shape(result, {2, 3, 1})
  assert_near(result:get(1, 1, 1), 4, 1e-12)
  local unchanged = u._sum_rightmost(input, 0)
  assert_shape(unchanged, {2, 3, 4})
end)

test("_standard_normal samples requested shape and dtype", function()
  local sample = u._standard_normal({ 2, 3 }, torch.float64)
  assert_shape(sample, {2, 3})
  assert_eq(sample:dtype(), "float64")
  assert_true(sample:isfinite():all():item())
end)

test("transform_to supports positive_definite", function()
  local transform = d.transform_to(d.constraints.positive_definite)
  assert_eq(transform.codomain, "positive_definite")
  local vector = t({0, 0, 0})
  local matrix = transform.forward(vector)
  assert_shape(matrix, {2, 2})
  assert_true(matrix:allclose(matrix:t(), 1e-12, 1e-12))
end)

test("transform_to supports less_than", function()
  local transform = d.transform_to(d.constraints.less_than(t(1)))
  local x = t(0)
  local y = transform.forward(x)
  assert_near(y:item(), 0, 1e-12)
  assert_true(y:item() < 1)
  assert_true(transform.inverse(y):allclose(x, 1e-9, 1e-9))
  local far = transform.forward(t(2))
  assert_true(far:item() < 1)
end)

test("new helpers validate arguments", function()
  assert_error(function()
    tr.CumulativeDistributionTransform({})
  end, "cdf/icdf/log_prob")
  assert_error(function() u._sum_rightmost(torch.ones(2), -1) end,
    "non-negative integer")
  assert_error(function() u._sum_rightmost(torch.ones(2), 2) end,
    "exceeds tensor rank")
  assert_error(function() u._standard_normal("bad") end, "number or table")
end)
