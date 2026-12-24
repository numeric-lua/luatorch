-- rmul/rdiv aliases, LogisticNormal, StraightThrough, transform log_prob.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.rmul and torch.rdiv delegate", function()
  local input = t({2, 4})
  assert_eq(torch.rmul(input, 3):totable(), {6, 12})
  assert_eq(torch.rdiv(input, 8):totable(), {4, 2})
end)

test("LogisticNormal samples simplex and computes log_prob", function()
  local dist = d.LogisticNormal(torch.zeros(2, { dtype = torch.float64 }),
    torch.ones(2, { dtype = torch.float64 }))
  local sample = dist:sample()
  assert_shape(sample, {3})
  assert_near(sample:sum():item(), 1, 1e-9)
  local value = dist:log_prob(sample)
  assert_near(value:dim(), 0, 0)
  assert_eq(value:dtype(), "float64")
end)

test("LogisticNormal validates loc and scale", function()
  assert_error(function()
    d.LogisticNormal(torch.zeros(2), torch.ones(3))
  end, "same shape")
end)

test("OneHotCategoricalStraightThrough supports sample and log_prob", function()
  local dist = d.OneHotCategoricalStraightThrough(t({0.3, 0.7}))
  local sample = dist:sample()
  assert_shape(sample, {2})
  assert_near(sample:sum():item(), 1, 1e-12)
  local log_prob = dist:log_prob(sample)
  assert_near(log_prob:dim(), 0, 0)
  assert_true(dist:mean():allclose(t({0.3, 0.7})))
end)

test("TransformedDistribution passes x and y to log_abs_det_jacobian", function()
  local normal = d.Independent(d.Normal(torch.zeros(2,
    { dtype = torch.float64 }), torch.ones(2, { dtype = torch.float64 })), 1)
  local transform = d.transforms.StickBreakingTransform()
  local transformed = d.TransformedDistribution(normal, transform)
  local value = t({0.2, 0.3, 0.5})
  local x = transform.inverse(value)
  local expected = normal:log_prob(x):sub(
    transform.log_abs_det_jacobian(x, value))
  assert_true(transformed:log_prob(value):allclose(expected, 1e-10, 1e-10))
end)

test("new distribution helpers preserve shapes and dtypes", function()
  local dist = d.LogisticNormal(torch.zeros(2, { dtype = torch.float64 }),
    torch.ones(2, { dtype = torch.float64 }))
  assert_shape(dist:sample({4}), {4, 3})
  local onehot = d.OneHotCategoricalStraightThrough(t({0.5, 0.5}))
  assert_eq(onehot:sample():dtype(), "float64")
end)

test("rmul/rdiv validate tensor inputs", function()
  assert_error(function() torch.rmul(1, 2) end, "tensor")
  assert_error(function() torch.rdiv(1, 2) end, "tensor")
end)
