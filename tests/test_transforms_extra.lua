-- Abs/Softmax/Identity/LowerCholesky transforms and mixture CDF.

local torch = require("torch")
local distributions = require("torch.distributions")
local transforms = distributions.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("AbsTransform", function()
  local transform = transforms.AbsTransform()
  local x = t({-2, 3})
  assert_eq(transform.forward(x):totable(), {2, 3})
  assert_eq(transform.log_abs_det_jacobian(x):totable(), {0, 0})
  assert_eq(transform.inverse(t({2})):totable(), {2})
  assert_error(function() transform.inverse(t({-1})) end, "negative")
end)

test("SoftmaxTransform", function()
  local transform = transforms.SoftmaxTransform()
  local x = t({math.log(0.25), math.log(0.75)})
  local y = transform.forward(x)
  assert_near(y:get(1), 0.25, 1e-12)
  assert_true(transform.inverse(y):allclose(x, 1e-9, 1e-9))
  assert_true(transform.log_abs_det_jacobian(x):allclose(t({0})))
end)

test("LowerCholeskyTransform round-trips", function()
  local transform = transforms.LowerCholeskyTransform()
  local x = t({0.5, 0.2, 0.3})
  local matrix = transform.forward(x)
  assert_shape(matrix, {2, 2})
  assert_near(matrix:get(1, 1), math.exp(0.5), 1e-12)
  assert_true(transform.inverse(matrix):allclose(x, 1e-9, 1e-9))
  assert_near(transform.log_abs_det_jacobian(x):item(), 0.8, 1e-12)
end)

test("IdentityTransform is a no-op", function()
  local transform = transforms.IdentityTransform()
  local x = t({1, 2})
  assert_true(transform.forward(x) == x)
  assert_true(transform.inverse(x) == x)
  assert_eq(transform.log_abs_det_jacobian(x):totable(), {0, 0})
end)

test("MixtureSameFamily cdf matches weighted component CDFs", function()
  local mixture = distributions.Categorical(t({0.25, 0.75}))
  local component = distributions.Normal(t({-1, 1}), t({1, 1}))
  local dist = distributions.MixtureSameFamily(mixture, component)
  local x = t({0})
  local expected = component:cdf(t({0, 0})):mul(t({0.25, 0.75})):sum()
  assert_near(dist:cdf(x):item(), expected:item(), 1e-12)
end)

test("MixtureSameFamily cdf handles batches", function()
  local mixture = distributions.Categorical(t({{0.5, 0.5}, {0.25, 0.75}}))
  local component = distributions.Normal(t({{-1, 1}, {0, 2}}),
    t({{1, 1}, {1, 1}}))
  local dist = distributions.MixtureSameFamily(mixture, component)
  assert_shape(dist:cdf(t({0, 1})), {2})
end)

test("new transforms validate their domains", function()
  local lower = transforms.LowerCholeskyTransform()
  assert_error(function() lower.forward(t({1, 2})) end, "d*(d+1)/2")
  assert_error(function() lower.inverse(t({1, 2})) end, "square")
end)
