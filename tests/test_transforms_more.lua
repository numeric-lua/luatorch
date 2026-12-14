-- Normal inverse CDF and additional transforms.

local torch = require("torch")
local distributions = require("torch.distributions")
local transforms = distributions.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Normal icdf inverts cdf", function()
  local dist = distributions.Normal(t({0}), t({0.5}))
  local p = t({0.1, 0.5, 0.9})
  local x = dist:icdf(p)
  assert_true(dist:cdf(x):allclose(p, 1e-9, 1e-9))
  local standard = distributions.Normal(0, 1)
  assert_near(standard:icdf(t({0.5})):item(), 0, 1e-12)
end)

test("LogitTransform differs from sigmoid inverse", function()
  local transform = transforms.LogitTransform()
  local x = t({0.25, 0.5, 0.75})
  local y = transform.forward(x)
  assert_true(transform.inverse(y):allclose(x, 1e-8, 1e-8))
  local expected = torch.log(x:div(x:neg():add(1)))
  assert_true(transform.log_abs_det_jacobian(x):allclose(
    torch.log(x:mul(x:neg():add(1))):neg(), 1e-8, 1e-8))
end)

test("TanhTransform round-trips and reports Jacobian", function()
  local transform = transforms.TanhTransform()
  local x = t({-1, 0, 1})
  local y = transform.forward(x)
  assert_true(transform.inverse(y):allclose(x, 1e-8, 1e-8))
  local expected = torch.log(torch.tanh(x):pow(2):neg():add(1))
  assert_true(transform.log_abs_det_jacobian(x):allclose(expected, 1e-8, 1e-8))
end)

test("PowerTransform handles powers", function()
  local transform = transforms.PowerTransform(2)
  local x = t({1, 2, 3})
  assert_eq(transform.forward(x):totable(), {1, 4, 9})
  assert_true(transform.inverse(t({1, 4, 9})):allclose(x))
  local identity = transforms.PowerTransform(1)
  assert_eq(identity.log_abs_det_jacobian(x):totable(), {0, 0, 0})
end)

test("LogTransform maps to the positive line", function()
  local transform = transforms.LogTransform()
  local y = t({-1, 0, 1})
  local x = transform.inverse(y)
  assert_true(transform.forward(x):allclose(y, 1e-9, 1e-9))
  assert_true(transform.log_abs_det_jacobian(x):allclose(
    torch.log(x):neg(), 1e-9, 1e-9))
end)

test("TransformedDistribution uses LogitTransform", function()
  local base = distributions.Uniform(0, 1)
  local dist = distributions.TransformedDistribution(base,
    { transforms.LogitTransform() })
  local y = t({0})
  local log_prob = dist:log_prob(y)
  assert_true(log_prob:item() < math.huge)
  assert_true(log_prob:item() == log_prob:item())
end)

test("transform outputs preserve shapes and dtypes", function()
  local input = t({{0.2, 0.4}, {0.6, 0.8}})
  local logit = transforms.LogitTransform()
  local output = logit.forward(input)
  assert_shape(output, {2, 2})
  assert_eq(output:dtype(), "float64")
  assert_shape(transforms.TanhTransform().forward(input), {2, 2})
end)
