-- Transforms and TransformedDistribution.

local torch = require("torch")
local distributions = require("torch.distributions")
local transforms = distributions.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("AffineTransform forward, inverse, and logdet", function()
  local transform = transforms.AffineTransform(1, 2)
  local x = t({1, 2})
  local y = transform.forward(x)
  assert_eq(y:totable(), {3, 5})
  assert_true(transform.inverse(y):allclose(x))
  assert_true(transform.log_abs_det_jacobian(x):allclose(t({math.log(2),
    math.log(2)})))
end)

test("Exp, Sigmoid, and Softplus transforms round-trip", function()
  local x = t({-1, 0, 1})
  for _, transform in ipairs({ transforms.ExpTransform(),
    transforms.SigmoidTransform(), transforms.SoftplusTransform() }) do
    assert_true(transform.inverse(transform.forward(x)):allclose(x, 1e-9, 1e-9))
  end
end)

test("TransformedDistribution samples through the transform", function()
  local base = distributions.Normal(t({0}), t({1}))
  local dist = distributions.TransformedDistribution(base,
    { transforms.ExpTransform() })
  local sample = dist:sample()
  assert_true(sample:min():item() > 0)
end)

test("TransformedDistribution log_prob adjusts for the Jacobian", function()
  local base = distributions.Normal(t({0}), t({1}))
  local dist = distributions.TransformedDistribution(base,
    { transforms.ExpTransform() })
  local y = t({1})
  local expected = base:log_prob(t({0})):sub(t({0}))
  assert_near(dist:log_prob(y):item(), expected:item(), 1e-9)
end)

test("TransformedDistribution composes transforms", function()
  local base = distributions.Normal(t({0}), t({1}))
  local dist = distributions.TransformedDistribution(base, {
    transforms.AffineTransform(0, 2), transforms.ExpTransform(),
  })
  local x = t({0.5})
  local y = torch.exp(x:mul(2))
  local log_prob = dist:log_prob(y)
  assert_near(log_prob:item(),
    base:log_prob(x):sub(t({math.log(2) + 1})):item(), 1e-9)
end)

test("TransformedDistribution cdf and icdf round-trip", function()
  local base = distributions.Uniform(0, 1)
  local dist = distributions.TransformedDistribution(base,
    { transforms.SigmoidTransform() })
  local p = t({0.25, 0.5, 0.75})
  local x = dist:icdf(p)
  assert_true(dist:cdf(x):allclose(p, 1e-8, 1e-8))
end)

test("TransformedDistribution validates inputs", function()
  local base = distributions.Normal(t({0}), t({1}))
  assert_error(function()
    distributions.TransformedDistribution(nil, { transforms.ExpTransform() })
  end, "base distribution")
  assert_error(function()
    distributions.TransformedDistribution(base, nil)
  end, "table of transforms")
end)
