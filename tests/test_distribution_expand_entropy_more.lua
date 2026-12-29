-- Cauchy stddev, Independent/Mixture/LKJ expand, Multinomial entropy.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Cauchy stddev matches sqrt variance", function()
  local dist = d.Cauchy(t(0), t(1))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Independent:expand expands base batch", function()
  local dist = d.Independent(d.Normal(t(0), t({1, 1})), 1)
  local expanded = dist:expand({3})
  assert_eq(expanded:batch_shape(), {3})
  assert_eq(expanded:sample():sizes()[1], 3)
  assert_eq(dist:expand({4, 3}):batch_shape(), {4, 3})
end)

test("MixtureSameFamily:expand expands mixture and component", function()
  local mixture = d.Categorical(t({0.5, 0.5}))
  local component = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.MixtureSameFamily(mixture, component)
  local expanded = dist:expand({2})
  assert_eq(expanded:batch_shape(), {2})
  assert_shape(expanded:sample(), {2})
  assert_shape(expanded:sample({3}), {3, 2})
end)

test("LKJCholesky:expand expands concentration", function()
  local dist = d.LKJCholesky(3, t(1))
  local expanded = dist:expand({2})
  assert_eq(expanded:batch_shape(), {2})
  assert_shape(expanded:sample(), {2, 3, 3})
end)

test("Multinomial entropy sums negative log probabilities", function()
  local dist = d.Multinomial(t(2), t({0.3, 0.7}))
  local entropy = dist:entropy()
  assert_eq(entropy:dtype(), "float64")
  assert_true(entropy:item() > 0)
  assert_true(entropy:item() < math.log(3))
end)

test("expand/entropy validate arguments", function()
  local mixture = d.MixtureSameFamily(d.Categorical(t({0.5, 0.5})),
    d.Normal(t({0, 1}), t({1, 1})))
  assert_error(function() mixture:expand(2) end, "shape table")
  local multinomial = d.Multinomial(t({2, 3}), t({0.3, 0.7}))
  assert_error(function() multinomial:entropy() end, "homogeneous")
end)

test("new methods preserve dtypes", function()
  assert_eq(d.LKJCholesky(3, t(1)):expand({2}):sample():dtype(), "float64")
  assert_eq(d.Cauchy(t({0, 1}), t(1)):stddev():dtype(), "float64")
end)
