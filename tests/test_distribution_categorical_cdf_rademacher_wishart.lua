-- Categorical cdf/icdf, Wishart rsample, Rademacher metadata/stddev.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Categorical cdf sums probabilities up to category", function()
  local dist = d.Categorical(t({0.3, 0.7}))
  local values = dist:cdf(t({0, 1, 2}))
  assert_near(values:get(1), 0, 1e-12)
  assert_near(values:get(2), 0.3, 1e-12)
  assert_near(values:get(3), 1, 1e-12)
end)

test("Categorical icdf returns smallest category reaching quantile", function()
  local dist = d.Categorical(t({0.3, 0.7}))
  local values = dist:icdf(t({0.2, 0.5, 1}))
  assert_near(values:get(1), 1, 1e-12)
  assert_near(values:get(2), 2, 1e-12)
  assert_near(values:get(3), 2, 1e-12)
  assert_error(function() dist:icdf(t(1.5)) end, "[0, 1]")
end)

test("Categorical cdf/icdf reject batched probs", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  assert_error(function() dist:cdf(t(1)) end, "1-D probs")
  assert_error(function() dist:icdf(t(0.5)) end, "1-D probs")
end)

test("Wishart rsample matches sample shape", function()
  local dist = d.Wishart(t(4), torch.eye(2, { dtype = torch.float64 }))
  assert_shape(dist:rsample(), {2, 2})
  assert_shape(dist:rsample({2}), {2, 2, 2})
  assert_eq(dist:rsample():dtype(), "float64")
end)

test("Rademacher batch_shape/event_shape reflect expand", function()
  local base = d.Rademacher()
  assert_eq(base:batch_shape(), {})
  assert_eq(#base:event_shape(), 0)
  local expanded = base:expand({2, 3})
  assert_eq(expanded:batch_shape(), {2, 3})
  local shape = expanded:batch_shape()
  shape[1] = 99
  assert_eq(expanded:batch_shape()[1], 2)
end)

test("Rademacher stddev matches sqrt variance", function()
  local dist = d.Rademacher()
  assert_near(dist:stddev():get(1), 1, 1e-12)
  assert_eq(dist:stddev():dtype(), "float32")
end)

test("new methods preserve shapes and dtypes", function()
  local values = d.Categorical(t({0.3, 0.7})):cdf(t({0, 1, 2}))
  assert_shape(values, {3})
  assert_eq(values:dtype(), "float64")
end)
