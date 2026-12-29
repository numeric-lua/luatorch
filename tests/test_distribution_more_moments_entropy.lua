-- OneHot stddev/entropy, ContinuousBernoulli stddev, Geometric entropy, Wishart stddev.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("OneHotCategorical stddev matches sqrt variance", function()
  local dist = d.OneHotCategorical(t({0.3, 0.7}))
  assert_true(dist:stddev():allclose(dist:variance():sqrt(), 1e-12, 1e-12))
end)

test("OneHotCategorical entropy matches categorical entropy", function()
  local probs = t({0.3, 0.7})
  local dist = d.OneHotCategorical(probs)
  local expected = -0.3 * math.log(0.3) - 0.7 * math.log(0.7)
  assert_near(dist:entropy():item(), expected, 1e-9)
end)

test("ContinuousBernoulli stddev", function()
  local dist = d.ContinuousBernoulli(t(0.3))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Geometric entropy formula", function()
  local dist = d.Geometric(t(0.5))
  assert_near(dist:entropy():item(), 2 * math.log(2), 1e-9)
end)

test("Wishart stddev matches sqrt variance", function()
  local dist = d.Wishart(t(4), torch.eye(2, { dtype = torch.float64 }))
  assert_true(dist:stddev():allclose(dist:variance():sqrt(), 1e-12, 1e-12))
end)

test("entropy/stddev preserve shapes and dtypes", function()
  local dist = d.OneHotCategorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  assert_shape(dist:stddev(), {2, 2})
  assert_shape(dist:entropy(), {2})
  assert_eq(d.Geometric(t({0.3, 0.7})):entropy():dtype(), "float64")
end)

test("moments validate shapes and inputs", function()
  assert_error(function()
    d.OneHotCategorical(t(0.3))
  end, "1-D or 2-D")
end)
