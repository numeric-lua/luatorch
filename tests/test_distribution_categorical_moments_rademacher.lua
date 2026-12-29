-- Categorical mean/variance/stddev, VonMises stddev, Rademacher expand.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Categorical mean/variance/stddev use 1-based categories", function()
  local dist = d.Categorical(t({0.3, 0.7}))
  assert_near(dist:mean():item(), 1.7, 1e-12)
  assert_near(dist:variance():item(), 0.21, 1e-12)
  assert_near(dist:stddev():item(), math.sqrt(0.21), 1e-12)
end)

test("batched Categorical moments preserve batch shape", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  assert_near(dist:mean():get(1), 1.7, 1e-12)
  assert_near(dist:mean():get(2), 1.5, 1e-12)
  assert_near(dist:variance():get(1), 0.21, 1e-12)
  assert_near(dist:variance():get(2), 0.25, 1e-12)
  assert_shape(dist:stddev(), {2})
end)

test("VonMises stddev matches sqrt variance", function()
  local dist = d.VonMises(t(0), t(1))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Rademacher expand produces requested batch shape", function()
  local dist = d.Rademacher():expand({2, 2})
  local sample = dist:sample()
  assert_shape(sample, {2, 2})
  assert_eq(sample:dtype(), "float32")
  assert_shape(dist:sample({3}), {3, 2, 2})
end)

test("Rademacher expand validates batch shape", function()
  assert_error(function() d.Rademacher():expand({1.5}) end,
    "non-negative integers")
  assert_error(function() d.Rademacher():expand(2) end, "shape table")
end)

test("Categorical moments preserve shape and dtype", function()
  local dist = d.Categorical(t({{0.3, 0.7}, {0.5, 0.5}}))
  assert_eq(dist:mean():dtype(), "float64")
  assert_eq(dist:stddev():dtype(), "float64")
  assert_eq(dist:mean():sizes()[1], 2)
end)

test("Rademacher expand rejects invalid inputs", function()
  local expanded = d.Rademacher():expand({2})
  assert_error(function() expanded:sample("bad") end, "number or table")
end)
