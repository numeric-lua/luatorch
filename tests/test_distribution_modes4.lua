-- mode for Bernoulli, Chi2, HalfCauchy, StudentT, Dirichlet.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Bernoulli mode thresholds at 0.5", function()
  local dist = d.Bernoulli(t({0.2, 0.5, 0.8}))
  assert_near(dist:mode():get(1), 0, 1e-12)
  assert_near(dist:mode():get(2), 0, 1e-12)
  assert_near(dist:mode():get(3), 1, 1e-12)
  assert_eq(dist:mode():dtype(), "float64")
end)

test("Chi2 mode clamps df-2 at zero", function()
  local dist = d.Chi2(t({1, 3, 5}))
  assert_near(dist:mode():get(1), 0, 1e-12)
  assert_near(dist:mode():get(2), 1, 1e-12)
  assert_near(dist:mode():get(3), 3, 1e-12)
end)

test("HalfCauchy mode is zero", function()
  local dist = d.HalfCauchy(t({1, 2}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(1), 0, 1e-12)
end)

test("StudentT mode is zero", function()
  local dist = d.StudentT(t({1, 3}))
  assert_shape(dist:mode(), {2})
  assert_near(dist:mode():get(2), 0, 1e-12)
end)

test("Dirichlet mode normalizes clamped concentration-1", function()
  local dist = d.Dirichlet(t({2, 3, 5}))
  assert_near(dist:mode():get(1), 1 / 7, 1e-12)
  assert_near(dist:mode():get(2), 2 / 7, 1e-12)
  assert_near(dist:mode():get(3), 4 / 7, 1e-12)
  assert_near(dist:mode():sum():item(), 1, 1e-12)
end)

test("batched Dirichlet mode preserves batch shape", function()
  local dist = d.Dirichlet(t({{2, 3}, {3, 5}}))
  assert_shape(dist:mode(), {2, 2})
  assert_near(dist:mode():get(1, 1), 1 / 3, 1e-12)
  assert_near(dist:mode():get(2, 2), 2 / 3, 1e-12)
end)

test("new modes preserve dtypes", function()
  assert_eq(d.StudentT(t(3)):mode():dtype(), "float64")
  assert_eq(d.Dirichlet(t({2, 3})):mode():dtype(), "float64")
  assert_eq(d.Chi2(t(3)):mode():dtype(), "float64")
end)
