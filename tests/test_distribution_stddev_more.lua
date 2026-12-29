-- stddev for FisherSnedecor, Kumaraswamy, LogNormal, Pareto, Weibull.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("FisherSnedecor stddev matches sqrt variance", function()
  local dist = d.FisherSnedecor(t(4), t(5))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Kumaraswamy stddev matches sqrt variance", function()
  local dist = d.Kumaraswamy(t(2), t(3))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("LogNormal stddev matches sqrt variance", function()
  local dist = d.LogNormal(t(0), t(0.5))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Pareto stddev matches sqrt variance", function()
  local dist = d.Pareto(t(1), t(3))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("Weibull stddev matches sqrt variance", function()
  local dist = d.Weibull(t(1), t(2))
  assert_near(dist:stddev():item(), dist:variance():sqrt():item(), 1e-12)
end)

test("stddev preserves shapes and dtypes", function()
  local input = torch.tensor({2, 3}, { dtype = torch.float64 })
  local dist = d.LogNormal(t(0), input)
  assert_shape(dist:stddev(), {2})
  assert_eq(dist:stddev():dtype(), "float64")
  assert_eq(d.FisherSnedecor(t(4), t(5)):stddev():dtype(), "float64")
end)

test("stddev propagates variance edge values", function()
  local dist = d.Pareto(t(1), t(1))
  assert_true(dist:stddev():isnan():item() or dist:stddev():isinf():item())
end)
