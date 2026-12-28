-- survival/log_survival for Gamma, Beta, Chi2, LogNormal, Weibull.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Gamma survival matches gammaincc", function()
  local dist = d.Gamma(t(2), t(1))
  assert_near(dist:survival_function(t(1)):item(),
    torch.special.gammaincc(t(2), t(1)):item(), 1e-12)
  assert_near(dist:log_survival_function(t(1)):item(),
    math.log(dist:survival_function(t(1)):item()), 1e-12)
end)

test("Beta survival and log survival", function()
  local dist = d.Beta(t(2), t(3))
  local sf = dist:survival_function(t(0.5))
  assert_near(sf:item(), 1 - dist:cdf(t(0.5)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(0.5)):item(), math.log(sf:item()),
    1e-9)
end)

test("Chi2 survival matches gammaincc", function()
  local dist = d.Chi2(t(3))
  assert_near(dist:survival_function(t(1)):item(),
    torch.special.gammaincc(t(1.5), t(0.5)):item(), 1e-12)
end)

test("LogNormal survival and log survival", function()
  local dist = d.LogNormal(t(0), t(1))
  assert_near(dist:survival_function(t(1)):item(), 0.5, 1e-12)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(0.5), 1e-12)
end)

test("Weibull survival and log survival", function()
  local dist = d.Weibull(t(1), t(2))
  assert_near(dist:survival_function(t(1)):item(), math.exp(-1), 1e-12)
  assert_near(dist:log_survival_function(t(1)):item(), -1, 1e-12)
  assert_near(dist:survival_function(t(0)):item(), 1, 1e-12)
end)

test("survival functions preserve shapes and dtypes", function()
  local input = t({{0.2, 0.5}, {0.7, 0.9}})
  local beta = d.Beta(t(2), t(3))
  assert_shape(beta:survival_function(input), {2, 2})
  assert_eq(beta:log_survival_function(input):dtype(), "float64")
  assert_shape(d.Gamma(t(2), t(1)):survival_function(input), {2, 2})
end)

test("survival functions validate tensor inputs", function()
  assert_error(function()
    d.Gamma(t(2), t(1)):survival_function("bad")
  end, "Tensor or a number")
end)
