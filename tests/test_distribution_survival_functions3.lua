-- survival/log_survival for Pareto, FisherSnedecor, Kumaraswamy, Gumbel,
-- HalfNormal.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Pareto survival matches 1-cdf", function()
  local dist = d.Pareto(t(2), t(3))
  local sf = dist:survival_function(t(4))
  assert_near(sf:item(), 1 - dist:cdf(t(4)):item(), 1e-12)
  assert_near(dist:log_survival_function(t(4)):item(), math.log(sf:item()),
    1e-12)
end)

test("FisherSnedecor survival and log survival", function()
  local dist = d.FisherSnedecor(t(2), t(3))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("Kumaraswamy survival and log survival", function()
  local dist = d.Kumaraswamy(t(2), t(3))
  local sf = dist:survival_function(t(0.5))
  assert_near(sf:item(), 1 - dist:cdf(t(0.5)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(0.5)):item(), math.log(sf:item()),
    1e-9)
end)

test("Gumbel survival and log survival", function()
  local dist = d.Gumbel(t(0), t(1))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("HalfNormal survival and log survival", function()
  local dist = d.HalfNormal(t(1))
  local sf = dist:survival_function(t(1))
  assert_near(sf:item(), 1 - dist:cdf(t(1)):item(), 1e-9)
  assert_near(dist:log_survival_function(t(1)):item(), math.log(sf:item()),
    1e-9)
end)

test("survival functions preserve shapes and dtypes", function()
  local input = t({{0.2, 0.5}, {0.7, 0.9}})
  assert_shape(d.Kumaraswamy(t(2), t(3)):survival_function(input), {2, 2})
  assert_eq(d.Gumbel(t(0), t(1)):log_survival_function(input):dtype(),
    "float64")
end)

test("survival functions validate tensor inputs", function()
  assert_error(function()
    d.Pareto(t(1), t(2)):survival_function("bad")
  end, "Tensor or a number")
end)
