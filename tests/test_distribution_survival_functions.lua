-- survival_function/log_survival_function for Normal, Exponential, Uniform,
-- Cauchy, Laplace.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Normal survival and log survival", function()
  local dist = d.Normal(t(0), t(1))
  assert_near(dist:survival_function(t(0)):item(), 0.5, 1e-12)
  assert_near(dist:survival_function(t(1)):item(),
    dist:cdf(t(-1)):item(), 1e-12)
  assert_near(dist:log_survival_function(t(1)):item(),
    math.log(dist:survival_function(t(1)):item()), 1e-12)
end)

test("Exponential survival and log survival", function()
  local dist = d.Exponential(t(2))
  assert_near(dist:survival_function(t(1)):item(), math.exp(-2), 1e-12)
  assert_near(dist:log_survival_function(t(1)):item(), -2, 1e-12)
  assert_near(dist:survival_function(t(-1)):item(), 1, 1e-12)
end)

test("Uniform survival clamps outside support", function()
  local dist = d.Uniform(t(0), t(1))
  assert_near(dist:survival_function(t(0.25)):item(), 0.75, 1e-12)
  assert_near(dist:survival_function(t(2)):item(), 0, 1e-12)
  assert_near(dist:survival_function(t(-1)):item(), 1, 1e-12)
end)

test("Cauchy survival and log survival", function()
  local dist = d.Cauchy(t(0), t(1))
  assert_near(dist:survival_function(t(0)):item(), 0.5, 1e-12)
  assert_near(dist:log_survival_function(t(0)):item(), math.log(0.5), 1e-12)
  assert_near(dist:survival_function(t(1)):item(), 0.25, 1e-9)
end)

test("Laplace survival and log survival", function()
  local dist = d.Laplace(t(0), t(1))
  assert_near(dist:survival_function(t(0)):item(), 0.5, 1e-12)
  assert_near(dist:survival_function(t(1)):item(), 0.5 * math.exp(-1),
    1e-12)
  assert_near(dist:log_survival_function(t(1)):item(),
    math.log(0.5) - 1, 1e-12)
end)

test("survival functions preserve shapes and dtypes", function()
  local input = t({{0.2, 0.5}, {0.7, 0.9}})
  local uniform = d.Uniform(t(0), t(1))
  assert_shape(uniform:survival_function(input), {2, 2})
  assert_eq(uniform:survival_function(input):dtype(), "float64")
  assert_eq(d.Normal(t(0), t(1)):log_survival_function(input):dtype(),
    "float64")
end)

test("survival functions validate tensor inputs", function()
  assert_error(function()
    d.Normal(t(0), t(1)):survival_function("bad")
  end, "Tensor or a number")
end)
