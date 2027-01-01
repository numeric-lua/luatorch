-- logits for Binomial, Geometric, NegativeBinomial, RelaxedBernoulli,
-- OneHotCategorical.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Binomial logits are log odds", function()
  local dist = d.Binomial(t(3), t(0.25))
  assert_near(dist:logits():item(), math.log(1 / 3), 1e-12)
end)

test("Geometric logits are log odds", function()
  local dist = d.Geometric(t({0.25, 0.75}))
  assert_near(dist:logits():get(1), math.log(1 / 3), 1e-12)
  assert_near(dist:logits():get(2), math.log(3), 1e-12)
end)

test("NegativeBinomial logits are log odds", function()
  local dist = d.NegativeBinomial(t(2), t(0.25))
  assert_near(dist:logits():item(), math.log(1 / 3), 1e-12)
end)

test("RelaxedBernoulli logits are log odds", function()
  local dist = d.RelaxedBernoulli(t(0.5), t(0.25))
  assert_near(dist:logits():item(), math.log(1 / 3), 1e-12)
end)

test("OneHotCategorical logits normalize probs", function()
  local dist = d.OneHotCategorical(t({2, 6}))
  assert_near(dist:logits():get(1), math.log(0.25), 1e-12)
  assert_near(dist:logits():get(2), math.log(0.75), 1e-12)
  local batched = d.OneHotCategorical(t({{1, 1}, {1, 3}}))
  assert_shape(batched:logits(), {2, 2})
end)

test("logits preserve shapes and dtypes", function()
  assert_shape(d.Binomial(t(3), t({0.2, 0.8})):logits(), {2})
  assert_eq(d.Geometric(t(0.5)):logits():dtype(), "float64")
  assert_shape(d.RelaxedBernoulli(t(0.5), t({0.2, 0.8})):logits(), {2})
end)

test("logits handle extreme probabilities via clamp", function()
  local dist = d.Binomial(t(3), t({0, 1}))
  assert_true(dist:logits():get(1) < 0)
  assert_true(dist:logits():get(2) > 0)
end)
