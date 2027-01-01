-- Fisher/InverseGamma icdf, Fisher mode, Bernoulli/Categorical logits.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("FisherSnedecor icdf inverts cdf", function()
  local dist = d.FisherSnedecor(t(4), t(6))
  for _, q in ipairs({ 0.2, 0.5, 0.8 }) do
    local x = dist:icdf(t(q))
    assert_near(dist:cdf(x):item(), q, 1e-6)
  end
end)

test("InverseGamma icdf inverts cdf", function()
  local dist = d.InverseGamma(t(3), t(2))
  for _, q in ipairs({ 0.2, 0.5, 0.8 }) do
    local x = dist:icdf(t(q))
    assert_near(dist:cdf(x):item(), q, 1e-6)
  end
end)

test("FisherSnedecor mode follows formula", function()
  local dist = d.FisherSnedecor(t(4), t(6))
  assert_near(dist:mode():item(), 0.375, 1e-12)
  local low = d.FisherSnedecor(t(1), t(6))
  assert_near(low:mode():item(), 0, 1e-12)
end)

test("Bernoulli logits are log odds", function()
  local dist = d.Bernoulli(t({0.25, 0.75}))
  assert_near(dist:logits():get(1), math.log(1 / 3), 1e-12)
  assert_near(dist:logits():get(2), math.log(3), 1e-12)
end)

test("Categorical logits return normalized log probabilities", function()
  local dist = d.Categorical(t({2, 6}))
  assert_near(dist:logits():get(1), math.log(0.25), 1e-12)
  assert_near(dist:logits():get(2), math.log(0.75), 1e-12)
  local batched = d.Categorical(t({{1, 1}, {1, 3}}))
  assert_shape(batched:logits(), {2, 2})
  assert_near(batched:logits():get(2, 2), math.log(0.75), 1e-12)
end)

test("new methods preserve dtypes and shapes", function()
  assert_eq(d.FisherSnedecor(t(4), t(6)):icdf(t(0.5)):dtype(), "float64")
  assert_eq(d.Bernoulli(t(0.5)):logits():dtype(), "float64")
  assert_shape(d.Categorical(t({{0.5, 0.5}, {0.2, 0.8}})):logits(), {2, 2})
end)

test("icdf validates quantiles", function()
  assert_error(function()
    d.FisherSnedecor(t(4), t(6)):icdf(t(1.5))
  end, "[0, 1]")
  assert_error(function()
    d.InverseGamma(t(3), t(2)):icdf(t(-0.1))
  end, "[0, 1]")
end)
