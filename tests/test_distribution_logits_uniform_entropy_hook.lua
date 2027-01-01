-- LogisticNormal rsample, ContinuousBernoulli logits, Uniform mode,
-- Binomial entropy, Module register_backward_hook.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("LogisticNormal rsample honors sample shape", function()
  local dist = d.LogisticNormal(t({0, 0}), t({1, 1}))
  local sample = dist:rsample({2})
  assert_shape(sample, {2, 3})
  assert_eq(sample:dtype(), "float64")
end)

test("ContinuousBernoulli logits are log odds", function()
  local dist = d.ContinuousBernoulli(t(0.25))
  assert_near(dist:logits():item(), math.log(1 / 3), 1e-12)
end)

test("Uniform mode returns midpoint", function()
  local dist = d.Uniform(t(0), t(2))
  assert_near(dist:mode():item(), 1, 1e-12)
  local batched = d.Uniform(t({0, 2}), t({2, 4}))
  assert_near(batched:mode():get(1), 1, 1e-12)
  assert_near(batched:mode():get(2), 3, 1e-12)
end)

test("Binomial entropy matches enumeration", function()
  local dist = d.Binomial(t(2), t(0.5))
  local expected = 0
  for _, k in ipairs({ 0, 1, 2 }) do
    local logp = dist:log_prob(t(k)):item()
    expected = expected - math.exp(logp) * logp
  end
  assert_near(dist:entropy():item(), expected, 1e-9)
  assert_near(dist:entropy():item(), 1.0397207708, 1e-6)
end)

test("Binomial entropy validates batch/size limits", function()
  local batched = d.Binomial(t({2, 3}), t(0.5))
  assert_error(function() batched:entropy() end, "homogeneous")
  local too_large = d.Binomial(t(21), t(0.5))
  assert_error(function() too_large:entropy() end, "<= 20")
end)

test("Module register_backward_hook runs on backward", function()
  local module = torch.nn.Linear(2, 1)
  local called = 0
  local observed = nil
  module:register_backward_hook(function(m, grad_input, grad_output)
    called = called + 1
    observed = grad_output
  end)
  local input = torch.ones(1, 2)
  input:requires_grad_(true)
  local output = module(input)
  output:sum():backward()
  assert_eq(called, 1)
  assert_true(observed ~= nil)
end)

test("new methods preserve dtypes and shapes", function()
  assert_eq(d.ContinuousBernoulli(t(0.5)):logits():dtype(), "float64")
  assert_eq(d.Uniform(t(0), t(1)):mode():dtype(), "float64")
  assert_eq(d.Binomial(t(2), t(0.5)):entropy():dtype(), "float64")
  assert_error(function()
    torch.nn.Linear(2, 1):register_backward_hook(1)
  end, "function")
end)
