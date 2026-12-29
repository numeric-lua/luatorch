-- Transform codomain metadata and TransformedDistribution metadata.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("transforms expose codomain metadata", function()
  assert_eq(d.transforms.IdentityTransform().codomain, "real")
  assert_eq(d.transforms.ExpTransform().codomain, "positive")
  assert_eq(d.transforms.SigmoidTransform().codomain, "unit_interval")
  assert_eq(d.transforms.StickBreakingTransform().codomain, "simplex")
  assert_eq(d.transforms.CorrCholeskyTransform().codomain_event_dim, 2)
end)

test("TransformedDistribution support follows last transform", function()
  local exp = d.TransformedDistribution(d.Normal(t(0), t(1)),
    d.transforms.ExpTransform())
  assert_true(exp:support() == d.constraints.positive)
  local sigmoid = d.TransformedDistribution(d.Normal(t(0), t(1)),
    d.transforms.SigmoidTransform())
  assert_true(sigmoid:support() == d.constraints.unit_interval)
end)

test("TransformedDistribution support handles log transform", function()
  local log = d.TransformedDistribution(d.Uniform(t(0), t(1)),
    d.transforms.LogTransform())
  assert_true(log:support() == d.constraints.real)
end)

test("TransformedDistribution batch and event shapes delegate", function()
  local base = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.TransformedDistribution(base, d.transforms.ExpTransform())
  assert_eq(dist:batch_shape(), {2})
  assert_eq(#dist:event_shape(), 0)
end)

test("TransformedDistribution expand expands the base", function()
  local base = d.Normal(t(0), t(1))
  local dist = d.TransformedDistribution(base, d.transforms.ExpTransform())
  local expanded = dist:expand({2, 3})
  assert_eq(expanded:batch_shape(), {2, 3})
  assert_shape(expanded:sample(), {2, 3})
end)

test("support falls back to base when transform lacks codomain", function()
  local transform = {
    forward = function(x) return x end,
    inverse = function(y) return y end,
    log_abs_det_jacobian = function(x) return torch.zeros_like(x) end,
  }
  local dist = d.TransformedDistribution(d.Exponential(t(1)), transform)
  assert_true(dist:support() == d.constraints.positive)
end)

test("TransformedDistribution expand validates arguments", function()
  local base = d.Normal(t(0), t(1))
  local dist = d.TransformedDistribution(base, d.transforms.ExpTransform())
  assert_error(function() dist:expand(2) end, "shape table")
  local fake_base = { log_prob = function() end }
  local no_expand = d.TransformedDistribution(fake_base,
    d.transforms.ExpTransform())
  assert_error(function() no_expand:expand({2}) end, "does not support expand")
end)
