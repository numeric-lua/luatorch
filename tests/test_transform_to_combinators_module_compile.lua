-- Module:compile, transform_to for independent/cat/stack, transform codomains.

local torch = require("torch")
local d = require("torch.distributions")
local tr = d.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Module:compile returns self", function()
  local module = torch.nn.Linear(2, 1)
  assert_true(module:compile() == module)
  assert_true(module:compile("mode") == module)
end)

test("transform_to(independent) wraps with IndependentTransform", function()
  local constraint = d.constraints.independent(d.constraints.positive, 1)
  local transform = d.transform_to(constraint)
  assert_eq(transform.reinterpreted_batch_ndims, 1)
  assert_eq(transform.codomain, "positive")
  assert_eq(transform.codomain_event_dim, 1)
  local x = t({{0, 0}, {0, 0}})
  local y = transform.forward(x)
  assert_near(y:get(1, 1), 1, 1e-12)
  local det = transform.log_abs_det_jacobian(x, y)
  assert_shape(det, {2, 1})
  assert_near(det:get(1, 1), 0, 1e-12)
end)

test("transform_to(cat) builds CatTransform", function()
  local constraint = d.constraints.cat({
    d.constraints.positive,
    d.constraints.positive,
  }, 1, { 1, 1 })
  local transform = d.transform_to(constraint)
  local x = t({0, 0})
  local y = transform.forward(x)
  assert_shape(y, {2})
  assert_near(y:get(1), 1, 1e-12)
  assert_true(transform.inverse(y):allclose(x, 1e-12, 1e-12))
  assert_eq(constraint.cseq[1], d.constraints.positive)
end)

test("transform_to(stack) builds StackTransform", function()
  local constraint = d.constraints.stack({
    d.constraints.positive,
    d.constraints.positive,
  }, 1)
  local transform = d.transform_to(constraint)
  local x = t({{0, 1}, {0, 2}})
  local y = transform.forward(x)
  assert_shape(y, {2, 2})
  assert_near(y:get(1, 1), 1, 1e-12)
  assert_near(y:get(2, 2), math.exp(2), 1e-9)
  assert_true(transform.inverse(y):allclose(x, 1e-9, 1e-9))
end)

test("composed and reshaped transforms expose codomain metadata", function()
  local compose = tr.ComposeTransform({ tr.ExpTransform() })
  assert_eq(compose.codomain, "positive")
  local reshape = tr.ReshapeTransform({ 2 }, { 1, 2 })
  assert_eq(reshape.codomain, "real")
  assert_eq(reshape.codomain_event_dim, 2)
end)

test("TransformedDistribution support resolves composed codomain", function()
  local compose = tr.ComposeTransform({ tr.ExpTransform() })
  local dist = d.TransformedDistribution(d.Normal(t(0), t(1)), compose)
  assert_true(dist:support() == d.constraints.positive)
end)

test("transform_to still rejects unsupported constraints", function()
  assert_error(function()
    d.transform_to(d.constraints.boolean)
  end, "unsupported constraint")
end)
