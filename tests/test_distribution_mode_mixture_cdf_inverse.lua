-- OneHotCategorical/Independent mode, MixtureSameFamily cdf,
-- _InverseTransform, Tensor:is_coalesced.

local torch = require("torch")
local d = require("torch.distributions")
local tr = d.transforms

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("OneHotCategorical mode returns one-hot argmax", function()
  local dist = d.OneHotCategorical(t({{0.2, 0.8}, {0.7, 0.3}}))
  local mode = dist:mode()
  assert_shape(mode, {2, 2})
  assert_eq(mode:dtype(), "int64")
  assert_near(mode:get(1, 1), 0, 1e-12)
  assert_near(mode:get(1, 2), 1, 1e-12)
  assert_near(mode:get(2, 1), 1, 1e-12)
end)

test("Independent mode delegates to base mode", function()
  local dist = d.Independent(d.Normal(t({0, 1}), t(1)), 1)
  assert_eq(dist:mode():totable(), {0, 1})
end)

test("MixtureSameFamily cdf mixes component cdfs", function()
  local mixture = d.Categorical(t({0.25, 0.75}))
  local component = d.Normal(t({0, 1}), t({1, 1}))
  local dist = d.MixtureSameFamily(mixture, component)
  local cdf = component:cdf(t(0.5))
  local expected = 0.25 * cdf:get(1) + 0.75 * cdf:get(2)
  assert_near(dist:cdf(t(0.5)):item(), expected, 1e-12)
end)

test("_InverseTransform swaps forward/inverse and negates logdet", function()
  local base = tr.ExpTransform()
  local inverse = tr._InverseTransform(base)
  local x = t(0.5)
  local y = inverse.forward(x)
  assert_near(y:item(), math.log(0.5), 1e-12)
  assert_near(inverse.inverse(y):item(), 0.5, 1e-12)
  local base_det = base.log_abs_det_jacobian(y, x)
  assert_near(inverse.log_abs_det_jacobian(x, y):item(),
    -base_det:item(), 1e-12)
end)

test("Tensor:is_coalesced returns false for dense tensors", function()
  assert_eq(torch.ones(2, 2):is_coalesced(), false)
end)

test("new helpers preserve shapes and dtypes", function()
  local dist = d.OneHotCategorical(t({{0.2, 0.8}, {0.7, 0.3}}))
  assert_shape(dist:mode(), {2, 2})
  assert_eq(d.Independent(d.Normal(t({0, 1}), t(1)), 1):mode():dtype(),
    "float64")
  assert_eq(d.MixtureSameFamily(d.Categorical(t({0.5, 0.5})),
    d.Normal(t({0, 1}), t(1))):cdf(t(0.5)):dtype(), "float64")
end)

test("_InverseTransform validates transform input", function()
  assert_error(function() tr._InverseTransform({}) end, "expects a transform")
end)
