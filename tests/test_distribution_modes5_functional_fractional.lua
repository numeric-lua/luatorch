-- GPD/VonMises/NegativeBinomial mode and fractional pooling with indices.

local torch = require("torch")
local d = require("torch.distributions")
local F = torch.nn.functional

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("GeneralizedPareto mode returns location", function()
  local dist = d.GeneralizedPareto(t(2), t(1), t(0.5))
  assert_near(dist:mode():item(), 2, 1e-12)
end)

test("VonMises mode returns location", function()
  local dist = d.VonMises(t(0.5), t(2))
  assert_near(dist:mode():item(), 0.5, 1e-12)
end)

test("NegativeBinomial mode follows floor((r-1)p/(1-p))", function()
  local dist = d.NegativeBinomial(t(3), t(0.5))
  assert_near(dist:mode():item(), 2, 1e-12)
  local low = d.NegativeBinomial(t(2), t(0.2))
  assert_near(low:mode():item(), 0, 1e-12)
  local batched = d.NegativeBinomial(t(2), t({0.5, 0.8}))
  assert_shape(batched:mode(), {2})
end)

test("fractional_max_pool2d_with_indices returns values and indices", function()
  local input = torch.arange(1, 17, { dtype = torch.float64 })
    :reshape(1, 1, 4, 4)
  local samples = t({{ {0.5, 0.5} }})
  local values, indices = F.fractional_max_pool2d_with_indices(input,
    {2, 2}, samples)
  assert_shape(values, {1, 1, 2, 2})
  assert_shape(indices, {1, 1, 2, 2})
  assert_eq(indices:dtype(), "int64")
end)

test("fractional_max_pool3d_with_indices returns values and indices", function()
  local input = torch.arange(1, 9, { dtype = torch.float64 })
    :reshape(1, 1, 2, 2, 2)
  local samples = t({{ {0.5, 0.5, 0.5} }})
  local values, indices = F.fractional_max_pool3d_with_indices(input,
    {1, 1, 1}, samples)
  assert_shape(values, {1, 1, 1, 1, 1})
  assert_shape(indices, {1, 1, 1, 1, 1})
  assert_eq(indices:dtype(), "int64")
end)

test("fractional pooling wrappers validate input rank", function()
  assert_error(function()
    F.fractional_max_pool2d_with_indices(torch.ones(2, 2), {1, 1})
  end, "NCHW")
  assert_error(function()
    F.fractional_max_pool3d_with_indices(torch.ones(2, 2), {1, 1, 1})
  end, "NCDHW")
end)

test("new modes preserve dtypes", function()
  assert_eq(d.GeneralizedPareto(t(0), t(1), t(0.2)):mode():dtype(),
    "float64")
  assert_eq(d.NegativeBinomial(t(3), t(0.5)):mode():dtype(), "float64")
end)
