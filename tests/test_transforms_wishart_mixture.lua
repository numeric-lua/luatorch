-- StickBreaking/CorrCholesky/PositiveDefinite transforms, Wishart covariance,
-- and batched MixtureSameFamily sample shapes.

local torch = require("torch")
local d = require("torch.distributions")

test("StickBreakingTransform maps to the simplex and inverts", function()
  local transform = d.transforms.StickBreakingTransform()
  local x = torch.tensor({0.5, -0.5}, { dtype = torch.float64 })
  local y = transform.forward(x)
  assert_shape(y, {3})
  assert_near(y:sum():item(), 1, 1e-12)
  local inverse = transform.inverse(y)
  assert_true(inverse:allclose(x, 1e-9, 1e-9))
  local logdet = transform.log_abs_det_jacobian(x, y)
  assert_eq(logdet:dtype(), "float64")
end)

test("CorrCholeskyTransform produces unit-row correlation factors", function()
  local transform = d.transforms.CorrCholeskyTransform()
  local x = torch.tensor({0.2, 0.3, 0.4}, { dtype = torch.float64 })
  local y = transform.forward(x)
  assert_shape(y, {3, 3})
  for row = 1, 3 do
    local norm = y:select(1, row):pow(2):sum():sqrt():item()
    assert_near(norm, 1, 1e-9)
  end
  assert_true(transform.inverse(y):allclose(x, 1e-9, 1e-9))
  assert_eq(transform.log_abs_det_jacobian(x, y):dtype(), "float64")
end)

test("PositiveDefiniteTransform produces SPD matrices", function()
  local transform = d.transforms.PositiveDefiniteTransform()
  local x = torch.tensor({0.1, 0.2, 0.3}, { dtype = torch.float64 })
  local matrix = transform.forward(x)
  assert_shape(matrix, {2, 2})
  assert_true(matrix:allclose(matrix:t(), 1e-12, 1e-12))
  assert_true(transform.inverse(matrix):allclose(x, 1e-9, 1e-9))
end)

test("Wishart:covariance matches variance on diagonal slices", function()
  local wishart = d.Wishart(torch.tensor(4, { dtype = torch.float64 }),
    torch.tensor({{1, 0.5}, {0.5, 2}}, { dtype = torch.float64 }))
  local covariance = wishart:covariance()
  assert_shape(covariance, {2, 2, 2, 2})
  assert_near(covariance:get(1, 2, 1, 2), wishart:variance():get(1, 2),
    1e-9)
end)

test("MixtureSameFamily samples with explicit shape when batched", function()
  local mixture = d.Categorical(torch.tensor({{0.5, 0.5}, {0.2, 0.8}},
    { dtype = torch.float64 }))
  local component = d.Normal(torch.zeros(2, 2, { dtype = torch.float64 }),
    torch.ones(2, 2, { dtype = torch.float64 }))
  local model = d.MixtureSameFamily(mixture, component)
  local sample = model:sample({3})
  assert_shape(sample, {3, 2})
  assert_eq(sample:dtype(), "float64")
end)

test("new transforms preserve dtype and batched shapes", function()
  local transform = d.transforms.StickBreakingTransform()
  local x = torch.tensor({{0.2, 0.3}, {-0.1, 0.4}},
    { dtype = torch.float64 })
  local y = transform.forward(x)
  assert_shape(y, {2, 3})
  assert_eq(y:dtype(), "float64")
  assert_true(transform.inverse(y):allclose(x, 1e-9, 1e-9))
end)

test("new transforms validate dimensions", function()
  local corr = d.transforms.CorrCholeskyTransform()
  assert_error(function()
    corr.forward(torch.tensor({1, 2}, { dtype = torch.float64 }))
  end, "D*(D-1)/2")
  local transform = d.transforms.PositiveDefiniteTransform()
  assert_error(function()
    transform.log_abs_det_jacobian(torch.ones(1), torch.ones(1))
  end, "log_abs_det_jacobian")
end)
