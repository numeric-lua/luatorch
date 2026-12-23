-- Tensor geqrf/orgqr/ormqr methods and top-level lu_factor/ldl_factor.

local torch = require("torch")

local function matrix()
  return torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 10}},
    { dtype = torch.float64 })
end

test("Tensor:geqrf delegates", function()
  local a = matrix()
  local packed, tau = a:geqrf()
  local expected, expected_tau = torch.geqrf(a)
  assert_true(packed:allclose(expected, 1e-9, 1e-9))
  assert_true(tau:allclose(expected_tau, 1e-9, 1e-9))
end)

test("Tensor:orgqr reconstructs Q", function()
  local a = matrix()
  local packed, tau = a:geqrf()
  local q = packed:orgqr(tau)
  local qr = torch.linalg.qr(a)
  assert_true(q:allclose(qr, 1e-8, 1e-8))
end)

test("Tensor:ormqr applies Q", function()
  local a = matrix()
  local packed, tau = a:geqrf()
  local q = torch.orgqr(packed, tau)
  local c = torch.tensor({{1}, {0}, {0}}, { dtype = torch.float64 })
  assert_true(packed:ormqr(tau, c, true, false):allclose(q:mm(c), 1e-8,
    1e-8))
end)

test("torch.lu_factor aliases linalg", function()
  local a = matrix()
  local lu, pivots = torch.lu_factor(a)
  local expected_lu, expected_pivots = torch.linalg.lu_factor(a)
  assert_true(lu:allclose(expected_lu))
  assert_true(pivots:allclose(expected_pivots))
end)

test("torch.ldl_factor aliases linalg", function()
  local a = torch.tensor({{4, 1}, {1, 3}}, { dtype = torch.float64 })
  local ld, pivots = torch.ldl_factor(a)
  local expected_ld, expected_pivots = torch.linalg.ldl_factor(a)
  assert_true(ld:allclose(expected_ld, 1e-9, 1e-9))
  assert_true(pivots:allclose(expected_pivots))
end)

test("factor helpers preserve dtypes", function()
  local packed, tau = matrix():geqrf()
  assert_eq(packed:dtype(), "float64")
  assert_eq(tau:dtype(), "float64")
  local lu = torch.lu_factor(matrix())
  assert_eq(lu:dtype(), "float64")
end)

test("factor helpers validate arguments", function()
  assert_error(function() torch.ones(3):geqrf() end, "2-D")
  local packed, tau = torch.geqrf(matrix())
  assert_error(function() packed:orgqr(torch.ones(4)) end, "tau")
end)
