-- Top-level *_ex aliases for torch.linalg.

local torch = require("torch")

local function matrix()
  return torch.tensor({{4, 1}, {1, 3}}, { dtype = torch.float64 })
end

test("torch.cholesky_ex aliases linalg", function()
  local a = matrix()
  local factor, info = torch.cholesky_ex(a)
  local expected, expected_info = torch.linalg.cholesky_ex(a)
  assert_true(factor:allclose(expected, 1e-9, 1e-9))
  assert_true(info:allclose(expected_info))
end)

test("torch.inv_ex aliases linalg", function()
  local a = matrix()
  local inverse, info = torch.inv_ex(a)
  local expected, expected_info = torch.linalg.inv_ex(a)
  assert_true(inverse:allclose(expected, 1e-9, 1e-9))
  assert_eq(info:item(), expected_info:item())
end)

test("torch.solve_ex aliases linalg", function()
  local a = matrix()
  local b = torch.tensor({{1}, {2}}, { dtype = torch.float64 })
  local solution, info = torch.solve_ex(a, b)
  local expected, expected_info = torch.linalg.solve_ex(a, b)
  assert_true(solution:allclose(expected, 1e-9, 1e-9))
  assert_eq(info:item(), expected_info:item())
end)

test("torch.lu_factor_ex aliases linalg", function()
  local a = matrix()
  local lu, pivots, info = torch.lu_factor_ex(a)
  local expected_lu, expected_pivots, expected_info =
    torch.linalg.lu_factor_ex(a)
  assert_true(lu:allclose(expected_lu))
  assert_true(pivots:allclose(expected_pivots))
  assert_eq(info:item(), expected_info:item())
end)

test("torch.ldl_factor_ex aliases linalg", function()
  local a = matrix()
  local ld, pivots, info = torch.ldl_factor_ex(a)
  local expected_ld, expected_pivots, expected_info =
    torch.linalg.ldl_factor_ex(a)
  assert_true(ld:allclose(expected_ld, 1e-9, 1e-9))
  assert_true(pivots:allclose(expected_pivots))
  assert_eq(info:item(), expected_info:item())
end)

test("ex aliases preserve dtypes", function()
  local factor = torch.cholesky_ex(matrix())
  assert_eq(factor:dtype(), "float64")
  local inverse = torch.inv_ex(matrix())
  assert_eq(inverse:dtype(), "float64")
  local lu = torch.lu_factor_ex(matrix())
  assert_eq(lu:dtype(), "float64")
end)

test("ex aliases validate tensor inputs", function()
  assert_error(function() torch.cholesky_ex(1) end, "tensor")
  assert_error(function() torch.inv_ex(1) end, "tensor")
  assert_error(function() torch.solve_ex(1, 2) end, "tensor")
end)
