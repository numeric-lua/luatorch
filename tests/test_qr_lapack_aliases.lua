-- geqrf/orgqr/ormqr and top-level solve_triangular/ldl_solve aliases.

local torch = require("torch")

local function matrix()
  return torch.tensor({{1, 2, 3}, {4, 5, 6}, {7, 8, 10}},
    { dtype = torch.float64 })
end

test("torch.geqrf and orgqr match linalg.qr", function()
  local a = matrix()
  local packed, tau = torch.geqrf(a)
  local q = torch.orgqr(packed, tau)
  local qr, r = torch.linalg.qr(a)
  assert_true(q:allclose(qr, 1e-8, 1e-8))
  assert_true(packed:triu():allclose(r, 1e-8, 1e-8))
end)

test("geqrf packed factors reconstruct the original matrix", function()
  local a = matrix()
  local packed, tau = torch.geqrf(a)
  local q = torch.orgqr(packed, tau)
  assert_true(q:mm(packed:triu()):allclose(a, 1e-8, 1e-8))
  assert_eq(tau:sizes()[1], 3)
end)

test("torch.ormqr left multiplication matches Q C and Q^T C", function()
  local a = matrix()
  local packed, tau = torch.geqrf(a)
  local q = torch.orgqr(packed, tau)
  local c = torch.tensor({{1}, {2}, {3}}, { dtype = torch.float64 })
  assert_true(torch.ormqr(packed, tau, c, true, false):allclose(
    q:mm(c), 1e-8, 1e-8))
  assert_true(torch.ormqr(packed, tau, c, true, true):allclose(
    q:t():mm(c), 1e-8, 1e-8))
end)

test("torch.ormqr right multiplication matches C Q and C Q^T", function()
  local a = matrix()
  local packed, tau = torch.geqrf(a)
  local q = torch.orgqr(packed, tau)
  local c = torch.tensor({{1, 2, 3}}, { dtype = torch.float64 })
  assert_true(torch.ormqr(packed, tau, c, false, false):allclose(
    c:mm(q), 1e-8, 1e-8))
  assert_true(torch.ormqr(packed, tau, c, false, true):allclose(
    c:mm(q:t()), 1e-8, 1e-8))
end)

test("torch.solve_triangular aliases linalg", function()
  local upper = torch.tensor({{2, 1}, {0, 3}}, { dtype = torch.float64 })
  local rhs = torch.tensor({{4}, {6}}, { dtype = torch.float64 })
  local solution = torch.solve_triangular(upper, rhs, { upper = true })
  assert_true(upper:mm(solution):allclose(rhs, 1e-9, 1e-9))
end)

test("torch.ldl_solve aliases linalg", function()
  local a = torch.tensor({{4, 1}, {1, 3}}, { dtype = torch.float64 })
  local ld, pivots = torch.linalg.ldl_factor(a)
  local rhs = a:mm(torch.tensor({{1}, {2}}, { dtype = torch.float64 }))
  local solution = torch.ldl_solve(ld, pivots, rhs)
  assert_true(solution:allclose(
    torch.tensor({{1}, {2}}, { dtype = torch.float64 }), 1e-8, 1e-8))
end)

test("QR/LAPACK helpers preserve dtypes and validate inputs", function()
  local packed, tau = torch.geqrf(matrix())
  assert_eq(packed:dtype(), "float64")
  assert_eq(torch.orgqr(packed, tau):dtype(), "float64")
  assert_error(function() torch.geqrf(torch.ones(3)) end, "2-D")
  assert_error(function()
    torch.orgqr(torch.ones(2, 2), torch.ones(3))
  end, "tau")
end)
