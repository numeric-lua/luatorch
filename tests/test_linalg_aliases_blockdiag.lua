-- Top-level legacy linalg aliases and block_diag.

local torch = require("torch")

local a = torch.tensor({{4, 3}, {6, 3}}, {dtype = torch.float64})
local b = torch.tensor({{1, 0}, {0, 1}}, {dtype = torch.float64})

test("block_diag assembles matrices", function()
  local result = torch.block_diag(
    torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64}),
    torch.tensor({{5}}, {dtype = torch.float64}))
  assert_eq(result:totable(), {{1, 2, 0}, {3, 4, 0}, {0, 0, 5}})
end)

test("block_diag accepts a table of blocks", function()
  local result = torch.block_diag({
    torch.tensor({{1}}, {dtype = torch.float64}),
    torch.tensor({{2, 3}}, {dtype = torch.float64}),
  })
  assert_eq(result:totable(), {{1, 0, 0}, {0, 2, 3}})
end)

test("torch.qr mirrors torch.linalg.qr", function()
  local q, r = torch.qr(a)
  local lq, lr = torch.linalg.qr(a)
  assert_true(q:allclose(lq))
  assert_true(r:allclose(lr))
end)

test("torch.svd reconstructs the input", function()
  local u, s, v = torch.svd(a)
  local reconstructed = u:mm(torch.diag(s)):mm(v)
  assert_true(reconstructed:allclose(a, 1e-8, 1e-8))
end)

test("torch.lu mirrors torch.linalg.lu", function()
  local packed, pivots = torch.lu(a)
  local expected, expected_pivots = torch.linalg.lu_factor(a)
  assert_true(packed:allclose(expected))
  assert_true(pivots:allclose(expected_pivots))
end)

test("torch.lu_solve solves a factorized system", function()
  local packed, pivots = torch.linalg.lu_factor(a)
  local x = torch.lu_solve(b, packed, pivots)
  assert_true(a:mm(x):allclose(b, 1e-8, 1e-8))
end)

test("block_diag validates its inputs", function()
  assert_error(function() torch.block_diag() end, "at least one")
  assert_error(function() torch.block_diag(torch.ones(2)) end, "2-D")
end)
