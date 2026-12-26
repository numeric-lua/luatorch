-- Matrix constraint checks: lower_cholesky, corr_cholesky, PD/PSD.

local torch = require("torch")
local d = require("torch.distributions")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("constraints.lower_cholesky checks triangular and positive diag", function()
  local c = d.constraints
  assert_eq(c.lower_cholesky:check(t({{2, 0}, {1, 3}})):item(), true)
  assert_eq(c.lower_cholesky:check(t({{2, 0}, {1, -3}})):item(), false)
  assert_eq(c.lower_cholesky:check(t({{2, 1}, {0, 3}})):item(), false)
end)

test("constraints.lower_cholesky rejects non-square", function()
  assert_eq(d.constraints.lower_cholesky:check(t({{1, 0, 0}, {0, 1, 0}})):item(),
    false)
end)

test("constraints.corr_cholesky checks unit row norms", function()
  local c = d.constraints
  assert_eq(c.corr_cholesky:check(t({{1, 0}, {0.6, 0.8}})):item(), true)
  assert_eq(c.corr_cholesky:check(t({{1, 0}, {0.5, 0.5}})):item(), false)
end)

test("constraints.positive_definite checks SPD matrices", function()
  local c = d.constraints
  assert_eq(c.positive_definite:check(t({{2, 1}, {1, 3}})):item(), true)
  assert_eq(c.positive_definite:check(t({{1, 2}, {2, 1}})):item(), false)
  assert_eq(c.positive_definite:check(t({{1, 2}, {0, 1}})):item(), false)
end)

test("constraints.positive_semidefinite allows zero eigenvalues", function()
  local c = d.constraints
  assert_eq(c.positive_semidefinite:check(t({{1, 1}, {1, 1}})):item(), true)
  assert_eq(c.positive_semidefinite:check(t({{1, 2}, {2, 1}})):item(), false)
end)

test("matrix checks return boolean tensors", function()
  local c = d.constraints
  assert_eq(c.lower_cholesky:check(t({{1, 0}, {0, 1}})):dtype(), "bool")
  assert_eq(c.positive_definite:check(t({{1, 0}, {0, 1}})):dtype(), "bool")
end)

test("matrix checks accept symmetric 3x3 matrices", function()
  local c = d.constraints
  local matrix = t({{4, 1, 0}, {1, 3, 1}, {0, 1, 2}})
  assert_eq(c.positive_definite:check(matrix):item(), true)
  assert_eq(c.positive_semidefinite:check(matrix):item(), true)
end)
