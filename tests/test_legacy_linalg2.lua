-- Legacy top-level linalg aliases: chain_matmul, triangular_solve, lstsq,
-- solve, cholesky.

local torch = require("torch")

local a = torch.tensor({{4, 0}, {0, 9}}, {dtype = torch.float64})
local b = torch.tensor({4, 9}, {dtype = torch.float64})

test("chain_matmul multiplies a sequence", function()
  local identity = torch.eye(2, 2, {dtype = torch.float64})
  assert_true(torch.chain_matmul(a, identity):allclose(a))
  assert_true(torch.chain_matmul({ identity, a }):allclose(a))
end)

test("triangular_solve solves an upper system", function()
  local x = torch.triangular_solve(b, a, true)
  assert_eq(x:totable(), {1, 1})
end)

test("triangular_solve supports transpose", function()
  local x = torch.triangular_solve(b, a, false, true)
  assert_near(x:get(1), 1, 1e-12)
  assert_near(x:get(2), 1, 1e-12)
end)

test("lstsq solves a least-squares problem", function()
  local design = torch.tensor({{1, 0}, {0, 1}, {1, 1}},
    {dtype = torch.float64})
  local target = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  local solution = torch.lstsq(target, design)
  assert_shape(solution, {2})
  assert_near(solution:get(1), 1, 1e-8)
  assert_near(solution:get(2), 2, 1e-8)
end)

test("solve returns the solution and factor", function()
  local solution, packed, pivots = torch.solve(b, a)
  assert_eq(solution:totable(), {1, 1})
  assert_shape(packed, {2, 2})
  assert_eq(pivots:dtype(), "int32")
end)

test("cholesky returns the lower factor", function()
  local factor = torch.cholesky(a)
  assert_true(factor:mm(factor:t()):allclose(a))
  local upper = torch.cholesky(a, true)
  assert_true(upper:t():mm(upper):allclose(a))
end)

test("legacy linalg aliases validate inputs", function()
  assert_error(function() torch.chain_matmul({}) end, "two tensors")
  assert_error(function() torch.cholesky(torch.ones(2)) end, "2")
end)
