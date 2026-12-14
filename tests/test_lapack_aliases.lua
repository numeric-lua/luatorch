-- Legacy LAPACK aliases: gesv, getri, potri, syev, syevd.

local torch = require("torch")

local a = torch.tensor({{4, 0}, {0, 9}}, {dtype = torch.float64})
local b = torch.tensor({4, 9}, {dtype = torch.float64})

test("gesv solves a linear system", function()
  assert_eq(torch.gesv(b, a):totable(), {1, 1})
end)

test("getri inverts a matrix", function()
  local inverse = torch.getri(a)
  assert_true(a:mm(inverse):allclose(torch.eye(2, 2,
    {dtype = torch.float64}), 1e-9, 1e-9))
end)

test("potri inverts from a Cholesky factor", function()
  local factor = torch.cholesky(a)
  local inverse = torch.potri(factor)
  assert_true(a:mm(inverse):allclose(torch.eye(2, 2,
    {dtype = torch.float64}), 1e-9, 1e-9))
end)

test("syev returns symmetric eigenvalues", function()
  local values, vectors = torch.syev(a)
  assert_true(values:allclose(torch.tensor({4, 9},
    {dtype = torch.float64})))
  assert_shape(vectors, {2, 2})
end)

test("syevd matches syev", function()
  local first_values, first_vectors = torch.syev(a)
  local second_values, second_vectors = torch.syevd(a)
  assert_true(first_values:allclose(second_values))
  assert_true(first_vectors:allclose(second_vectors))
end)

test("aliases preserve dtypes and upper flag", function()
  assert_eq(torch.getri(a):dtype(), "float64")
  assert_eq(torch.syev(a):dtype(), "float64")
  local upper = torch.syev(a, "U")
  assert_shape(upper, {2})
end)

test("LAPACK aliases validate inputs", function()
  assert_error(function() torch.getri(torch.ones(2)) end, "dimensions")
  assert_error(function() torch.potri(torch.ones(2)) end, "matrix")
  assert_error(function() torch.gesv(torch.ones(2), torch.ones(2)) end, "dimensions")
end)
