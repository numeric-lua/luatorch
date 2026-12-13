-- Legacy aliases: matrix_rank, pinverse, eig, symeig, potrf.

local torch = require("torch")

local a = torch.tensor({{2, 1}, {1, 2}}, {dtype = torch.float64})

test("matrix_rank detects full and deficient rank", function()
  assert_eq(torch.matrix_rank(a), 2)
  local deficient = torch.tensor({{1, 2}, {2, 4}}, {dtype = torch.float64})
  assert_eq(torch.matrix_rank(deficient), 1)
end)

test("pinverse satisfies the Moore-Penrose identity", function()
  local inverse = torch.pinverse(a)
  assert_true(a:mm(inverse):allclose(
    torch.eye(2, 2, {dtype = torch.float64}), 1e-8, 1e-8))
end)

test("symeig returns eigenvalues and vectors", function()
  local values, vectors = torch.symeig(a)
  assert_true(values:allclose(torch.tensor({1, 3}, {dtype = torch.float64})))
  assert_shape(vectors, {2, 2})
end)

test("eig returns the general eigendecomposition", function()
  local values, vectors = torch.eig(a)
  assert_shape(values, {2, 2})
  assert_shape(vectors, {2, 2, 2})
end)

test("potrf matches cholesky", function()
  assert_true(torch.potrf(a):allclose(torch.cholesky(a)))
end)

test("legacy aliases preserve dtypes", function()
  assert_eq(type(torch.matrix_rank(a)), "number")
  assert_eq(torch.pinverse(a):dtype(), "float64")
  assert_eq(torch.potrf(a):dtype(), "float64")
end)

test("legacy aliases validate inputs", function()
  assert_error(function() torch.matrix_rank(torch.ones(2)) end, "matrix")
  assert_error(function() torch.potrf(torch.ones(2)) end, "2")
end)
