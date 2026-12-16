-- logdet, cond, eigvals, and symeig methods.

local torch = require("torch")

local a = torch.tensor({{2, 0}, {0, 4}}, {dtype = torch.float64})

test("torch.logdet returns log absolute determinant", function()
  assert_near(torch.logdet(a):item(), math.log(8), 1e-9)
  local reflection = torch.tensor({{0, 1}, {1, 0}}, {dtype = torch.float64})
  assert_near(torch.logdet(reflection):item(), 0, 1e-9)
end)

test("Tensor:logdet matches torch.logdet", function()
  assert_near(a:logdet():item(), math.log(8), 1e-9)
end)

test("Tensor:cond computes condition number", function()
  assert_near(a:cond(), 2, 1e-9)
  local b = torch.eye(2, 2, { dtype = torch.float64 })
  assert_near(b:cond(2), 1, 1e-9)
end)

test("Tensor:eigvals returns eigenvalues", function()
  local values = a:eigvals()
  assert_shape(values, {2, 2})
end)

test("Tensor:symeig returns eigenvalues and vectors", function()
  local values, vectors = a:symeig()
  assert_true(values:allclose(
    torch.tensor({2, 4}, {dtype = torch.float64})))
  assert_shape(vectors, {2, 2})
  local upper = a:symeig(true, true)
  assert_shape(upper, {2})
end)

test("new decomposition methods preserve dtypes", function()
  assert_eq(a:logdet():dtype(), "float64")
  assert_eq(a:eigvals():dtype(), "float64")
  assert_eq(a:symeig():dtype(), "float64")
end)

test("logdet validates its input", function()
  assert_error(function() torch.logdet(torch.ones(2)) end, "dimensions")
end)
