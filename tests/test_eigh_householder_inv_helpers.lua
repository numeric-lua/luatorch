-- Top-level eigh/householder_product/inv, Tensor:inv and is_inference.

local torch = require("torch")

local function spd()
  return torch.tensor({{2, 1}, {1, 3}}, { dtype = torch.float64 })
end

test("torch.eigh returns eigenvalues and eigenvectors", function()
  local values, vectors = torch.eigh(spd())
  assert_shape(values, {2})
  assert_shape(vectors, {2, 2})
  assert_true(vectors:mm(vectors:t()):allclose(torch.eye(2, 2,
    { dtype = torch.float64 }), 1e-8, 1e-8))
end)

test("torch.householder_product reconstructs Q", function()
  local a = spd()
  local packed, tau = torch.geqrf(a)
  local q = torch.householder_product(packed, tau)
  local expected = torch.orgqr(packed, tau)
  assert_true(q:allclose(expected, 1e-9, 1e-9))
end)

test("torch.inv computes the inverse", function()
  local a = spd()
  local inverse = torch.inv(a)
  assert_true(a:mm(inverse):allclose(torch.eye(2, 2,
    { dtype = torch.float64 }), 1e-8, 1e-8))
end)

test("Tensor:inv delegates", function()
  local a = spd()
  assert_true(a:inv():allclose(torch.inv(a), 1e-12, 1e-12))
end)

test("Tensor:is_inference returns false", function()
  assert_eq(spd():is_inference(), false)
end)

test("new helpers preserve dtypes", function()
  local values, vectors = torch.eigh(spd())
  assert_eq(values:dtype(), "float64")
  assert_eq(vectors:dtype(), "float64")
  assert_eq(spd():inv():dtype(), "float64")
end)

test("new helpers validate inputs", function()
  assert_error(function() torch.eigh(torch.ones(2)) end, "matrix")
  assert_error(function() torch.householder_product(torch.ones(2, 2),
    torch.ones(3)) end, "tau")
  assert_error(function() torch.inv(torch.ones(2)) end, "dimensions")
end)
