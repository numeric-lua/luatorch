-- Tensor special-function methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:betainc and Tensor:betaincinv", function()
  local a, b = t({2}), t({3})
  local p = t({0.25})
  local x = a:betainc(b, p)
  assert_true(a:betaincinv(b, x):allclose(p, 1e-8, 1e-8))
end)

test("Tensor:betaln computes log beta", function()
  assert_near(t({1}):betaln(t({1})):item(), 0, 1e-12)
  assert_near(t({2}):betaln(t({1})):item(), -math.log(2), 1e-12)
end)

test("Tensor:multigammaln computes multivariate lgamma", function()
  assert_near(t({1}):multigammaln(1):item(), 0, 1e-12)
  local value = t({2}):multigammaln(2):item()
  assert_true(value == value)
end)

test("Tensor:zeta computes the Hurwitz zeta", function()
  assert_true(t({2}):zeta(t({1})):item() > 0)
end)

test("special methods broadcast shapes", function()
  local a = t({{1, 2}, {3, 4}})
  local b = t({2, 3})
  assert_shape(a:betaln(b), {2, 2})
  assert_shape(a:zeta(b), {2, 2})
end)

test("special methods preserve dtype", function()
  local x = t({2})
  assert_eq(x:betaln(x):dtype(), "float64")
  assert_eq(x:multigammaln(1):dtype(), "float64")
  assert_eq(x:zeta(x):dtype(), "float64")
end)

test("Tensor:zeta validates its argument", function()
  assert_error(function() t({2}):zeta(1) end, "tensor")
end)
