-- Additional orthogonal polynomials: Legendre, Laguerre, shifted Chebyshev.

local torch = require("torch")

test("legendre_polynomial_p follows the recurrence", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.legendre_polynomial_p(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.legendre_polynomial_p(x, 1):totable(), {0, 1, 2})
  assert_eq(torch.legendre_polynomial_p(x, 2):totable(), {-0.5, 1, 5.5})
  assert_eq(torch.legendre_polynomial_p(x, 3):totable(), {0, 1, 17})
end)

test("laguerre_polynomial_l follows the recurrence", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.laguerre_polynomial_l(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.laguerre_polynomial_l(x, 1):totable(), {1, 0, -1})
  assert_eq(torch.laguerre_polynomial_l(x, 2):totable(), {1, -0.5, -1})
  assert_near(torch.laguerre_polynomial_l(x, 3):get(2), -2 / 3, 1e-12)
end)

test("shifted_chebyshev_polynomial_t shifts the input", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.shifted_chebyshev_polynomial_t(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.shifted_chebyshev_polynomial_t(x, 1):totable(), {-1, 1, 3})
  assert_eq(torch.shifted_chebyshev_polynomial_t(x, 2):totable(), {1, 1, 17})
  assert_eq(torch.shifted_chebyshev_polynomial_t(x, 3):totable(), {-1, 1, 99})
end)

test("shifted_chebyshev_polynomial_u shifts the input", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.shifted_chebyshev_polynomial_u(x, 1):totable(), {-2, 2, 6})
  assert_eq(torch.shifted_chebyshev_polynomial_u(x, 2):totable(), {3, 3, 35})
  assert_eq(torch.shifted_chebyshev_polynomial_u(x, 3):totable(), {-4, 4, 204})
end)

test("shifted_chebyshev_polynomial_v and w differ by their edge terms", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.shifted_chebyshev_polynomial_v(x, 2):totable(), {5, 1, 29})
  assert_eq(torch.shifted_chebyshev_polynomial_w(x, 2):totable(), {1, 5, 41})
  assert_eq(torch.special.shifted_chebyshev_polynomial_t(x, 2):totable(),
    torch.shifted_chebyshev_polynomial_t(x, 2):totable())
end)

test("new polynomials preserve dtype, shape, and gradients", function()
  local x = torch.tensor({{-1, 0}, {1, 2}}, {dtype = torch.float64,
    requires_grad = true})
  local values = torch.legendre_polynomial_p(x, 3)
  assert_shape(values, {2, 2})
  assert_eq(values:dtype(), "float64")
  values:sum():backward()
  assert_shape(x:grad(), {2, 2})
  assert_eq(torch.special.laguerre_polynomial_l(x, 2):sizes(), {2, 2})
end)

test("new polynomials validate degree and input", function()
  local x = torch.zeros(2)
  assert_error(function() torch.legendre_polynomial_p(x, -1) end,
    "non-negative")
  assert_error(function() torch.laguerre_polynomial_l(x, 1.5) end,
    "integer")
  assert_error(function() torch.shifted_chebyshev_polynomial_u(1, 2) end,
    "expects a tensor")
end)
