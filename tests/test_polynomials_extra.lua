-- Orthogonal polynomials: Chebyshev T/U/V/W and Hermite H.

local torch = require("torch")

test("chebyshev_polynomial_t follows the recurrence", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.chebyshev_polynomial_t(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.chebyshev_polynomial_t(x, 1):totable(), {0, 1, 2})
  assert_eq(torch.chebyshev_polynomial_t(x, 2):totable(), {-1, 1, 7})
  assert_eq(torch.chebyshev_polynomial_t(x, 3):totable(), {0, 1, 26})
  assert_eq(torch.special.chebyshev_polynomial_t(x, 3):totable(),
    {0, 1, 26})
end)

test("chebyshev_polynomial_u follows the recurrence", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.chebyshev_polynomial_u(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.chebyshev_polynomial_u(x, 1):totable(), {0, 2, 4})
  assert_eq(torch.chebyshev_polynomial_u(x, 2):totable(), {-1, 3, 15})
end)

test("chebyshev_polynomial_v and w use third/fourth kind starts", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.chebyshev_polynomial_v(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.chebyshev_polynomial_v(x, 1):totable(), {-1, 1, 3})
  assert_eq(torch.chebyshev_polynomial_v(x, 2):totable(), {-1, 1, 11})
  assert_eq(torch.chebyshev_polynomial_w(x, 1):totable(), {1, 3, 5})
  assert_eq(torch.chebyshev_polynomial_w(x, 2):totable(), {-1, 5, 19})
end)

test("hermite_polynomial_h follows the physicist recurrence", function()
  local x = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.hermite_polynomial_h(x, 0):totable(), {1, 1, 1})
  assert_eq(torch.hermite_polynomial_h(x, 1):totable(), {0, 2, 4})
  assert_eq(torch.hermite_polynomial_h(x, 2):totable(), {-2, 2, 14})
  assert_eq(torch.hermite_polynomial_h(x, 3):totable(), {0, -4, 40})
end)

test("special polynomial aliases share the implementation", function()
  local x = torch.tensor({-1, 0.5}, {dtype = torch.float64})
  assert_eq(torch.special.chebyshev_polynomial_u(x, 2):totable(),
    torch.chebyshev_polynomial_u(x, 2):totable())
  assert_eq(torch.special.chebyshev_polynomial_v(x, 2):totable(),
    torch.chebyshev_polynomial_v(x, 2):totable())
  assert_eq(torch.special.chebyshev_polynomial_w(x, 2):totable(),
    torch.chebyshev_polynomial_w(x, 2):totable())
  assert_eq(torch.special.hermite_polynomial_h(x, 2):totable(),
    torch.hermite_polynomial_h(x, 2):totable())
end)

test("polynomials preserve dtype, shape, and gradients", function()
  local x = torch.tensor({{-1, 0}, {1, 2}}, {dtype = torch.float64,
    requires_grad = true})
  local values = torch.chebyshev_polynomial_t(x, 4)
  assert_shape(values, {2, 2})
  assert_eq(values:dtype(), "float64")
  values:sum():backward()
  assert_shape(x:grad(), {2, 2})
end)

test("polynomials validate degree and input", function()
  local x = torch.zeros(2)
  assert_error(function() torch.chebyshev_polynomial_t(x, -1) end,
    "non-negative")
  assert_error(function() torch.hermite_polynomial_h(x, 1.5) end,
    "integer")
  assert_error(function() torch.chebyshev_polynomial_u(1, 2) end,
    "expects a tensor")
end)
