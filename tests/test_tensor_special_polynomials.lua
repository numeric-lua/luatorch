-- Tensor special-function polynomial methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:airy_ai", function()
  assert_true(t({0.5}):airy_ai():allclose(t({0.2316936064808337}), 1e-8,
    1e-8))
end)

test("Tensor:chebyshev_polynomial_t", function()
  local input = t({0.5})
  assert_near(input:chebyshev_polynomial_t(1):get(1), 0.5, 1e-12)
  assert_near(input:chebyshev_polynomial_t(2):get(1), -0.5, 1e-12)
end)

test("Tensor:legendre_polynomial_p", function()
  local input = t({0.5})
  assert_near(input:legendre_polynomial_p(1):get(1), 0.5, 1e-12)
  assert_near(input:legendre_polynomial_p(2):get(1), -0.125, 1e-12)
end)

test("Tensor:laguerre_polynomial_l", function()
  local input = t({0.5})
  assert_near(input:laguerre_polynomial_l(1):get(1), 0.5, 1e-12)
  assert_near(input:laguerre_polynomial_l(2):get(1), 0.125, 1e-12)
end)

test("Tensor:hermite_polynomial_h", function()
  local input = t({0.5})
  assert_near(input:hermite_polynomial_h(1):get(1), 1.0, 1e-12)
  assert_near(input:hermite_polynomial_h(2):get(1), -1.0, 1e-12)
end)

test("polynomial methods preserve shapes and dtypes", function()
  local input = t({{0.25, 0.5}, {0.75, 1.0}})
  local output = input:legendre_polynomial_p(3)
  assert_shape(output, {2, 2})
  assert_eq(output:dtype(), "float64")
end)

test("polynomial methods validate degrees", function()
  local input = t({0.5})
  assert_error(function() input:chebyshev_polynomial_t(-1) end, "non-negative")
  assert_error(function() input:legendre_polynomial_p(1.5) end, "integer")
end)
