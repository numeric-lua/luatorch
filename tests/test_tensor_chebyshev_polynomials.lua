-- Tensor Chebyshev polynomial methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:chebyshev_polynomial_u", function()
  local input = t({0.5})
  assert_near(input:chebyshev_polynomial_u(1):get(1), 1, 1e-12)
  assert_near(input:chebyshev_polynomial_u(2):get(1), 0, 1e-12)
end)

test("Tensor:chebyshev_polynomial_v", function()
  local input = t({0.5})
  assert_near(input:chebyshev_polynomial_v(1):get(1), 0, 1e-12)
  assert_near(input:chebyshev_polynomial_v(2):get(1), -1, 1e-12)
end)

test("Tensor:chebyshev_polynomial_w", function()
  local input = t({0.5})
  assert_near(input:chebyshev_polynomial_w(1):get(1), 2, 1e-12)
  assert_near(input:chebyshev_polynomial_w(2):get(1), 1, 1e-12)
end)

test("Tensor:shifted_chebyshev_polynomial_t", function()
  local input = t({0.5})
  assert_near(input:shifted_chebyshev_polynomial_t(1):get(1), 0, 1e-12)
  assert_near(input:shifted_chebyshev_polynomial_t(2):get(1), -1, 1e-12)
end)

test("Tensor:shifted_chebyshev_polynomial_u", function()
  local input = t({0.5})
  assert_near(input:shifted_chebyshev_polynomial_u(1):get(1), 0, 1e-12)
  assert_near(input:shifted_chebyshev_polynomial_u(2):get(1), -1, 1e-12)
end)

test("Chebyshev methods preserve shapes and dtypes", function()
  local input = t({{0.25, 0.5}, {0.75, 1.0}})
  local output = input:chebyshev_polynomial_u(2)
  assert_shape(output, {2, 2})
  assert_eq(output:dtype(), "float64")
end)

test("Chebyshev methods validate degrees", function()
  local input = t({0.5})
  assert_error(function() input:chebyshev_polynomial_u(-1) end,
    "non-negative")
  assert_error(function() input:shifted_chebyshev_polynomial_t(1.5) end,
    "integer")
end)
