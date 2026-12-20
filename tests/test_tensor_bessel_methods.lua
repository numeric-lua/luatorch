-- Tensor Bessel methods and shifted Chebyshev V.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:modified_bessel_i0", function()
  local input = t({0.5, 1.5})
  assert_true(input:modified_bessel_i0():allclose(
    torch.modified_bessel_i0(input)))
end)

test("Tensor:modified_bessel_i1", function()
  local input = t({0.5, 1.5})
  assert_true(input:modified_bessel_i1():allclose(
    torch.modified_bessel_i1(input)))
end)

test("Tensor:scaled_modified_bessel_k0", function()
  local input = t({0.5, 1.5})
  assert_true(input:scaled_modified_bessel_k0():allclose(
    torch.scaled_modified_bessel_k0(input)))
end)

test("Tensor:scaled_modified_bessel_k1", function()
  local input = t({0.5, 1.5})
  assert_true(input:scaled_modified_bessel_k1():allclose(
    torch.scaled_modified_bessel_k1(input)))
end)

test("Tensor:shifted_chebyshev_polynomial_v", function()
  local input = t({0.5})
  for _, n in ipairs({1, 2}) do
    assert_true(input:shifted_chebyshev_polynomial_v(n):allclose(
      torch.special.shifted_chebyshev_polynomial_v(input, n)))
  end
end)

test("Bessel methods preserve shapes and dtypes", function()
  local input = t({{0.5, 1.0}, {1.5, 2.0}})
  local output = input:modified_bessel_i0()
  assert_shape(output, {2, 2})
  assert_eq(output:dtype(), "float64")
end)

test("shifted Chebyshev validates degrees", function()
  assert_error(function()
    t({0.5}):shifted_chebyshev_polynomial_v(-1)
  end, "non-negative")
end)
