-- Inverse-trig Tensor methods and shifted Chebyshev W.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:arcsin and Tensor:arccos", function()
  local input = t({0.5})
  assert_near(input:arcsin():get(1), math.asin(0.5), 1e-12)
  assert_near(input:arccos():get(1), math.acos(0.5), 1e-12)
end)

test("Tensor:arctan", function()
  local input = t({1})
  assert_near(input:arctan():get(1), math.pi / 4, 1e-12)
end)

test("Tensor:arctan2", function()
  local y = t({1})
  local x = t({1})
  assert_near(y:arctan2(x):get(1), math.pi / 4, 1e-12)
end)

test("Tensor:shifted_chebyshev_polynomial_w", function()
  local input = t({0.5})
  for _, n in ipairs({1, 2}) do
    assert_true(input:shifted_chebyshev_polynomial_w(n):allclose(
      torch.special.shifted_chebyshev_polynomial_w(input, n)))
  end
end)

test("new methods preserve shapes and dtypes", function()
  local input = t({{0.25, 0.5}, {0.75, 1.0}})
  assert_shape(input:arcsin(), {2, 2})
  assert_eq(input:arcsin():dtype(), "float64")
  assert_eq(input:arccos():dtype(), "float64")
end)

test("arctan2 validates tensor argument", function()
  assert_error(function() t({1}):arctan2(1) end, "tensor")
end)

test("shifted Chebyshev validates degree", function()
  assert_error(function()
    t({0.5}):shifted_chebyshev_polynomial_w(-1)
  end, "non-negative")
end)
