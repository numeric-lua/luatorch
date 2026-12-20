-- Additional special-function Tensor methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:expit", function()
  local input = t({0, 1})
  assert_true(input:expit():allclose(torch.expit(input)))
end)

test("Tensor:gammainc", function()
  local a, x = t({2, 3}), t({1, 2})
  assert_true(a:gammainc(x):allclose(torch.gammainc(a, x)))
end)

test("Tensor:gammaincc", function()
  local a, x = t({2, 3}), t({1, 2})
  assert_true(a:gammaincc(x):allclose(torch.gammaincc(a, x)))
end)

test("Tensor:gammaln", function()
  local input = t({1, 2, 3})
  assert_true(input:gammaln():allclose(torch.gammaln(input)))
end)

test("Tensor:psi", function()
  local input = t({1, 2, 3})
  assert_true(input:psi():allclose(torch.psi(input)))
end)

test("special methods preserve shapes and dtypes", function()
  local input = t({{1, 2}, {3, 4}})
  assert_shape(input:gammaln(), {2, 2})
  assert_eq(input:gammaln():dtype(), "float64")
  assert_eq(input:psi():dtype(), "float64")
end)

test("gammainc methods validate arguments", function()
  local input = t({2})
  assert_error(function() input:gammainc(1) end, "tensor")
  assert_error(function() input:gammaincc(1) end, "tensor")
end)
