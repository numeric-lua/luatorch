-- Complex conjugate and resolve helpers.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.conj conjugates complex tensors", function()
  local complex = torch.complex(t({1, 2}), t({3, -4}))
  local result = torch.conj(complex)
  assert_true(torch.real(result):allclose(t({1, 2})))
  assert_true(torch.imag(result):allclose(t({-3, 4})))
end)

test("torch.conj leaves real tensors unchanged", function()
  local real = t({1, 2})
  assert_true(torch.conj(real):allclose(real))
end)

test("torch.conj_physical and Tensor:conj_physical", function()
  local complex = torch.complex(t({1}), t({2}))
  local result = complex:conj_physical()
  assert_true(torch.real(result):allclose(t({1})))
  assert_true(torch.imag(result):allclose(t({-2})))
  assert_true(torch.conj_physical(complex):allclose(result))
end)

test("torch.resolve_conj returns a tensor", function()
  local complex = torch.complex(t({1}), t({2}))
  local result = torch.resolve_conj(complex)
  assert_true(result == complex)
  assert_true(complex:resolve_conj() == complex)
end)

test("torch.resolve_neg returns a tensor", function()
  local input = t({1, -2})
  assert_true(torch.resolve_neg(input) == input)
  assert_true(input:resolve_neg() == input)
end)

test("resolve/conj methods preserve shapes and dtypes", function()
  local complex = torch.complex(t({{1, 2}}), t({{3, 4}}))
  assert_shape(complex:conj_physical(), {1, 2})
  assert_eq(complex:conj_physical():dtype(), "complex128")
  assert_shape(complex:resolve_conj(), {1, 2})
end)

test("conj helpers validate inputs", function()
  assert_error(function() torch.conj(1) end, "tensor")
  assert_error(function() torch.conj_physical(1) end, "tensor")
  assert_error(function() torch.resolve_conj(1) end, "tensor")
  assert_error(function() torch.resolve_neg(1) end, "tensor")
end)
