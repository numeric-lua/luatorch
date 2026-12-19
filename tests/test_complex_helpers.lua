-- Complex construction and angle helpers.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.view_as_complex reads last dimension pairs", function()
  local real_imag = t({{1, 0}, {0, 1}})
  local complex = torch.view_as_complex(real_imag)
  assert_eq(complex:dtype(), "complex128")
  assert_true(torch.real(complex):allclose(t({1, 0})))
  assert_true(torch.imag(complex):allclose(t({0, 1})))
end)

test("Tensor:view_as_complex matches top-level", function()
  local pairs = t({{3, 4}})
  assert_true(pairs:view_as_complex():allclose(
    torch.view_as_complex(pairs)))
end)

test("torch.angle for complex tensors", function()
  local complex = torch.complex(t({1, 0}), t({0, 1}))
  local angles = torch.angle(complex)
  assert_near(angles:get(1), 0, 1e-9)
  assert_near(angles:get(2), math.pi / 2, 1e-9)
end)

test("torch.angle for real tensors", function()
  local input = t({2, -3})
  assert_eq(torch.angle(input):totable(), {0, math.pi})
end)

test("Tensor:angle delegates to torch.angle", function()
  local complex = torch.complex(t({1}), t({1}))
  assert_near(complex:angle():get(1), math.pi / 4, 1e-9)
end)

test("torch.polar constructs complex values", function()
  local complex = torch.polar(t({2}), t({math.pi / 2}))
  assert_near(torch.real(complex):get(1), 0, 1e-9)
  assert_near(torch.imag(complex):get(1), 2, 1e-9)
end)

test("complex helpers validate inputs", function()
  assert_error(function() torch.view_as_complex(t({1, 2, 3})) end,
    "last dimension 2")
  assert_error(function() torch.angle(1) end, "tensor")
  assert_error(function() torch.polar(1, t({0})) end, "tensors")
end)
