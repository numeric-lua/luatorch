-- Top-level clip/fix/truediv/sgn aliases and Tensor methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.clip clamps values", function()
  assert_eq(torch.clip(t({-2, 0.5, 3}), -1, 2):totable(), {-1, 0.5, 2})
  assert_eq(torch.clip(t({-2, 3}), nil, 1):totable(), {-2, 1})
end)

test("torch.fix truncates toward zero", function()
  assert_eq(torch.fix(t({2.9, -2.9})):totable(), {2, -2})
end)

test("torch.truediv and Tensor:truediv divide", function()
  assert_eq(torch.truediv(t({5, 6}), 2):totable(), {2.5, 3})
  assert_eq(t({5, 6}):truediv(2):totable(), {2.5, 3})
end)

test("torch.sgn handles real and complex tensors", function()
  assert_eq(torch.sgn(t({-3, 0, 4})):totable(), {-1, 0, 1})
  local complex = torch.complex(torch.tensor({3, 0}, { dtype = torch.float64 }),
    torch.tensor({4, 0}, { dtype = torch.float64 }))
  local signs = torch.sgn(complex)
  assert_near(signs:real():get(1), 0.6, 1e-12)
  assert_near(signs:imag():get(1), 0.8, 1e-12)
  assert_near(signs:real():get(2), 0, 1e-12)
end)

test("Tensor:sgn delegates", function()
  assert_eq(t({-1, 2}):sgn():totable(), {-1, 1})
end)

test("new helpers preserve shapes and dtypes", function()
  local input = t({{-2, 0.5}, {1.5, 3}})
  assert_shape(torch.clip(input, -1, 2), {2, 2})
  assert_eq(torch.fix(input):dtype(), "float64")
  assert_eq(input:sgn():dtype(), "float64")
end)

test("new helpers validate tensor inputs", function()
  assert_error(function() torch.clip(1, 0, 2) end, "tensor")
  assert_error(function() torch.fix(1) end, "tensor")
  assert_error(function() torch.sgn(1) end, "tensor")
  assert_error(function() torch.truediv(1, 2) end, "tensor")
end)
