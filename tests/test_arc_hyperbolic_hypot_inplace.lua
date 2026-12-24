-- arcsinh/arccosh/arctanh aliases and Tensor:hypot_.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.arcsinh aliases asinh", function()
  local input = t({-1, 0, 1})
  assert_true(torch.arcsinh(input):allclose(torch.asinh(input)))
end)

test("torch.arccosh aliases acosh", function()
  local input = t({1, 2})
  assert_true(torch.arccosh(input):allclose(torch.acosh(input)))
end)

test("torch.arctanh aliases atanh", function()
  local input = t({-0.5, 0.5})
  assert_true(torch.arctanh(input):allclose(torch.atanh(input)))
end)

test("Tensor arc-hyperbolic methods delegate", function()
  assert_true(t({1}):arcsinh():allclose(torch.asinh(t({1}))))
  assert_true(t({2}):arccosh():allclose(torch.acosh(t({2}))))
  assert_true(t({0.5}):arctanh():allclose(torch.atanh(t({0.5}))))
end)

test("Tensor:hypot_ updates in place", function()
  local input = t({3, 5})
  local result = input:hypot_(t({4, 12}))
  assert_true(result == input)
  assert_eq(input:totable(), {5, 13})
end)

test("aliases and hypot_ preserve dtypes", function()
  local input = t({1, 2})
  assert_eq(torch.arcsinh(input):dtype(), "float64")
  assert_eq(input:hypot_(t({1, 1})):dtype(), "float64")
end)

test("aliases and hypot_ validate inputs", function()
  assert_error(function() torch.arcsinh(1) end, "tensor")
  assert_error(function() torch.arccosh(t({0.5})) end, ">= 1")
  assert_error(function() torch.arctanh(t({1})) end, "(-1, 1)")
  assert_error(function() t({1}):hypot_(1) end, "tensor")
end)
