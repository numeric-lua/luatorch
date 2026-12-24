-- More in-place inverse trig/hyperbolic methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:arccos_ updates in place", function()
  local input = t({0.5})
  assert_true(input:arccos_() == input)
  assert_near(input:get(1), math.acos(0.5), 1e-12)
end)

test("Tensor:arctan_ updates in place", function()
  local input = t({1})
  input:arctan_()
  assert_near(input:get(1), math.pi / 4, 1e-12)
end)

test("Tensor:arcsinh_ updates in place", function()
  local input = t({0, 1})
  input:arcsinh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), math.log(1 + math.sqrt(2)), 1e-12)
end)

test("Tensor:arccosh_ updates in place", function()
  local input = t({1, 2})
  input:arccosh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), math.log(2 + math.sqrt(3)), 1e-12)
end)

test("Tensor:arctanh_ updates in place", function()
  local input = t({0, 0.5})
  input:arctanh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), 0.5 * math.log(3), 1e-12)
end)

test("new in-place methods preserve dtype", function()
  assert_eq(t({0.5}):arccos_():dtype(), "float64")
  assert_eq(t({1}):arctan_():dtype(), "float64")
  assert_eq(t({1}):arcsinh_():dtype(), "float64")
  assert_eq(t({1}):arccosh_():dtype(), "float64")
  assert_eq(t({0.5}):arctanh_():dtype(), "float64")
end)

test("new in-place methods validate domains", function()
  assert_error(function() t({0.5}):arccosh_() end, ">= 1")
  assert_error(function() t({1}):arctanh_() end, "(-1, 1)")
end)
