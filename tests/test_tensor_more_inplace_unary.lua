-- detach_ and in-place inverse hyperbolic/arcsin methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:detach_ removes requires_grad", function()
  local input = torch.tensor({1, 2}, { dtype = torch.float64,
    requires_grad = true })
  local result = input:detach_()
  assert_true(result == input)
  assert_eq(input:requires_grad(), false)
end)

test("Tensor:asinh_ updates in place", function()
  local input = t({0, 1})
  input:asinh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), math.log(1 + math.sqrt(2)), 1e-12)
end)

test("Tensor:acosh_ updates in place", function()
  local input = t({1, 2})
  input:acosh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), math.log(2 + math.sqrt(3)), 1e-12)
end)

test("Tensor:atanh_ updates in place", function()
  local input = t({0, 0.5})
  input:atanh_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), 0.5 * math.log(3), 1e-12)
end)

test("Tensor:arcsin_ updates in place", function()
  local input = t({0, 0.5})
  input:arcsin_()
  assert_near(input:get(1), 0, 1e-12)
  assert_near(input:get(2), math.asin(0.5), 1e-12)
end)

test("in-place unary methods preserve dtype", function()
  assert_eq(t({1}):asinh_():dtype(), "float64")
  assert_eq(t({1}):acosh_():dtype(), "float64")
  assert_eq(t({0.5}):atanh_():dtype(), "float64")
  assert_eq(t({0.5}):arcsin_():dtype(), "float64")
end)

test("in-place unary methods validate domains", function()
  assert_error(function() t({0.5}):acosh_() end, ">= 1")
  assert_error(function() t({1}):atanh_() end, "(-1, 1)")
end)
