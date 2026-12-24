-- In-place erfcx/expit/negative/logaddexp/logaddexp2 methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:erfcx_ updates in place", function()
  local input = t({0, 1})
  assert_true(input:erfcx_() == input)
  assert_true(input:allclose(torch.erfcx(t({0, 1})), 1e-12, 1e-12))
end)

test("Tensor:expit_ updates in place", function()
  local input = t({0, 1})
  input:expit_()
  assert_near(input:get(1), 0.5, 1e-12)
  assert_near(input:get(2), 1 / (1 + math.exp(-1)), 1e-12)
end)

test("Tensor:negative_ updates in place", function()
  local input = t({1, -2})
  input:negative_()
  assert_eq(input:totable(), {-1, 2})
end)

test("Tensor:logaddexp_ updates in place", function()
  local input = t({0, 1})
  input:logaddexp_(t({0, 1}))
  assert_near(input:get(1), math.log(2), 1e-12)
  assert_near(input:get(2), 1 + math.log(2), 1e-12)
end)

test("Tensor:logaddexp2_ updates in place", function()
  local input = t({0, 1})
  input:logaddexp2_(t({0, 1}))
  assert_near(input:get(1), 1, 1e-12)
  assert_near(input:get(2), 2, 1e-12)
end)

test("new in-place methods preserve dtype", function()
  assert_eq(t({0}):erfcx_():dtype(), "float64")
  assert_eq(t({0}):expit_():dtype(), "float64")
  assert_eq(t({1}):negative_():dtype(), "float64")
  assert_eq(t({1}):logaddexp_(t({1})):dtype(), "float64")
end)

test("new in-place methods validate tensor args", function()
  assert_error(function() t({1}):logaddexp_(1) end, "tensor")
  assert_error(function() t({1}):logaddexp2_(1) end, "tensor")
end)
