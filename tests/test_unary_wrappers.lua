local torch = require("torch")

local names = {
  "neg", "rsqrt", "sin", "cos", "tan", "asin", "acos", "atan",
  "sinh", "cosh", "floor", "ceil", "round", "trunc", "sign",
}

test("unary functional wrappers mirror the Tensor methods", function()
  local sample = torch.tensor({0.25, 0.5}, {dtype = torch.float64})
  for _, name in ipairs(names) do
    assert_eq(type(torch[name]), "function", "missing torch." .. name)
    assert_near(torch[name](sample):totable(), sample[name](sample):totable(),
      0, "torch." .. name .. " differs from Tensor:" .. name)
  end
end)

test("unary wrappers validate their input", function()
  for _, name in ipairs(names) do
    assert_error(function() torch[name](1) end, "expects a tensor")
  end
end)
