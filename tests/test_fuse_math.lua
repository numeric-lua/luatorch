local torch = require("torch")

test("fusion covers the extended unary math set", function()
  local x = torch.linspace(-1.0, 1.0, 11)
  local cases = { "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
    "cosh", "floor", "ceil", "round", "log1p", "expm1", "erf", "sign",
    "square", "rsqrt" }
  for _, name in ipairs(cases) do
    local input = x
    if name == "log1p" then input = x:abs():add(1) end
    if name == "rsqrt" then input = x:abs():add(0.5) end
    if name == "erf" then input = x end
    local fused = torch.fuse(function(t) return t[name](t) end)
    local expected = input[name](input)
    local actual = fused(input)
    for i = 1, input:numel() do
      assert_near(actual:get(i), expected:get(i), 1e-5)
    end
  end
end)

test("fused expressions mix transcendentals", function()
  local x = torch.linspace(-1.0, 1.0, 9)
  local fused = torch.fuse(function(t)
    return t:sin():mul(t:cos()):add(t:square()):div(t:abs():add(1))
  end)
  local expected = x:sin():mul(x:cos()):add(x:square())
    :div(x:abs():add(1))
  local actual = fused(x)
  for i = 1, x:numel() do
    assert_near(actual:get(i), expected:get(i), 1e-5)
  end
end)

test("fusion supports maximum, minimum and hypot", function()
  local a = torch.tensor({ -2.0, 0.0, 3.0, 5.0 })
  local b = torch.tensor({ 1.0, -1.0, 2.0, 4.0 })
  local cases = {
    { "maximum", function(x, y) return x:maximum(y) end },
    { "minimum", function(x, y) return x:minimum(y) end },
    { "hypot", function(x, y) return x:hypot(y) end },
  }
  for _, case in ipairs(cases) do
    local fused = torch.fuse(function(x, y) return x[case[1]](x, y) end)
    local actual = fused(a, b)
    local expected = case[2](a, b)
    for i = 1, a:numel() do
      assert_near(actual:get(i), expected:get(i), 1e-6)
    end
  end
end)
