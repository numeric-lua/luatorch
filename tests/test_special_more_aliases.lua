-- Top-level special-function aliases.

local torch = require("torch")

test("expit is the logistic function", function()
  local x = torch.tensor({0, 1}, {dtype = torch.float64})
  local y = torch.expit(x)
  assert_near(y:get(1), 0.5, 1e-12)
  assert_near(y:get(2), 1 / (1 + math.exp(-1)), 1e-12)
end)

test("zeta evaluates the Hurwitz zeta function", function()
  local x = torch.tensor({2}, {dtype = torch.float64})
  local y = torch.zeta(x, 1)
  assert_near(y:get(1), math.pi * math.pi / 6, 1e-9)
end)

test("psi evaluates the digamma function", function()
  local y = torch.psi(torch.tensor({1}, {dtype = torch.float64}))
  assert_near(y:get(1), -0.5772156649015329, 1e-12)
end)

test("gammaln evaluates the log-gamma function", function()
  local y = torch.gammaln(torch.tensor({5}, {dtype = torch.float64}))
  assert_near(y:get(1), math.log(24), 1e-12)
end)

test("gammainc and gammaincc are complementary", function()
  local a = torch.tensor({1, 2}, {dtype = torch.float64})
  local x = torch.tensor({1, 3}, {dtype = torch.float64})
  local lower = torch.gammainc(a, x)
  local upper = torch.gammaincc(a, x)
  for i = 1, 2 do
    assert_near(lower:get(i) + upper:get(i), 1, 1e-9)
  end
end)

test("aliases accept scalar second arguments and preserve dtypes", function()
  local x = torch.tensor({2}, {dtype = torch.float64})
  assert_near(torch.zeta(x, 1):get(1), math.pi * math.pi / 6, 1e-9)
  assert_eq(torch.gammainc(torch.tensor({1},
    {dtype = torch.float32}), 1):dtype(), "float32")
  assert_eq(torch.expit(torch.tensor({0}, {dtype = torch.float16}))
    :dtype(), "float16")
end)

test("special aliases validate tensors", function()
  assert_error(function() torch.expit(1) end, "expects a tensor")
  assert_error(function() torch.zeta(1, 2) end, "expects a tensor")
  assert_error(function() torch.psi(1) end, "expects a tensor")
  assert_error(function() torch.gammaln(1) end, "expects a tensor")
  assert_error(function() torch.gammainc(1, 2) end, "expects a tensor")
  assert_error(function() torch.gammaincc(1, 2) end, "expects a tensor")
end)
