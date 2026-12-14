-- Regularized incomplete beta and beta log-gamma helpers.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("betainc matches the uniform beta CDF", function()
  local result = torch.betainc(t({1}), t({1}), t({0.25}))
  assert_near(result:item(), 0.25, 1e-10)
end)

test("betainc is symmetric for equal parameters", function()
  local values = t({0.2, 0.5, 0.8})
  local one = torch.betainc(t({2}), t({2}), values)
  local two = torch.betainc(t({2}), t({2}), values:flip(1))
  assert_true(one:allclose(two:flip(1), 1e-9, 1e-9))
end)

test("betaincinv inverts betainc", function()
  local a, b = t({2, 3}), t({3, 5})
  local p = t({0.2, 0.7})
  local x = torch.betaincinv(a, b, p)
  local recovered = torch.betainc(a, b, x)
  assert_true(recovered:allclose(p, 1e-8, 1e-8))
end)

test("torch.special exposes beta functions", function()
  local a, b, x = t({2}), t({3}), t({0.4})
  assert_true(torch.special.betainc(a, b, x):allclose(
    torch.betainc(a, b, x)))
  assert_true(torch.special.betaincinv(a, b, x):allclose(
    torch.betaincinv(a, b, x)))
  assert_true(torch.special.betaln(a, b):allclose(torch.betaln(a, b)))
end)

test("betaln matches log beta values", function()
  assert_near(torch.betaln(t({1}), t({1})):item(), 0, 1e-12)
  assert_near(torch.betaln(t({2}), t({1})):item(), -math.log(2), 1e-12)
end)

test("beta functions preserve shapes and dtypes", function()
  local a = t({{1, 2}, {3, 4}})
  local b = t({{2, 3}, {4, 5}})
  local x = t({{0.2, 0.4}, {0.6, 0.8}})
  local result = torch.betainc(a, b, x)
  assert_shape(result, {2, 2})
  assert_eq(result:dtype(), "float64")
  local ln = torch.betaln(a, b)
  assert_shape(ln, {2, 2})
end)

test("beta functions reject non-tensor inputs", function()
  assert_error(function() torch.betainc(1, 1, 0.5) end, "tensors")
end)
