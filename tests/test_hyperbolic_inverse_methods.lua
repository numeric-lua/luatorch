-- asinh/acosh/atanh top-level/methods and torch.rsub.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.asinh matches math.asinh", function()
  local input = t({-1, 0, 1})
  local output = torch.asinh(input)
  assert_near(output:get(1), -math.log(1 + math.sqrt(2)), 1e-12)
  assert_near(output:get(2), 0, 1e-12)
  assert_near(output:get(3), math.log(1 + math.sqrt(2)), 1e-12)
end)

test("torch.acosh matches math.acosh", function()
  local input = t({1, 2})
  local output = torch.acosh(input)
  assert_near(output:get(1), 0, 1e-12)
  assert_near(output:get(2), math.log(2 + math.sqrt(3)), 1e-12)
end)

test("torch.acosh rejects values below 1", function()
  assert_error(function() torch.acosh(t({0.5})) end, ">= 1")
end)

test("torch.atanh matches math.atanh", function()
  local input = t({-0.5, 0, 0.5})
  local output = torch.atanh(input)
  assert_near(output:get(1), 0.5 * math.log(1 / 3), 1e-12)
  assert_near(output:get(2), 0, 1e-12)
  assert_near(output:get(3), 0.5 * math.log(3), 1e-12)
end)

test("torch.atanh rejects values outside (-1, 1)", function()
  assert_error(function() torch.atanh(t({1})) end, "(-1, 1)")
end)

test("Tensor hyperbolic methods delegate", function()
  assert_near(t({1}):asinh():get(1), math.log(1 + math.sqrt(2)), 1e-12)
  assert_near(t({2}):acosh():get(1), math.log(2 + math.sqrt(3)), 1e-12)
  assert_near(t({0.5}):atanh():get(1), 0.5 * math.log(3), 1e-12)
end)

test("torch.rsub computes other - alpha*input", function()
  local input = t({2, 3})
  local other = t({10, 10})
  assert_eq(torch.rsub(input, other):totable(), {8, 7})
  assert_eq(torch.rsub(input, other, 2):totable(), {6, 4})
  assert_eq(torch.rsub(input, 10):totable(), {8, 7})
end)
