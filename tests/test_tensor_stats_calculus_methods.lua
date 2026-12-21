-- Tensor cov/corrcoef and cumulative_trapezoid/gradient methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:cov matches torch.cov", function()
  local input = t({{1, 2, 3}, {4, 5, 6}})
  assert_true(input:cov():allclose(torch.cov(input)))
  assert_true(input:cov(0):allclose(torch.cov(input, 0)))
end)

test("Tensor:corrcoef matches torch.corrcoef", function()
  local input = t({{1, 2, 3}, {2, 4, 6}})
  assert_true(input:corrcoef():allclose(torch.corrcoef(input)))
end)

test("Tensor:cumulative_trapezoid", function()
  local input = t({0, 1, 2})
  assert_eq(input:cumulative_trapezoid():totable(), {0, 0.5, 2})
  assert_eq(input:cumulative_trapezoid(nil, 1, 10):totable(),
    {10, 10.5, 12})
end)

test("Tensor:gradient", function()
  local input = t({0, 1, 4})
  assert_eq(input:gradient():totable(), {1, 2, 3})
  assert_eq(input:gradient(2):totable(), {0.5, 1, 1.5})
end)

test("torch.trapz aliases torch.trapezoid", function()
  local y = t({0, 1, 2})
  assert_near(torch.trapz(y):item(), torch.trapezoid(y):item(), 1e-12)
end)

test("methods preserve shapes and dtypes", function()
  local input = t({{1, 2, 3}, {4, 5, 6}})
  assert_eq(input:cov():dtype(), "float64")
  assert_eq(input:corrcoef():dtype(), "float64")
  assert_shape(input:gradient(1, 1), {2, 3})
end)

test("statistics methods validate inputs", function()
  assert_error(function()
    torch.ones(3):cov()
  end, "2-D")
end)
