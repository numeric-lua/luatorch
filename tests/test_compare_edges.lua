local torch = require("torch")

local function f64(values)
  return torch.tensor(values, {dtype = torch.float64})
end

test("isclose follows the relative and absolute tolerances", function()
  local a = f64({1.0, 100.0, -5.0})
  local b = f64({1.000001, 100.1, -5.2})
  assert_eq(a:isclose(b, 1e-5, 1e-8):totable(), {true, false, false})
  assert_eq(a:isclose(b, 1e-3, 0):totable(), {true, true, false})
end)

test("isclose handles infinities and NaNs", function()
  local inf = math.huge
  local nan = 0 / 0
  local a = f64({inf, -inf, nan, 1.0})
  local b = f64({inf, inf, nan, 2.0})
  assert_eq(a:isclose(b):totable(), {true, false, false, false})
  assert_eq(a:isclose(b, 1e-5, 1e-8, true):totable(),
    {true, false, true, false})
  assert_true(a:isclose(a):totable()[3] == false)
end)

test("isclose rejects bool tensors and bad tolerances", function()
  local a = f64({1})
  assert_error(function()
    torch.tensor({true}):isclose(torch.tensor({true}))
  end, "bool")
  assert_error(function() a:isclose(a, -1) end, "rtol")
  assert_error(function() a:isclose(a, 1e-5, -1) end, "atol")
  assert_error(function() a:isclose(a, 1e-5, 1e-8, "yes") end, "equal_nan")
end)

test("searchsorted returns 1-based lower and upper bounds", function()
  local sequence = torch.tensor({1, 3, 3, 5})
  local values = torch.tensor({0, 1, 3, 4, 5, 6})
  assert_eq(torch.searchsorted(sequence, values, false):totable(),
    {1, 1, 2, 4, 4, 5})
  assert_eq(torch.searchsorted(sequence, values, true):totable(),
    {1, 2, 4, 4, 5, 5})
end)

test("nan_to_num_ mutates and returns the same tensor", function()
  local input = f64({0 / 0, math.huge, -math.huge, 1.5})
  local result = input:nan_to_num_()
  assert_true(rawequal(result, input), "nan_to_num_ returns self")
  assert_eq(input[1]:item(), 0.0)
  assert_true(input[2]:item() > 1e300)
  assert_true(input[3]:item() < -1e300)
  assert_eq(input[4]:item(), 1.5)
end)

test("nan_to_num_ accepts replacements and ignores integers", function()
  local input = f64({0 / 0, math.huge, -math.huge})
  input:nan_to_num_(7, 8, 9)
  assert_eq(input:totable(), {7, 8, 9})
  local integers = torch.tensor({1, 2, 3})
  assert_true(rawequal(integers:nan_to_num_(), integers))
  assert_eq(integers:totable(), {1, 2, 3})
  assert_error(function() torch.nan_to_num_(1) end, "expects a tensor")
end)

test("searchsorted scales to large queries", function()
  local sequence = torch.arange(0, 100000, 2)
  local values = torch.arange(0, 100000, 3)
  local result = torch.searchsorted(sequence, values)
  assert_eq(result:numel(), values:numel())
  assert_eq(result[1]:item(), 1)
  assert_eq(result[2]:item(), 3)
  assert_eq(result[3]:item(), 4)
end)
