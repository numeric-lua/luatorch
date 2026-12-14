-- Arc trigonometric aliases and cumulative trapezoid integration.

local torch = require("torch")

test("arcsin and arccos aliases", function()
  local input = torch.tensor({0.5}, {dtype = torch.float64})
  assert_near(torch.arcsin(input):item(), math.asin(0.5), 1e-12)
  assert_near(torch.arccos(input):item(), math.acos(0.5), 1e-12)
end)

test("arctan and arctan2 aliases", function()
  local input = torch.tensor({1}, {dtype = torch.float64})
  assert_near(torch.arctan(input):item(), math.pi / 4, 1e-12)
  local y = torch.tensor({1}, {dtype = torch.float64})
  assert_near(torch.arctan2(y, input):item(), math.pi / 4, 1e-12)
end)

test("cumulative_trapezoid with unit spacing", function()
  local y = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.cumulative_trapezoid(y):totable(), {0, 0.5, 2})
end)

test("cumulative_trapezoid uses x spacing", function()
  local y = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  local x = torch.tensor({0, 2, 5}, {dtype = torch.float64})
  assert_eq(torch.cumulative_trapezoid(y, x):totable(), {0, 1, 5.5})
end)

test("cumulative_trapezoid supports initial value", function()
  local y = torch.tensor({0, 1, 2}, {dtype = torch.float64})
  assert_eq(torch.cumulative_trapezoid(y, nil, 1, 10):totable(),
    {10, 10.5, 12})
end)

test("cumulative_trapezoid preserves shapes for batches", function()
  local y = torch.tensor({{0, 1, 2}, {0, 2, 4}}, {dtype = torch.float64})
  local result = torch.cumulative_trapezoid(y, nil, 2)
  assert_shape(result, {2, 3})
  assert_eq(result:get(2, 3), 4)
  assert_eq(result:dtype(), "float64")
end)

test("cumulative_trapezoid validates inputs", function()
  assert_error(function()
    torch.cumulative_trapezoid(torch.ones(1))
  end, "two points")
  assert_error(function()
    torch.cumulative_trapezoid(torch.ones(3), torch.ones(2))
  end, "length")
  assert_error(function() torch.arcsin(1) end, "expects a tensor")
end)
