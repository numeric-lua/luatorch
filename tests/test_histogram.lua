local torch = require("torch")

test("histogram counts an explicit range", function()
  local input = torch.tensor({0, 1, 2, 3, 4}, {dtype = torch.float64})
  local hist, edges = torch.histogram(input, 5, 0, 4)
  assert_eq(hist:totable(), {1, 1, 1, 1, 1})
  assert_near(edges:totable(), {0, 0.8, 1.6, 2.4, 3.2, 4}, 1e-6)
end)

test("histogram puts edge values in the outer bins", function()
  local input = torch.tensor({0, 0, 4, 4}, {dtype = torch.float64})
  local hist = torch.histogram(input, 2, 0, 4)
  assert_eq(hist:totable(), {2, 2})
end)

test("histogram derives the range from the input", function()
  local input = torch.tensor({-1, 0, 1}, {dtype = torch.float64})
  local hist, edges = torch.histogram(input, 2)
  assert_eq(hist:totable(), {1, 2})
  assert_near(edges:totable(), {-1, 0, 1}, 1e-6)
end)

test("histogram accumulates weights", function()
  local input = torch.tensor({0, 1}, {dtype = torch.float64})
  local weights = torch.tensor({3, 5}, {dtype = torch.float64})
  local hist = torch.histogram(input, 2, 0, 2, weights)
  assert_eq(hist:totable(), {3, 5})
end)

test("histogram validates bins, range, weight and input", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_error(function() torch.histogram(input, 0) end,
    "positive integer")
  assert_error(function() torch.histogram(input, 2, 1) end,
    "both minimum and maximum")
  assert_error(function() torch.histogram(input, 2, 0, 2, "nope") end,
    "weight must be a tensor")
  assert_error(function() torch.histogram(1, 2) end, "expects a tensor")
end)
