-- Top-level activation aliases.

local torch = require("torch")

test("torch.softmax2d", function()
  local input = torch.zeros(1, 2, 2, 2)
  local output = torch.softmax2d(input)
  assert_shape(output, {1, 2, 2, 2})
  assert_near(output:sum(2):mean():item(), 1, 1e-6)
end)

test("torch.hardshrink", function()
  local input = torch.tensor({-2, -0.2, 0.3, 2}, { dtype = torch.float64 })
  assert_eq(torch.hardshrink(input, 0.5):totable(), {-2, 0, 0, 2})
end)

test("torch.softshrink", function()
  local input = torch.tensor({-2, -0.2, 0.3, 2}, { dtype = torch.float64 })
  assert_eq(torch.softshrink(input, 0.5):totable(), {-1.5, 0, 0, 1.5})
end)

test("torch.tanhshrink", function()
  local input = torch.tensor({0, 1}, { dtype = torch.float64 })
  local output = torch.tanhshrink(input)
  assert_near(output:get(1), 0, 1e-12)
  assert_near(output:get(2), 1 - math.tanh(1), 1e-12)
end)

test("torch.glu splits and gates channels", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  local output = torch.glu(input, 2)
  assert_shape(output, {2, 1})
end)

test("activation aliases preserve dtypes", function()
  local input = torch.tensor({2, -2}, { dtype = torch.float64 })
  assert_eq(torch.hardshrink(input):dtype(), "float64")
  assert_eq(torch.softshrink(input):dtype(), "float64")
  assert_eq(torch.tanhshrink(input):dtype(), "float64")
end)

test("activation aliases validate inputs", function()
  assert_error(function() torch.hardshrink(1) end, "index")
  assert_error(function() torch.glu(torch.ones(2), 2) end, "dimension")
end)
