-- Top-level leaky_relu/prelu/rrelu/circular_pad and Tensor:renorm_.

local torch = require("torch")

test("torch.leaky_relu", function()
  local input = torch.tensor({-2, 1}, { dtype = torch.float64 })
  assert_eq(torch.leaky_relu(input, 0.1):totable(), {-0.2, 1})
end)

test("torch.prelu", function()
  local input = torch.tensor({-2, 1}, { dtype = torch.float64 })
  local weight = torch.tensor({0.5}, { dtype = torch.float64 })
  assert_eq(torch.prelu(input, weight):totable(), {-1, 1})
end)

test("torch.rrelu returns a tensor with the input shape", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local output = torch.rrelu(input, 0.1, 0.3, false)
  assert_shape(output, {2, 2})
end)

test("torch.circular_pad wraps dimensions", function()
  local input = torch.ones(1, 1, 3, 3, { dtype = torch.float64 })
  assert_shape(torch.circular_pad(input, {1, 1, 1, 1}), {1, 1, 5, 5})
end)

test("Tensor:renorm_ rescales in place", function()
  local input = torch.tensor({{3, 4}}, { dtype = torch.float64 })
  local result = input:renorm_(2, 2, 1)
  assert_true(result == input)
  assert_near(input:get(1, 1), 0.6, 1e-9)
  assert_near(input:get(1, 2), 0.8, 1e-9)
end)

test("new helpers preserve dtypes", function()
  local input = torch.tensor({-1, 1}, { dtype = torch.float64 })
  assert_eq(torch.leaky_relu(input):dtype(), "float64")
  assert_eq(torch.circular_pad(torch.ones(1, 1, 3, 3,
    { dtype = torch.float64 }), {1, 1, 1, 1}):dtype(), "float64")
end)

test("new helpers validate inputs", function()
  assert_error(function() torch.prelu(torch.ones(2), torch.ones(2)) end,
    "shape")
end)
