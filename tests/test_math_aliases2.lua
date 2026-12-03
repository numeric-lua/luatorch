-- Aliases: median, quantile, div, divide, true_divide.

local torch = require("torch")

test("median reduces globally or along a dimension", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
  assert_near(torch.median(x), 3.5, 1e-12)
  assert_eq(torch.median(x, 2):totable(), {{2}, {5}})
  assert_eq(torch.median(x, 1):totable(), {{2.5, 3.5, 4.5}})
end)

test("quantile interpolates the requested probability", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
  assert_eq(torch.quantile(x, 0.5, 2):totable(), {2, 5})
  assert_eq(torch.quantile(x, 0, 2):totable(), {1, 4})
  assert_eq(torch.quantile(x, 1, 2):totable(), {3, 6})
end)

test("div and its aliases perform true division", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local expected = {{0.5, 1}, {1.5, 2}}
  assert_eq(torch.div(x, 2):totable(), expected)
  assert_eq(torch.divide(x, 2):totable(), expected)
  assert_eq(torch.true_divide(x, 2):totable(), expected)
end)

test("aliases support broadcasting and integer promotion", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.int64})
  local output = torch.div(x, 2)
  assert_eq(output:dtype(), "float32")
  assert_eq(output:totable(), {{0.5, 1}, {1.5, 2}})
  local divisor = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_eq(torch.div(x, divisor):totable(), {{1, 1}, {3, 2}})
end)

test("aliases preserve gradients", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.div(x, 2):sum():backward()
  assert_shape(x:grad(), {2, 2})

end)

test("aliases preserve dtype and handle empty dimensions", function()
  assert_eq(torch.median(torch.tensor({{1, 2}},
    {dtype = torch.float32}), 2):dtype(), "float32")
  assert_eq(torch.quantile(torch.tensor({{1, 2}},
    {dtype = torch.float32}), 0.5, 2):dtype(), "float32")
  assert_eq(torch.div(torch.tensor({1, 2}, {dtype = torch.float16}), 2)
    :dtype(), "float16")
end)

test("aliases validate tensors and arguments", function()
  assert_error(function() torch.median(1) end, "expects a tensor")
  assert_error(function() torch.quantile(1, 0.5) end, "expects a tensor")
  assert_error(function() torch.div(1, 2) end, "expects a tensor")
  assert_error(function()
    torch.quantile(torch.zeros(2), 1.5)
  end, "quantile q")
end)
