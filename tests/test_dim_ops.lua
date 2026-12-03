-- Module-level dimension helpers: flatten, squeeze, unsqueeze, transpose,
-- narrow.

local torch = require("torch")

test("flatten defaults to all dimensions and accepts ranges", function()
  local x = torch.zeros(2, 1, 3, 1, {dtype = torch.float64})
  assert_shape(torch.flatten(x), {6})
  assert_shape(torch.flatten(x, 2, 3), {2, 3, 1})
  assert_shape(x:flatten(1, 2), {2, 3, 1})
end)

test("squeeze removes singleton dimensions", function()
  local x = torch.zeros(2, 1, 3, 1, {dtype = torch.float64})
  assert_shape(torch.squeeze(x), {2, 3})
  assert_shape(torch.squeeze(x, 2), {2, 3, 1})
  assert_shape(torch.squeeze(torch.zeros(1, 3), 1), {3})
end)

test("unsqueeze inserts a dimension", function()
  local x = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_shape(torch.unsqueeze(x, 1), {1, 3})
  assert_shape(torch.unsqueeze(x, 2), {3, 1})
  assert_shape(x:unsqueeze(1), {1, 3})
end)

test("transpose swaps two dimensions", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}}, {dtype = torch.float64})
  assert_shape(torch.transpose(x, 1, 2), {3, 2})
  assert_eq(torch.transpose(x, 1, 2):get(3, 2), 6)
  assert_shape(torch.transpose(x, 1, 1), {2, 3})
end)

test("narrow selects a 1-based slice", function()
  local x = torch.tensor({1, 2, 3, 4}, {dtype = torch.float64})
  assert_eq(torch.narrow(x, 1, 2, 2):totable(), {2, 3})
  local matrix = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(torch.narrow(matrix, 2, 1, 1):totable(), {{1}, {3}})
end)

test("dimension helpers preserve dtype and gradients", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.transpose(x, 1, 2):sum():backward()
  assert_shape(x:grad(), {2, 2})
  assert_eq(torch.flatten(x):dtype(), "float64")
  assert_eq(torch.squeeze(x):dtype(), "float64")
end)

test("dimension helpers validate tensors and dimensions", function()
  assert_error(function() torch.flatten(1) end, "expects a tensor")
  assert_error(function() torch.squeeze(1) end, "expects a tensor")
  assert_error(function() torch.unsqueeze(1, 1) end, "expects a tensor")
  assert_error(function() torch.transpose(1, 1, 2) end, "expects a tensor")
  assert_error(function() torch.narrow(1, 1, 1, 1) end, "expects a tensor")
  assert_error(function()
    torch.transpose(torch.zeros(2, 2), 1, 3)
  end, "dimension")
end)
