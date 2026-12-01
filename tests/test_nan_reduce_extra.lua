-- NaN-aware reductions: nanprod, nanargmax, nanargmin, nancumsum,
-- nancumprod.

local torch = require("torch")
local nan = 0 / 0

test("nanprod treats NaNs as the multiplicative identity", function()
  local x = torch.tensor({{1, nan, 3}, {2, 4, nan}}, {dtype = torch.float64})
  assert_eq(x:nanprod():item(), 24)
  assert_eq(x:nanprod(2):totable(), {3, 8})
  assert_shape(x:nanprod(2, true), {2, 1})
  assert_eq(torch.nanprod(x):item(), 24)
  local all_nan = torch.tensor({nan, nan}, {dtype = torch.float64})
  assert_eq(all_nan:nanprod():item(), 1)
end)

test("nanargmax ignores NaNs and returns 1-based indices", function()
  local x = torch.tensor({{1, nan, 3}, {2, 4, nan}}, {dtype = torch.float64})
  assert_eq(x:nanargmax(2):totable(), {3, 2})
  assert_shape(x:nanargmax(2, true), {2, 1})
  assert_eq(torch.nanargmax(x, 2):totable(), {3, 2})
end)

test("nanargmin ignores NaNs", function()
  local x = torch.tensor({{nan, 2, 1}, {5, nan, 3}}, {dtype = torch.float64})
  assert_eq(x:nanargmin(2):totable(), {3, 3})
  assert_eq(torch.nanargmin(x, 2):totable(), {3, 3})
end)

test("nancumsum replaces NaNs with zero", function()
  local x = torch.tensor({{1, nan, 3}, {2, 4, nan}}, {dtype = torch.float64})
  assert_eq(x:nancumsum(2):totable(), {{1, 1, 4}, {2, 6, 6}})
  assert_eq(torch.nancumsum(x, 2):totable(), {{1, 1, 4}, {2, 6, 6}})
  assert_eq(torch.tensor({1, nan, 2}, {dtype = torch.float64})
    :nancumsum():totable(), {1, 1, 3})
end)

test("nancumprod replaces NaNs with one", function()
  local x = torch.tensor({{1, nan, 3}, {2, 4, nan}}, {dtype = torch.float64})
  assert_eq(x:nancumprod(2):totable(), {{1, 1, 3}, {2, 8, 8}})
  assert_eq(torch.nancumprod(x, 2):totable(), {{1, 1, 3}, {2, 8, 8}})
end)

test("NaN reductions preserve integer inputs and gradients", function()
  local integers = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.int64})
  assert_eq(integers:nanprod(2):totable(), {2, 12})
  assert_eq(integers:nanargmax(2):totable(), {2, 2})

  local x = torch.tensor({{1, nan, 3}}, {dtype = torch.float64,
    requires_grad = true})
  x:nanprod():sum():backward()
  assert_shape(x:grad(), {1, 3})
end)

test("NaN reduction aliases validate tensors", function()
  assert_error(function() torch.nanprod(1) end, "expects a tensor")
  assert_error(function() torch.nanargmax(1) end, "expects a tensor")
  assert_error(function() torch.nanargmin(1) end, "expects a tensor")
  assert_error(function() torch.nancumsum(1) end, "expects a tensor")
  assert_error(function() torch.nancumprod(1) end, "expects a tensor")
end)
