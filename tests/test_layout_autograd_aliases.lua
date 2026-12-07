-- Aliases: stride, storage_offset, retain_grad, register_hook,
-- requires_grad_.

local torch = require("torch")

test("stride and storage_offset describe the layout", function()
  local x = torch.zeros(2, 3, {dtype = torch.float64})
  assert_eq(torch.stride(x, 1), 3)
  assert_eq(torch.stride(x, 2), 1)
  assert_eq(torch.storage_offset(x), 0)
  local transposed = x:t()
  assert_eq(torch.stride(transposed, 1), 1)
  assert_eq(torch.stride(transposed, 2), 3)
end)

test("requires_grad_ toggles the flag", function()
  local x = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_true(torch.requires_grad_(x, true):requires_grad())
  assert_true(not torch.requires_grad_(x, false):requires_grad())
end)

test("retain_grad populates gradients on non-leaf tensors", function()
  local x = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local y = x:mul(2)
  torch.retain_grad(y)
  y:sum():backward()
  assert_shape(y:grad(), {2})
  assert_eq(y:grad():totable(), {1, 1})
end)

test("register_hook runs during backward", function()
  local x = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local seen = 0
  local handle = torch.register_hook(x, function(gradient)
    seen = seen + 1
    return gradient:mul(2)
  end)
  x:sum():backward()
  assert_eq(seen, 1)
  assert_eq(x:grad():totable(), {2, 2})
  handle:remove()
end)

test("hooks can be removed", function()
  local x = torch.tensor({1}, {dtype = torch.float64,
    requires_grad = true})
  local seen = 0
  local handle = torch.register_hook(x, function(gradient)
    seen = seen + 1
    return gradient
  end)
  handle:remove()
  x:sum():backward()
  assert_eq(seen, 0)
end)

test("aliases preserve dtype and return values", function()
  local half = torch.zeros(2, 2, {dtype = torch.float16})
  assert_eq(torch.stride(half, 1), 2)
  assert_eq(torch.storage_offset(half), 0)
  assert_eq(torch.requires_grad_(half, true):dtype(), "float16")
end)

test("aliases validate tensors", function()
  assert_error(function() torch.stride(1) end, "expects a tensor")
  assert_error(function() torch.storage_offset(1) end, "expects a tensor")
  assert_error(function() torch.retain_grad(1) end, "expects a tensor")
  assert_error(function() torch.register_hook(1, function() end) end,
    "expects a tensor")
  assert_error(function() torch.requires_grad_(1, true) end,
    "expects a tensor")
end)
