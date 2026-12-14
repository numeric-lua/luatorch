-- torch.gradient and compatibility namespaces.

local torch = require("torch")

test("gradient uses central differences", function()
  local input = torch.tensor({0, 1, 4}, {dtype = torch.float64})
  assert_eq(torch.gradient(input):totable(), {1, 2, 3})
end)

test("gradient respects scalar spacing", function()
  local input = torch.tensor({0, 2, 6}, {dtype = torch.float64})
  assert_eq(torch.gradient(input, 2):totable(), {1, 1.5, 2})
end)

test("torch.lapack aliases legacy routines", function()
  local a = torch.tensor({{4, 0}, {0, 9}}, {dtype = torch.float64})
  local b = torch.tensor({4, 9}, {dtype = torch.float64})
  assert_eq(torch.lapack.gesv(b, a):totable(), {1, 1})
  assert_true(torch.lapack.potrf(a):allclose(torch.cholesky(a)))
  assert_true(torch.lapack.getri(a):allclose(torch.getri(a)))
end)

test("torch.serialization aliases save/load", function()
  assert_eq(type(torch.serialization.save), "function")
  assert_eq(type(torch.serialization.load), "function")
end)

test("torch.testing.assert_close validates tensors", function()
  torch.testing.assert_close(torch.zeros(2), torch.zeros(2))
  torch.testing.assert_allclose(torch.ones(2), torch.ones(2))
  assert_error(function()
    torch.testing.assert_close(torch.zeros(2), torch.ones(2))
  end, "differ")
end)

test("torch.utils.checkpoint is a pass-through", function()
  local result = torch.utils.checkpoint.checkpoint(function(x)
    return x * 2
  end, 21)
  assert_eq(result, 42)
end)

test("new helpers validate their arguments", function()
  assert_error(function() torch.gradient(torch.ones(1)) end, "two elements")
  assert_error(function() torch.gradient(torch.ones(2, 2), 1, 3) end,
    "out of range")
  assert_error(function() torch.gradient(torch.ones(3), "bad") end, "spacing")
  assert_error(function()
    torch.testing.assert_close(1, 2)
  end, "two tensors")
end)
