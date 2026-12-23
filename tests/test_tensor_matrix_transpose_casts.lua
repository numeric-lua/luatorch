-- mT/mH, short/byte casts, and pin_memory compatibility.

local torch = require("torch")

test("Tensor:mT transposes the last two dimensions", function()
  local input = torch.arange(1, 7, { dtype = torch.float64 }):reshape(1, 2, 3)
  local output = input:mT()
  assert_shape(output, {1, 3, 2})
  assert_near(output:get(1, 2, 1), input:get(1, 1, 2), 1e-12)
end)

test("Tensor:mT validates rank", function()
  assert_error(function() torch.ones(2):mT() end, "at least 2")
end)

test("Tensor:mH is adjoint for real tensors", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}}, { dtype = torch.float64 })
  assert_true(input:mH():allclose(input:t()))
end)

test("Tensor:mH conjugates complex tensors", function()
  local input = torch.complex(torch.tensor({{1, 2}}, { dtype = torch.float64 }),
    torch.tensor({{3, 4}}, { dtype = torch.float64 }))
  local output = input:mH()
  assert_shape(output, {2, 1})
  assert_eq(output:imag():get(1, 1), -3)
end)

test("Tensor:short and Tensor:byte cast dtypes", function()
  local input = torch.tensor({1, 2, 3}, { dtype = torch.int64 })
  assert_eq(input:short():dtype(), "int16")
  assert_eq(input:byte():dtype(), "uint8")
  assert_eq(input:short():totable(), {1, 2, 3})
  assert_eq(input:byte():totable(), {1, 2, 3})
end)

test("Tensor:pin_memory returns self on CPU", function()
  local input = torch.ones(2)
  assert_true(input:pin_memory() == input)
end)

test("mT/mH preserve dtypes and shapes", function()
  local input = torch.ones(2, 3, 4, { dtype = torch.float64 })
  assert_shape(input:mT(), {2, 4, 3})
  assert_eq(input:mH():dtype(), "float64")
end)
