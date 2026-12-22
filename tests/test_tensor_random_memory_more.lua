-- log_normal/poisson sampling and memory/sharing predicates.

local torch = require("torch")

test("Tensor:log_normal samples positive values", function()
  local input = torch.zeros(4, 3, { dtype = torch.float64 })
  local sample = input:log_normal(0, 0.5)
  assert_shape(sample, {4, 3})
  assert_eq(sample:dtype(), "float64")
  assert_true(sample:min():item() > 0)
end)

test("Tensor:poisson returns non-negative counts", function()
  local input = torch.zeros(4, { dtype = torch.float64 })
  local sample = input:poisson(2)
  assert_shape(sample, {4})
  assert_true(sample:min():item() >= 0)
end)

test("Tensor:is_set_to checks shared storage identity", function()
  local input = torch.ones(2)
  assert_eq(input:is_set_to(input), true)
  assert_eq(input:is_set_to(input:clone()), false)
  assert_eq(torch.is_set_to(input, input), true)
end)

test("Tensor:share_memory_ returns self", function()
  local input = torch.ones(2)
  assert_true(input:share_memory_() == input)
end)

test("Tensor:is_shared returns false on CPU", function()
  assert_eq(torch.ones(2):is_shared(), false)
end)

test("sampling methods preserve shapes and dtypes", function()
  local input = torch.zeros(2, 2, { dtype = torch.float64 })
  assert_eq(input:log_normal():dtype(), "float64")
  assert_eq(input:poisson():dtype(), "float64")
end)

test("new methods validate arguments", function()
  local input = torch.ones(2)
  assert_error(function() input:is_set_to(1) end, "tensor")
  assert_error(function() input:log_normal(0, -1) end, "std")
end)
