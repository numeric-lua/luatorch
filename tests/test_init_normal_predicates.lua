-- nn.init.normal_ and tensor storage predicates.

local torch = require("torch")
local nn = require("torch.nn")

test("nn.init.normal_ fills with requested shape", function()
  local tensor = torch.empty(4, 3)
  local result = nn.init.normal_(tensor, 0.5, 0.1)
  assert_true(result == tensor)
  assert_shape(tensor, {4, 3})
end)

test("nn.init.normal_ rejects invalid std", function()
  assert_error(function() nn.init.normal_(torch.empty(2), 0, -1) end,
    "non-negative")
  assert_error(function() nn.init.normal_(1) end, "tensor")
end)

test("Tensor:is_sparse returns false for dense tensors", function()
  local tensor = torch.ones(2, 2)
  assert_eq(tensor:is_sparse(), false)
  assert_eq(torch.is_sparse(tensor), false)
end)

test("Tensor:is_pinned returns false on CPU", function()
  local tensor = torch.ones(2)
  assert_eq(tensor:is_pinned(), false)
  assert_eq(torch.is_pinned(tensor), false)
end)

test("Tensor:is_quantized returns false", function()
  local tensor = torch.ones(2)
  assert_eq(tensor:is_quantized(), false)
  assert_eq(torch.is_quantized(tensor), false)
end)

test("Tensor:is_meta returns false", function()
  local tensor = torch.ones(2)
  assert_eq(tensor:is_meta(), false)
  assert_eq(torch.is_meta(tensor), false)
end)

test("predicates validate tensor inputs", function()
  assert_error(function() torch.is_pinned(1) end, "tensor")
  assert_error(function() torch.is_quantized(1) end, "tensor")
  assert_error(function() torch.is_meta(1) end, "tensor")
end)
