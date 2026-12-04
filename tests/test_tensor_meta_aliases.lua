-- Tensor metadata aliases: clone, contiguous, detach, is_contiguous,
-- is_cuda.

local torch = require("torch")

test("clone copies values independently", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local y = torch.clone(x)
  assert_eq(y:totable(), x:totable())
  torch.no_grad(function() y:fill_(0) end)
  assert_eq(x:totable(), {{1, 2}, {3, 4}})
  assert_true(y ~= x)
end)

test("contiguous returns a contiguous tensor", function()
  local transposed = torch.tensor({{1, 2}, {3, 4}},
    {dtype = torch.float64}):t()
  assert_true(torch.is_contiguous(transposed) == false)
  local copied = torch.contiguous(transposed)
  assert_true(torch.is_contiguous(copied))
  assert_eq(copied:totable(), transposed:totable())
end)

test("detach drops the autograd graph", function()
  local x = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local detached = torch.detach(x)
  assert_true(detached:requires_grad() == false)
  assert_true(x:requires_grad())
  assert_eq(detached:totable(), x:totable())
end)

test("is_contiguous reports the memory layout", function()
  local x = torch.zeros(2, 3)
  assert_true(torch.is_contiguous(x))
  assert_true(torch.is_contiguous(x:t()) == false)
end)

test("is_cuda is false in the CPU build", function()
  local x = torch.zeros(2)
  assert_true(torch.is_cuda(x) == false)
  assert_eq(torch.is_cuda(x), x:is_cuda())
end)

test("aliases preserve dtype and shapes", function()
  local half = torch.zeros(2, 3, {dtype = torch.float16})
  assert_eq(torch.clone(half):dtype(), "float16")
  assert_shape(torch.contiguous(half), {2, 3})
  assert_eq(torch.detach(half):dtype(), "float16")
end)

test("metadata aliases validate tensors", function()
  assert_error(function() torch.clone(1) end, "expects a tensor")
  assert_error(function() torch.contiguous(1) end, "expects a tensor")
  assert_error(function() torch.detach(1) end, "expects a tensor")
  assert_error(function() torch.is_contiguous(1) end, "expects a tensor")
  assert_error(function() torch.is_cuda(1) end, "expects a tensor")
end)
