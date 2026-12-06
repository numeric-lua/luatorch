--
-- Fused reductions: expression and reduction in one pass.
--

local torch = require("torch")

local function count_keys(table_value)
  local count = 0
  for _ in pairs(table_value) do
    count = count + 1
  end
  return count
end

local function eager_reduce(tensor, reduction, dim, keepdim)
  if reduction == "mean" then
    return tensor:mean(dim, keepdim)
  elseif reduction == "logsumexp" then
    return tensor:logsumexp(dim, keepdim)
  end
  return tensor:sum(dim, keepdim)
end

test("fused mean matches eager for an elementwise chain", function()
  local expression = function(a, b, c)
    return ((a - b) ^ 2 + c * 0.5):relu()
  end
  local fused = torch.fuse_reduce(expression, "mean")
  local a = torch.randn(256)
  local b = torch.randn(256)
  local c = torch.randn(256)
  local output = fused(a, b, c)
  assert_eq(output:sizes(), {})
  assert_true(next(fused.kernels) ~= nil, "expected a compiled reduce kernel")
  assert_true(output:allclose(expression(a, b, c):mean(), 1e-5, 1e-5))
end)

test("fused sum matches eager", function()
  local fused = torch.fuse_reduce(function(a, b, c)
    return a * b + c
  end, "sum")
  local a = torch.randn(1000)
  local b = torch.randn(1000)
  local c = torch.randn(1000)
  assert_true(fused(a, b, c):allclose((a * b + c):sum(), 1e-4, 1e-5))
end)

test("fused reductions support float64 and scalar arguments", function()
  local fused = torch.fuse_reduce(function(a)
    return (a * 2 + 1):relu()
  end, "mean")
  local input = torch.randn(128, { dtype = torch.float64 })
  local output = fused(input)
  assert_eq(output:dtype(), "float64")
  assert_true(output:allclose(((input * 2 + 1):relu()):mean(), 1e-5, 1e-6))
end)

test("fused mean reduction backpropagates through autograd", function()
  local fused = torch.fuse_reduce(function(a, b)
    return (a - b) ^ 2
  end, "mean")
  local a = torch.randn(64):requires_grad_(true)
  local b = torch.randn(64):requires_grad_(true)
  local eager_a = a:detach():clone():requires_grad_(true)
  local eager_b = b:detach():clone():requires_grad_(true)

  local output = fused(a, b)
  assert_true(output:requires_grad())
  assert_true(next(fused.train_kernels) ~= nil,
    "expected a compiled reduce backward kernel")
  output:backward()

  local reference = ((eager_a - eager_b) ^ 2):mean()
  reference:backward()
  assert_true(a:grad():allclose(eager_a:grad(), 1e-5, 1e-6))
  assert_true(b:grad():allclose(eager_b:grad(), 1e-5, 1e-6))
end)

test("fused sum reduction backpropagates", function()
  local fused = torch.fuse_reduce(function(a, b)
    return a * b
  end, "sum")
  local a = torch.randn(32):requires_grad_(true)
  local b = torch.randn(32):requires_grad_(true)
  local eager_a = a:detach():clone():requires_grad_(true)
  local eager_b = b:detach():clone():requires_grad_(true)
  local fused_loss = fused(a, b)
  fused_loss:backward()
  local eager_loss = (eager_a * eager_b):sum()
  eager_loss:backward()
  assert_true(a:grad():allclose(eager_a:grad(), 1e-5, 1e-6))
  assert_true(b:grad():allclose(eager_b:grad(), 1e-5, 1e-6))
end)

test("fused reductions fall back for broadcast shapes", function()
  local fused = torch.fuse_reduce(function(x, bias)
    return x * bias
  end, "mean")
  local x = torch.randn(8, 4)
  local bias = torch.randn(4)
  local output = fused(x, bias)
  assert_true(next(fused.kernels) == nil,
    "broadcast shapes should use the eager path")
  assert_true(output:allclose((x * bias):mean(), 1e-5, 1e-6))
end)

test("fused reductions fall back for unsupported expressions", function()
  local fused = torch.fuse_reduce(function(a)
    return a:sum()
  end, "sum")
  local input = torch.randn(8)
  assert_true(fused(input):allclose(input:sum(), 1e-6, 1e-6))
end)

test("fused logsumexp matches eager forward and backward", function()
  local expression = function(a, b)
    return a * b
  end
  local fused = torch.fuse_reduce(expression, "logsumexp")
  local a = torch.randn(128):requires_grad_(true)
  local b = torch.randn(128):requires_grad_(true)
  local eager_a = a:detach():clone():requires_grad_(true)
  local eager_b = b:detach():clone():requires_grad_(true)

  local output = fused(a, b)
  local reference = expression(eager_a, eager_b):logsumexp()
  assert_true(output:allclose(reference, 1e-5, 1e-6))
  assert_true(next(fused.train_kernels) ~= nil)

  output:backward()
  reference:backward()
  assert_true(a:grad():allclose(eager_a:grad(), 1e-5, 1e-6))
  assert_true(b:grad():allclose(eager_b:grad(), 1e-5, 1e-6))
end)

test("fused logsumexp supports float64", function()
  local fused = torch.fuse_reduce(function(x)
    return (x * 2 + 1):tanh()
  end, "logsumexp")
  local input = torch.randn(256, { dtype = torch.float64 })
  local output = fused(input)
  assert_eq(output:dtype(), "float64")
  assert_true(output:allclose(((input * 2 + 1):tanh()):logsumexp(), 1e-5, 1e-6))
end)

test("fused dim reductions match eager on a trailing dimension", function()
  local expression = function(a, b)
    return (a - b) ^ 2
  end
  local a = torch.randn(3, 5)
  local b = torch.randn(3, 5)
  local reference = expression(a, b)

  for _, reduction in ipairs({ "sum", "mean", "logsumexp" }) do
    local fused = torch.fuse_reduce(expression, reduction, { dim = -1 })
    local output = fused(a, b)
    assert_shape(output, { 3 }, "unexpected shape for dim " .. reduction)
    assert_true(next(fused.kernels) ~= nil,
      "expected a compiled kernel for dim " .. reduction)
    assert_true(output:allclose(eager_reduce(reference, reduction, -1), 1e-5, 1e-6),
      "dim " .. reduction .. " does not match eager")

    local positive = torch.fuse_reduce(expression, reduction, { dim = 2 })
    assert_true(positive(a, b):allclose(output, 1e-6, 1e-6),
      "positive and negative dim should agree for " .. reduction)

    local kept = torch.fuse_reduce(expression, reduction, { dim = -1, keepdim = true })
    local kept_output = kept(a, b)
    assert_shape(kept_output, { 3, 1 }, "unexpected keepdim shape for " .. reduction)
    assert_true(next(kept.kernels) ~= nil,
      "expected a compiled keepdim kernel for " .. reduction)
    assert_true(kept_output:allclose(
      eager_reduce(reference, reduction, -1, true), 1e-5, 1e-6),
      "keepdim " .. reduction .. " does not match eager")
  end
end)

test("fused dim reductions support higher-rank trailing dims", function()
  local fused = torch.fuse_reduce(function(a)
    return a * a + 1
  end, "sum", { dim = 3 })
  local input = torch.randn(2, 3, 4)
  local output = fused(input)
  assert_shape(output, { 2, 3 })
  assert_true(next(fused.kernels) ~= nil)
  assert_true(output:allclose((input * input + 1):sum(3), 1e-5, 1e-6))
end)

test("fused dim reductions fall back for a non-trailing dim", function()
  local fused = torch.fuse_reduce(function(a)
    return a * 2
  end, "sum", { dim = 1 })
  local input = torch.randn(4, 3)
  local output = fused(input)
  assert_shape(output, { 3 })
  assert_true(next(fused.kernels) == nil,
    "non-trailing dims should use the eager path")
  assert_true(output:allclose((input * 2):sum(1), 1e-5, 1e-6))
end)

test("fused dim reductions fall back for non-contiguous inputs", function()
  local input = torch.randn(4, 3):t()
  assert_false(input:is_contiguous(), "expected a non-contiguous view")
  local fused = torch.fuse_reduce(function(a)
    return a * 2
  end, "mean", { dim = -1 })
  local output = fused(input)
  assert_shape(output, { 3 })
  assert_true(next(fused.kernels) == nil,
    "non-contiguous inputs should use the eager path")
  assert_true(output:allclose((input * 2):mean(-1), 1e-5, 1e-6))
end)

test("fused dim reductions fall back for an empty span", function()
  local fused = torch.fuse_reduce(function(a)
    return a * 2
  end, "mean", { dim = 1 })
  local output = fused(torch.empty(0))
  assert_shape(output, {})
  assert_true(next(fused.kernels) == nil,
    "an empty span should use the eager path")
  assert_true(output:item() ~= output:item(), "eager mean of an empty span is NaN")
end)

test("fused dim reductions fall back to eager autograd", function()
  local fused = torch.fuse_reduce(function(a, b)
    return a * b
  end, "sum", { dim = -1 })
  local a = torch.randn(3, 5):requires_grad_(true)
  local b = torch.randn(3, 5):requires_grad_(true)
  local eager_a = a:detach():clone():requires_grad_(true)
  local eager_b = b:detach():clone():requires_grad_(true)

  local output = fused(a, b)
  assert_shape(output, { 3 })
  assert_true(output:requires_grad())
  assert_true(next(fused.kernels) == nil,
    "dim reductions with grad should use the eager path")
  assert_true(next(fused.train_kernels) == nil,
    "dim reductions with grad should not compile a kernel")

  output:sum():backward()
  local eager_output = (eager_a * eager_b):sum(-1)
  eager_output:sum():backward()
  assert_true(a:grad():allclose(eager_a:grad(), 1e-5, 1e-6))
  assert_true(b:grad():allclose(eager_b:grad(), 1e-5, 1e-6))
end)

test("fused dim kernels use a layout-specific cache key", function()
  local fused = torch.fuse_reduce(function(a)
    return a * 2
  end, "sum", { dim = -1 })
  assert_shape(fused(torch.randn(2, 3)), { 2 })
  assert_shape(fused(torch.randn(4, 5)), { 4 })
  assert_eq(count_keys(fused.kernels), 2,
    "each reduction layout needs its own kernel")
  local keys = {}
  for key in pairs(fused.kernels) do
    keys[#keys + 1] = key
  end
  table.sort(keys)
  assert_true(keys[1]:find("|dim:3:2", 1, true) ~= nil,
    "unexpected kernel key " .. keys[1])
  assert_true(keys[2]:find("|dim:5:4", 1, true) ~= nil,
    "unexpected kernel key " .. keys[2])

  local whole = torch.fuse_reduce(function(a)
    return a * 2
  end, "sum")
  whole(torch.randn(64))
  assert_eq(count_keys(whole.kernels), 1)
  for key in pairs(whole.kernels) do
    assert_true(key:find("|dim:", 1, true) == nil,
      "whole-tensor keys should not encode a layout: " .. key)
  end
end)

test("fused reductions ignore keepdim without a dim", function()
  local fused = torch.fuse_reduce(function(a)
    return a * 2
  end, "sum", { keepdim = true })
  local input = torch.randn(2, 3)
  local output = fused(input)
  assert_shape(output, {}, "keepdim without dim should stay 0-d")
  assert_true(next(fused.kernels) ~= nil)
  assert_true(output:allclose((input * 2):sum(), 1e-5, 1e-6))
end)

test("fused reduction validates dim and keepdim options", function()
  local fn = function(a)
    return a
  end
  assert_error(function()
    torch.fuse_reduce(fn, "sum", { dim = 0 })
  end, "dimension 0")
  assert_error(function()
    torch.fuse_reduce(fn, "sum", { dim = 1.5 })
  end, "integer")
  assert_error(function()
    torch.fuse_reduce(fn, "sum", { keepdim = "yes" })
  end, "boolean")
  assert_error(function()
    torch.fuse_reduce(fn, "sum", "dim")
  end, "table")

  local fused = torch.fuse_reduce(fn, "sum", { dim = 3 })
  assert_error(function()
    fused(torch.randn(2, 2))
  end, "out of range")
  local negative = torch.fuse_reduce(fn, "sum", { dim = -3 })
  assert_error(function()
    negative(torch.randn(2, 2))
  end, "out of range")
end)

test("fused reduction threads agree with a single thread", function()
  local original = torch.get_num_threads()
  local ok, err = pcall(function()
    local input = torch.rand(1048576, { dtype = torch.float64 }) - 0.5
    local fused = torch.fuse_reduce(function(a)
      return a * a
    end, "sum")
    torch.set_num_threads(1)
    local single = fused(input):item()
    torch.set_num_threads(4)
    local threaded = fused(input):item()
    assert_true(next(fused.kernels) ~= nil, "expected a compiled reduce kernel")
    local relative = math.abs(threaded - single) / math.abs(single)
    assert_true(relative < 1e-12,
      "threaded float64 sum drifted by " .. relative)
    assert_true(math.abs(threaded - (input * input):sum():item())
      < 1e-9 * math.abs(threaded),
      "threaded sum does not match eager")

    local lse = torch.fuse_reduce(function(a)
      return a * a
    end, "logsumexp")
    torch.set_num_threads(1)
    local lse_single = lse(input):item()
    torch.set_num_threads(4)
    local lse_threaded = lse(input):item()
    local lse_relative = math.abs(lse_threaded - lse_single) / math.abs(lse_single)
    assert_true(lse_relative < 1e-12,
      "threaded float64 logsumexp drifted by " .. lse_relative)
  end)
  torch.set_num_threads(original)
  if not ok then
    error(err, 0)
  end
end)
