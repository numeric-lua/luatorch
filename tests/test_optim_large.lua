local torch = require("torch")
local optim = require("torch.optim")

-- The fused update kernels switch to OpenMP above 20000 elements per tensor.
-- These tests exceed that threshold so the threaded path is the one under
-- test, and they check that it matches the single-threaded path bit for bit.

local LARGE = 1200000

local unpack = table.unpack or unpack

local function with_threads(count, fn)
  local previous = torch.get_num_threads()
  torch.set_num_threads(count)
  local ok, results = xpcall(function() return { fn() } end, debug.traceback)
  torch.set_num_threads(previous)
  if not ok then
    error(results, 0)
  end
  return unpack(results)
end

local function assert_same_bits(actual, expected, what)
  local actual_sizes = actual:sizes()
  local expected_sizes = expected:sizes()
  assert_eq(actual:dtype(), expected:dtype(), what .. ": dtype changed")
  assert_eq(#actual_sizes, #expected_sizes, what .. ": rank changed")
  for i = 1, #actual_sizes do
    assert_eq(actual_sizes[i], expected_sizes[i], what .. ": shape changed")
  end
  local difference = (actual - expected):abs():max():item()
  assert_true(difference == 0,
    string.format("%s: not bitwise identical (max abs difference %.3g)",
      what, difference))
end

local function run_optimizer(build, options, steps, size, dtype)
  torch.manual_seed(2024)
  local parameter = torch.randn(size, { requires_grad = true, dtype = dtype })
  local gradient = torch.randn(size, { dtype = dtype })
  local optimizer = build({ parameter }, options)
  for _ = 1, steps do
    optimizer:zero_grad()
    local loss = (parameter * gradient):sum()
    loss:backward()
    optimizer:step()
  end
  return parameter, optimizer
end

local function state_tensors(optimizer, parameter)
  local entries = {}
  for key, value in pairs(optimizer:state_for(parameter)) do
    if torch.is_tensor(value) then
      entries[#entries + 1] = { key = key, tensor = value }
    end
  end
  table.sort(entries, function(a, b) return a.key < b.key end)
  return entries
end

local function assert_threads_match(build, options, steps, size, dtype, label)
  local single_parameter, single_optimizer =
    with_threads(1, function()
      return run_optimizer(build, options, steps, size, dtype)
    end)
  local threaded_parameter, threaded_optimizer =
    with_threads(2, function()
      return run_optimizer(build, options, steps, size, dtype)
    end)

  assert_same_bits(threaded_parameter, single_parameter, label .. " parameter")

  local single_state = state_tensors(single_optimizer, single_parameter)
  local threaded_state = state_tensors(threaded_optimizer, threaded_parameter)
  assert_eq(#threaded_state, #single_state, label .. ": state size changed")
  for i = 1, #single_state do
    assert_eq(threaded_state[i].key, single_state[i].key,
      label .. ": state entries changed")
    assert_same_bits(threaded_state[i].tensor, single_state[i].tensor,
      label .. " state." .. single_state[i].key)
  end
end

test("large Adam steps match across thread counts", function()
  assert_threads_match(optim.Adam, { lr = 0.01 }, 2, LARGE, torch.float32,
    "adam")
end)

test("large Adam steps match across thread counts in float64", function()
  assert_threads_match(optim.Adam, { lr = 0.01, weight_decay = 1e-4 }, 2,
    LARGE, torch.float64, "adam float64")
end)

test("large SGD steps match across thread counts", function()
  assert_threads_match(optim.SGD,
    { lr = 0.05, momentum = 0.9, nesterov = true, weight_decay = 1e-3 },
    2, LARGE, torch.float32, "sgd")
end)

test("large RMSprop steps match across thread counts", function()
  assert_threads_match(optim.RMSprop,
    { lr = 0.01, alpha = 0.99, momentum = 0.9, centered = true,
      weight_decay = 1e-3 },
    2, LARGE, torch.float32, "rmsprop")
end)

test("large Adagrad steps match across thread counts", function()
  assert_threads_match(optim.Adagrad,
    { lr = 0.05, weight_decay = 1e-3 },
    2, LARGE, torch.float32, "adagrad")
end)

test("large clip_grad_norm_ only reassociates with threads", function()
  local function clipped_norm(thread_count, norm_type)
    return with_threads(thread_count, function()
      torch.manual_seed(99)
      local parameter = torch.randn(LARGE, { requires_grad = true })
      local gradient = torch.randn(LARGE)
      local loss = (parameter * gradient):sum()
      loss:backward()
      local total = optim.clip_grad_norm_({ parameter }, 1, norm_type)
      return total, parameter:grad():clone()
    end)
  end

  local single_total, single_gradient = clipped_norm(1, 2)
  local threaded_total, threaded_gradient = clipped_norm(2, 2)
  assert_true(single_total > 1, "norm should exceed the clip threshold")
  local relative = math.abs(threaded_total - single_total) / single_total
  assert_true(relative < 1e-12,
    string.format("clip norm drifted by %.3g relative with threads", relative))
  -- The scaling factor inherits the norm's rounding, so the scaled gradients
  -- are only compared within the same reassociation tolerance.
  local gradient_relative = (threaded_gradient - single_gradient):abs():max():item()
  assert_true(gradient_relative < 1e-6,
    "clipped gradients drifted: " .. gradient_relative)

  local single_inf = clipped_norm(1, math.huge)
  local threaded_inf = clipped_norm(2, math.huge)
  -- A max reduction is exact regardless of the number of threads.
  assert_eq(threaded_inf, single_inf, "clip infinity norm changed with threads")
end)

test("large optimizer rejects a mismatched state tensor", function()
  torch.manual_seed(7)
  local parameter = torch.randn(LARGE, { requires_grad = true })
  local optimizer = optim.Adam({ parameter }, { lr = 0.01 })
  parameter:sum():backward()
  optimizer:step()
  local state = optimizer:state_for(parameter)
  state.exp_avg = torch.zeros(1000)
  parameter:sum():backward()
  assert_error(function() optimizer:step() end, "shape mismatch")
end)
