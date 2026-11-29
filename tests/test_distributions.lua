-- Random distributions: bernoulli, exponential, geometric, cauchy, log_normal.

local torch = require("torch")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("bernoulli samples zero/one and is reproducible with a seed", function()
  assert_true(all(torch.bernoulli(0, {3, 4}), function(v) return v == 0 end))
  assert_true(all(torch.bernoulli(1, {3, 4}), function(v) return v == 1 end))
  local sample = torch.bernoulli(0.5, 3, 4)
  assert_shape(sample, {3, 4})
  assert_true(all(sample, function(v) return v == 0 or v == 1 end))

  torch.manual_seed(123)
  local first = torch.bernoulli(0.5, 5):totable()
  torch.manual_seed(123)
  local second = torch.bernoulli(0.5, 5):totable()
  assert_eq(first, second)
end)

test("exponential samples are non-negative and shape-preserving", function()
  local sample = torch.exponential(2, {2, 3}, { dtype = torch.float64 })
  assert_shape(sample, {2, 3})
  assert_eq(sample:dtype(), "float64")
  assert_true(all(sample, function(v) return v >= 0 end))
  assert_error(function() torch.exponential(0, {2}) end, "positive")
end)

test("geometric samples are non-negative integers", function()
  assert_true(all(torch.geometric(1, {2, 3}), function(v) return v == 0 end))
  local sample = torch.geometric(0.5, {2, 3})
  assert_shape(sample, {2, 3})
  assert_true(all(sample, function(v) return v >= 0 and v % 1 == 0 end))
  assert_error(function() torch.geometric(0, {2}) end, "(0, 1]")
end)

test("cauchy samples preserve shape and dtype", function()
  local sample = torch.cauchy(10, 0.5, {2, 3})
  assert_shape(sample, {2, 3})
  assert_true(all(sample, function(v) return v == v end))
  assert_error(function() torch.cauchy(0, 0, {2}) end, "positive")
  assert_error(function() torch.cauchy(math.huge, 1, {2}) end, "finite")
end)

test("log_normal samples are positive", function()
  local sample = torch.log_normal(0, 1, {3, 2})
  assert_shape(sample, {3, 2})
  assert_true(all(sample, function(v) return v > 0 end))
  assert_error(function() torch.log_normal(0, -1, {2}) end, "non-negative")
end)

test("distribution shapes and dtypes are validated", function()
  assert_eq(torch.bernoulli(0.5, {2}, { dtype = torch.float16 }):dtype(),
    "float16")
  assert_error(function() torch.bernoulli(-0.1, {2}) end, "[0, 1]")
  assert_error(function() torch.bernoulli(0.5, {2}, { dtype = torch.int64 }) end,
    "floating")
  assert_error(function() torch.geometric(0.5, {-1}) end, "non-negative")
  assert_error(function() torch.bernoulli(0.5) end, "shape")
end)
