-- Additional random helpers: normal, uniform, poisson, randint_like,
-- bernoulli_like.

local torch = require("torch")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("normal supports fixed mean/std and dtype", function()
  local constant = torch.normal(5, 0, {2, 3}, { dtype = torch.float64 })
  assert_shape(constant, {2, 3})
  assert_eq(constant:dtype(), "float64")
  assert_true(all(constant, function(v) return v == 5 end))

  torch.manual_seed(42)
  local first = torch.normal(0, 1, 4):totable()
  torch.manual_seed(42)
  local second = torch.normal(0, 1, 4):totable()
  assert_eq(first, second)
end)

test("uniform samples inside the requested interval", function()
  local sample = torch.uniform(-2, 3, {3, 4})
  assert_shape(sample, {3, 4})
  assert_true(all(sample, function(v) return v >= -2 and v < 3 end))
  assert_error(function() torch.uniform(3, 2, {2}) end, "greater")
end)

test("poisson returns non-negative integer counts", function()
  assert_true(all(torch.poisson(0, {2, 3}), function(v) return v == 0 end))
  local sample = torch.poisson(2, {2, 3})
  assert_shape(sample, {2, 3})
  assert_true(all(sample, function(v) return v >= 0 and v % 1 == 0 end))
  assert_error(function() torch.poisson(-1, {2}) end, "non-negative")
end)

test("randint_like follows the source shape and dtype", function()
  local source = torch.zeros(2, 4, { dtype = torch.int64 })
  local sample = torch.randint_like(source, 0, 5)
  assert_shape(sample, {2, 4})
  assert_eq(sample:dtype(), "int64")
  assert_true(all(sample, function(v) return v >= 0 and v < 5 end))
  assert_error(function() torch.randint_like(source) end, "bounds")
end)

test("bernoulli_like samples zeros and ones", function()
  local source = torch.zeros(2, 3)
  assert_true(all(torch.bernoulli_like(source, 0),
    function(v) return v == 0 end))
  assert_true(all(torch.bernoulli_like(source, 1),
    function(v) return v == 1 end))
  assert_shape(torch.bernoulli_like(source), {2, 3})
  assert_error(function() torch.bernoulli_like(1) end, "expects a tensor")
end)

test("random helpers validate their scalar arguments", function()
  assert_error(function() torch.normal(0, -1, {2}) end, "non-negative")
  assert_error(function() torch.normal(math.huge, 1, {2}) end, "finite")
  assert_error(function() torch.uniform(-math.huge, 1, {2}) end, "finite")
  assert_error(function() torch.poisson(math.huge, {2}) end, "finite")
end)

test("random helpers preserve shape options and dtypes", function()
  assert_eq(torch.normal(0, 1, 2, 3, { dtype = torch.float16 }):dtype(),
    "float16")
  assert_shape(torch.uniform(0, 1, {2}, { dtype = torch.float64 }), {2})
  assert_shape(torch.poisson(1, 2, 3), {2, 3})
end)
