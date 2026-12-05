-- In-place filling aliases: fill_, zero_, normal_, uniform_, bernoulli_.

local torch = require("torch")

local function all(tensor, predicate)
  for _, value in ipairs(tensor:flatten():totable()) do
    if not predicate(value) then return false end
  end
  return true
end

test("fill_ writes a scalar and returns the input", function()
  local x = torch.zeros(2, 2, {dtype = torch.float64})
  assert_true(torch.fill_(x, 3) == x)
  assert_eq(x:totable(), {{3, 3}, {3, 3}})
end)

test("zero_ clears the tensor", function()
  local x = torch.ones(3, {dtype = torch.float64})
  assert_true(torch.zero_(x) == x)
  assert_eq(x:totable(), {0, 0, 0})
end)

test("normal_ with zero std fills the mean", function()
  local x = torch.zeros(2, 3, {dtype = torch.float64})
  torch.normal_(x, 5, 0)
  assert_true(all(x, function(v) return v == 5 end))
end)

test("uniform_ samples inside the interval", function()
  local x = torch.zeros(100, {dtype = torch.float64})
  torch.uniform_(x, -1, 1)
  assert_true(all(x, function(v) return v >= -1 and v < 1 end))
end)

test("bernoulli_ samples zeros and ones", function()
  local x = torch.zeros(20, {dtype = torch.float64})
  torch.bernoulli_(x, 0)
  assert_true(all(x, function(v) return v == 0 end))
  torch.bernoulli_(x, 1)
  assert_true(all(x, function(v) return v == 1 end))
end)

test("aliases preserve dtype and return the same object", function()
  local half = torch.zeros(2, {dtype = torch.float16})
  assert_true(torch.fill_(half, 1) == half)
  assert_eq(half:dtype(), "float16")
  assert_true(torch.zero_(half) == half)
  assert_true(torch.normal_(half, 0, 0) == half)
  assert_true(torch.uniform_(half, 0, 1) == half)
  assert_true(torch.bernoulli_(half, 0.5) == half)
end)

test("in-place filling aliases validate tensors", function()
  assert_error(function() torch.fill_(1, 2) end, "expects a tensor")
  assert_error(function() torch.zero_(1) end, "expects a tensor")
  assert_error(function() torch.normal_(1, 0, 1) end, "expects a tensor")
  assert_error(function() torch.uniform_(1, 0, 1) end, "expects a tensor")
  assert_error(function() torch.bernoulli_(1, 0.5) end, "expects a tensor")
end)
