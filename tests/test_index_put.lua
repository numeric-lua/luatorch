-- Advanced index assignment: index_put/index_put_ and in-place index aliases.

local torch = require("torch")

local function ints(values)
  return torch.tensor(values, { dtype = torch.int64 })
end

local function floats(values)
  return torch.tensor(values, { dtype = torch.float64 })
end

local function zero(tensor)
  for _, value in ipairs(tensor:flatten():totable()) do
    if value ~= 0 then return false end
  end
  return true
end

test("index_put writes coordinates and leaves the input unchanged", function()
  local x = torch.zeros(3, 4, { dtype = torch.float64 })
  local y = x:index_put({ ints({ 1, 3 }), ints({ 2, 4 }) }, floats({ 5, 7 }))
  assert_shape(y, { 3, 4 })
  assert_eq(y:totable()[1][2], 5)
  assert_eq(y:totable()[3][4], 7)
  assert_true(zero(x), "out-of-place index_put mutated its input")
end)

test("index_put_ mutates in place and returns the same tensor", function()
  local x = torch.zeros(2, 3, { dtype = torch.float64 })
  local returned = x:index_put_({ ints({ 2 }), ints({ 1, 3 }) }, floats({ 4, 6 }))
  assert_true(returned == x)
  assert_eq(x:totable()[2][1], 4)
  assert_eq(x:totable()[2][3], 6)
  assert_eq(x:sum():item(), 10)
  assert_dtype(x, "float64")
end)

test("index_put broadcasts scalar values", function()
  local x = torch.zeros(2, 3, 4, { dtype = torch.float64 })
  local y = x:index_put({ ints({ 1, 2 }), ints({ 1, 3 }) },
    floats(7))
  assert_shape(y, { 2, 3, 4 })
  assert_eq(y:totable()[1][1], { 7, 7, 7, 7 })
  assert_eq(y:totable()[2][3], { 7, 7, 7, 7 })
  assert_eq(y:sum():item(), 56)
end)

test("index_put broadcasts over trailing dimensions", function()
  local x = torch.zeros(2, 3, 4, { dtype = torch.float64 })
  local values = torch.ones(2, 4, { dtype = torch.float64 })
  local y = x:index_put({ ints({ 1, 2 }), ints({ 2, 3 }) }, values)
  assert_eq(y:totable()[1][2], { 1, 1, 1, 1 })
  assert_eq(y:totable()[2][3], { 1, 1, 1, 1 })
  assert_eq(y:sum():item(), 8)
end)

test("index_put accepts negative and int32 indices", function()
  local x = torch.zeros(3, { dtype = torch.float64 })
  x:index_put_({ ints({ -1 }) }, floats(9))
  assert_eq(x:totable()[3], 9)
  x:index_put_({ torch.tensor({ -3 }, { dtype = torch.int32 }) }, floats(2))
  assert_eq(x:totable()[1], 2)
end)

test("index_put accumulate sums duplicate coordinates", function()
  local x = torch.zeros(2, { dtype = torch.float64 })
  x:index_put_({ ints({ 1, 1 }) }, floats({ 2, 3 }), true)
  assert_eq(x:totable()[1], 5)

  local y = torch.zeros(2, { dtype = torch.float64 })
  y:index_put_({ ints({ 1, 2 }) }, floats({ 2, 3 }), false)
  assert_eq(y:totable(), { 2, 3 })
end)

test("index_put preserves integer dtype and gradients", function()
  local integers = torch.zeros(3, { dtype = torch.int64 })
  torch.index_put_(integers, { ints({ 1, 3 }) }, ints({ 2, 4 }))
  assert_dtype(integers, "int64")
  assert_eq(integers:totable(), { 2, 0, 4 })

  local x = torch.zeros(3, { dtype = torch.float64, requires_grad = true })
  local values = torch.ones(2, { dtype = torch.float64, requires_grad = true })
  local y = x:index_put({ ints({ 1, 3 }) }, values)
  y:sum():backward()
  assert_eq(x:grad():totable(), { 0, 1, 0 })
  assert_eq(values:grad():totable(), { 1, 1 })
end)

test("module-level index_put wrappers forward", function()
  local x = torch.zeros(2, 2, { dtype = torch.float64 })
  local y = torch.index_put(x, { ints({ 1, 2 }), ints({ 2, 1 }) },
    floats({ 3, 4 }))
  assert_eq(y:totable(), { { 0, 3 }, { 4, 0 } })
  assert_true(zero(x))

  local returned = torch.index_put_(x, { ints({ 2 }), ints({ 2 }) }, floats(5))
  assert_true(returned == x)
  assert_eq(x:totable()[2][2], 5)
end)

test("in-place indexing aliases mutate and return the input", function()
  local copied = torch.zeros(3, 2, { dtype = torch.float64 })
  assert_true(torch.index_copy_(copied, 1, ints({ 1, 3 }),
    torch.ones(2, 2, { dtype = torch.float64 })) == copied)
  assert_eq(copied:totable(), { { 1, 1 }, { 0, 0 }, { 1, 1 } })

  local filled = torch.zeros(3, { dtype = torch.float64 })
  assert_true(torch.index_fill_(filled, 1, ints({ 2 }), 7) == filled)
  assert_eq(filled:totable(), { 0, 7, 0 })

  local masked = torch.zeros(2, 2, { dtype = torch.float64 })
  local mask = torch.tensor({ { true, false }, { false, true } })
  assert_true(torch.masked_fill_(masked, mask, -1) == masked)
  assert_eq(masked:totable(), { { -1, 0 }, { 0, -1 } })

  local scattered = torch.ones(2, 2, { dtype = torch.float64 })
  assert_true(torch.scatter_add_(scattered, 2, ints({ { 1 }, { 2 } }),
    torch.ones(2, 1, { dtype = torch.float64 })) == scattered)
  assert_eq(scattered:totable(), { { 2, 1 }, { 1, 2 } })
end)

test("index_put validates its indices", function()
  local x = torch.zeros(2, 3, { dtype = torch.float64 })
  local values = floats(1)
  assert_error(function() x:index_put(nil, values) end,
    "non-empty table")
  assert_error(function() x:index_put({}, values) end,
    "non-empty table")
  assert_error(function()
    x:index_put({ ints({ 1 }), ints({ 1 }), ints({ 1 }) }, values)
  end, "more index tensors than dimensions")
  assert_error(function() x:index_put({ 1 }, values) end, "not a Tensor")
  assert_error(function()
    x:index_put({ torch.tensor({ true, false }, { dtype = torch.bool }),
      ints({ 1 }) }, values)
  end, "sole index")
  assert_error(function()
    x:index_put({ torch.ones(1, { dtype = torch.float64 }) }, values)
  end, "must be an integer Tensor")
  assert_error(function() x:index_put({ ints({ 4 }) }, values) end,
    "out of range")
  assert_error(function() x:index_put({ ints({ 0 }) }, values) end,
    "out of range")
  assert_error(function() x:index_put({ ints({ -4 }) }, values) end,
    "out of range")
  assert_error(function() x:index_put({ ints({ 1 }) }, "nope") end,
    "values Tensor or number")
end)

test("in-place indexing aliases validate their input", function()
  assert_error(function() torch.index_put_(1, {}, floats(1)) end,
    "expects a tensor")
  assert_error(function() torch.index_copy_(1, 1, ints({ 1 }), floats(1)) end,
    "expects a tensor")
  assert_error(function() torch.index_fill_(1, 1, ints({ 1 }), 0) end,
    "expects a tensor")
  assert_error(function() torch.masked_fill_(1, torch.ones(1), 0) end,
    "expects a tensor")
  assert_error(function() torch.scatter_add_(1, 1, ints({ 1 }), floats(1)) end,
    "expects a tensor")
end)
