-- Boolean-mask and broadcasting advanced assignment.

local torch = require("torch")

local function ints(values)
  return torch.tensor(values, { dtype = torch.int64 })
end

local function floats(values)
  return torch.tensor(values, { dtype = torch.float64 })
end

local function bools(values)
  return torch.tensor(values, { dtype = torch.bool })
end

test("boolean mask assignment zeroes positives in place", function()
  local x = torch.tensor({ { 1, -2 }, { 3, -4 } }, { dtype = torch.float64 })
  local mask = x:gt(0)
  x[mask] = 0
  assert_tensor(x, { { 0, -2 }, { 0, -4 } })
  assert_dtype(x, "float64")
end)

test("boolean mask assignment accepts a tensor value", function()
  local x = torch.zeros(2, 2, { dtype = torch.float64 })
  local mask = bools({ { true, false }, { false, true } })
  x[mask] = floats({ 7, 8 })
  assert_tensor(x, { { 7, 0 }, { 0, 8 } })
end)

test("index_put with a boolean mask returns a new tensor", function()
  local x = torch.zeros(2, 3, { dtype = torch.float64 })
  local mask = bools({ { true, false, true }, { false, true, false } })
  local y = x:index_put({ mask }, 3.0)
  assert_shape(y, { 2, 3 })
  assert_tensor(y, { { 3, 0, 3 }, { 0, 3, 0 } })
  assert_eq(x:sum():item(), 0)
end)

test("index_put_ with a boolean mask mutates and returns self", function()
  local x = torch.zeros(2, 2, { dtype = torch.float64 })
  local mask = bools({ { true, false }, { false, true } })
  assert_true(x:index_put_({ mask }, 5) == x)
  assert_tensor(x, { { 5, 0 }, { 0, 5 } })
end)

test("index_put_ with a boolean mask accumulates", function()
  local x = torch.zeros(3, { dtype = torch.float64 })
  local mask = bools({ true, false, true })
  x:index_put_({ mask }, 2)
  x:index_put_({ mask }, 3, true)
  assert_tensor(x, { 5, 0, 5 })
end)

test("boolean masks broadcast over leading dimensions", function()
  local x = torch.zeros(3, 4, { dtype = torch.float64 })
  local mask = bools({ true, false, true })
  x:index_put_({ mask }, 1)
  assert_tensor(x, {
    { 1, 1, 1, 1 },
    { 0, 0, 0, 0 },
    { 1, 1, 1, 1 },
  })
end)

test("index_put broadcasting integer index tensors of any rank", function()
  local x = torch.zeros(3, 4, { dtype = torch.float64 })
  local rows = ints({ { 1 }, { 2 } })   -- shape (2, 1)
  local cols = ints({ { 1, 2, 3 } })    -- shape (1, 3)
  local y = x:index_put({ rows, cols }, torch.ones(2, 3,
    { dtype = torch.float64 }))
  assert_tensor(y, {
    { 1, 1, 1, 0 },
    { 1, 1, 1, 0 },
    { 0, 0, 0, 0 },
  })
  assert_eq(x:sum():item(), 0)

  local returned = x:index_put_({ rows, cols }, 2)
  assert_true(returned == x)
  assert_tensor(x, {
    { 2, 2, 2, 0 },
    { 2, 2, 2, 0 },
    { 0, 0, 0, 0 },
  })
end)

test("index_put accepts 0-d tensor values", function()
  local scalar = torch.tensor(7, { dtype = torch.float64 })
  assert_eq(scalar:dim(), 0)

  local x = torch.zeros(3, { dtype = torch.float64 })
  x:index_put_({ ints({ 1, 3 }) }, scalar)
  assert_tensor(x, { 7, 0, 7 })

  local mask = bools({ false, true, false })
  local y = x:index_put({ mask }, scalar)
  assert_tensor(y, { 7, 7, 7 })
  assert_tensor(x, { 7, 0, 7 })
end)

test("index_put accepts number values for integer tensors", function()
  local x = torch.zeros(3, { dtype = torch.int64 })
  local mask = bools({ true, false, true })
  x[mask] = 4
  assert_tensor(x, { 4, 0, 4 })
  assert_dtype(x, "int64")
end)

test("masked_fill accepts tensor values", function()
  local x = torch.tensor({ 1, 2, 3, 4 }, { dtype = torch.float64 })
  local mask = bools({ true, false, true, false })
  local y = x:masked_fill(mask, torch.tensor(9, { dtype = torch.float64 }))
  assert_tensor(y, { 9, 2, 9, 4 })
  assert_tensor(x, { 1, 2, 3, 4 })
end)

test("masked_fill_ accepts tensor values and returns self", function()
  local x = torch.tensor({ 1, 2, 3, 4 }, { dtype = torch.float64 })
  local mask = bools({ true, false, true, false })
  assert_true(x:masked_fill_(mask,
    torch.tensor(0, { dtype = torch.float64 })) == x)
  assert_tensor(x, { 0, 2, 0, 4 })
end)

test("masked_scatter_ fills in place and returns self", function()
  local base = torch.tensor({ { 1, 2 }, { 3, 4 } }, { dtype = torch.float64 })
  local mask = bools({ { true, false }, { false, true } })
  local source = torch.tensor({ 9, 8 }, { dtype = torch.float64 })
  assert_true(base:masked_scatter_(mask, source) == base)
  assert_tensor(base, { { 9, 2 }, { 3, 8 } })

  local wrapper = torch.tensor({ 1, 2, 3 }, { dtype = torch.float64 })
  local returned = torch.masked_scatter_(wrapper, bools({ false, true, false }),
    torch.tensor({ 5 }, { dtype = torch.float64 }))
  assert_true(returned == wrapper)
  assert_tensor(wrapper, { 1, 5, 3 })
end)

test("masked and advanced assignment reject bad inputs", function()
  local x = torch.zeros(2, 3, { dtype = torch.float64 })
  local mask = bools({ { true, false, true }, { false, true, false } })

  assert_error(function() x[torch.ones(2, 3)] = 1 end,
    "only boolean tensors can be used as index keys")
  assert_error(function() x[mask] = "nope" end,
    "number or Tensor")
  assert_error(function() x:index_put({ torch.ones(2, 3) }, 1) end,
    "must be an integer Tensor")
  assert_error(function() x:index_put({ mask, ints({ 1 }) }, 1) end,
    "sole index")
  assert_error(function() x:index_put({ mask }, "nope") end,
    "values Tensor or number")
  assert_error(function() x:masked_fill(torch.ones(2, 3), 1) end,
    "bool tensor")
  assert_error(function() x:masked_fill(mask, "nope") end,
    "number or Tensor value")
  assert_error(function() x:masked_fill_(mask, "nope") end,
    "number or Tensor value")
  assert_error(function() x:masked_scatter_(torch.ones(2, 3), floats(1)) end,
    "bool tensor")
  assert_error(function() x:masked_scatter_(mask, "nope") end,
    "mask and source Tensors")
end)

test("masked value shape mismatches keep the ATen message", function()
  local x = torch.zeros(3, { dtype = torch.float64 })
  local mask = bools({ true, false, true })
  assert_error(function() x:index_put_({ mask }, floats({ 1, 2, 3 })) end,
    "cannot be broadcast")
  assert_error(function() x:masked_scatter_(mask, floats({ 1 })) end,
    "source")
end)
