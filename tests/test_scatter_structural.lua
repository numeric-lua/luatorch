-- Structural scatter helpers: select_scatter, diagonal_scatter, slice_scatter.

local torch = require("torch")

local function floats(values)
  return torch.tensor(values, { dtype = torch.float64 })
end

local function matrix()
  return torch.arange(1, 13, { dtype = torch.float64 }):reshape(3, 4)
end

test("select_scatter replaces one index without touching the input", function()
  local x = matrix()
  local y = x:select_scatter(floats({ 10, 20, 30, 40 }), 1, 2)
  assert_eq(y:totable(), {
    { 1, 2, 3, 4 },
    { 10, 20, 30, 40 },
    { 9, 10, 11, 12 },
  })
  assert_eq(x:totable()[2], { 5, 6, 7, 8 })

  local last = x:select_scatter(floats({ 7, 8, 9, 10 }), 1, -1)
  assert_eq(last:totable()[3], { 7, 8, 9, 10 })
  assert_eq(last:totable()[1], { 1, 2, 3, 4 })
  assert_dtype(last, "float64")
end)

test("diagonal_scatter writes the main and offset diagonals", function()
  local x = torch.zeros(3, 3, { dtype = torch.float64 })
  local main = x:diagonal_scatter(floats({ 1, 2, 3 }))
  assert_eq(main:totable(), {
    { 1, 0, 0 },
    { 0, 2, 0 },
    { 0, 0, 3 },
  })
  assert_eq(x:sum():item(), 0)

  local above = x:diagonal_scatter(floats({ 4, 5 }), 1)
  assert_eq(above:totable(), {
    { 0, 4, 0 },
    { 0, 0, 5 },
    { 0, 0, 0 },
  })

  local below = x:diagonal_scatter(floats({ 6, 7 }), -1)
  assert_eq(below:totable(), {
    { 0, 0, 0 },
    { 6, 0, 0 },
    { 0, 7, 0 },
  })
end)

test("slice_scatter writes inclusive 1-based ranges", function()
  local x = matrix()
  local columns = x:slice_scatter(floats({
    { 1, 1 },
    { 1, 1 },
    { 1, 1 },
  }), 2, 2, 3)
  assert_eq(columns:totable(), {
    { 1, 1, 1, 4 },
    { 5, 1, 1, 8 },
    { 9, 1, 1, 12 },
  })
  assert_eq(x:totable()[1], { 1, 2, 3, 4 })

  local row = x:slice_scatter(floats({ { 9, 9, 9, 9 } }), 1, 2, 2)
  assert_eq(row:totable()[2], { 9, 9, 9, 9 })
  assert_eq(row:totable()[1], { 1, 2, 3, 4 })

  local all = x:slice_scatter(torch.ones(3, 4, { dtype = torch.float64 }), 1)
  assert_eq(all:sum():item(), 12)
end)

test("slice_scatter supports steps, negative bounds, and empty ranges", function()
  local x = torch.arange(1, 7, { dtype = torch.float64 })
  local stepped = x:slice_scatter(floats({ 10, 20, 30 }), 1, 1, 5, 2)
  assert_eq(stepped:totable(), { 10, 2, 20, 4, 30, 6 })

  local negative = x:slice_scatter(floats({ 90, 80 }), 1, -2, -1)
  assert_eq(negative:totable(), { 1, 2, 3, 4, 90, 80 })

  local empty = x:slice_scatter(floats({}), 1, 4, 2)
  assert_eq(empty:totable(), x:totable())
  assert_true(empty ~= x)
end)

test("module-level structural scatter wrappers forward", function()
  local x = matrix()
  local row = torch.select_scatter(x, floats({ 1, 1, 1, 1 }), 1, 1)
  assert_eq(row:totable()[1], { 1, 1, 1, 1 })

  local diagonal = torch.diagonal_scatter(torch.zeros(2, 2,
    { dtype = torch.float64 }), floats({ 3, 4 }), 0, 2, 1)
  assert_eq(diagonal:totable(), {
    { 3, 0 },
    { 0, 4 },
  })

  local sliced = torch.slice_scatter(x, floats({ { 0 }, { 0 }, { 0 } }), 2, 4)
  assert_eq(sliced:totable(), {
    { 1, 2, 3, 0 },
    { 5, 6, 7, 0 },
    { 9, 10, 11, 0 },
  })
end)

test("structural scatters carry gradients", function()
  local selected = torch.zeros(2, 2, { dtype = torch.float64,
    requires_grad = true })
  local row = torch.ones(2, { dtype = torch.float64, requires_grad = true })
  selected:select_scatter(row, 1, 1):sum():backward()
  assert_eq(selected:grad():totable(), { { 0, 0 }, { 1, 1 } })
  assert_eq(row:grad():totable(), { 1, 1 })

  local diagonal = torch.zeros(2, 2, { dtype = torch.float64,
    requires_grad = true })
  local values = torch.ones(2, { dtype = torch.float64,
    requires_grad = true })
  diagonal:diagonal_scatter(values):sum():backward()
  assert_eq(diagonal:grad():totable(), { { 0, 1 }, { 1, 0 } })
  assert_eq(values:grad():totable(), { 1, 1 })

  local sliced = torch.zeros(2, 2, { dtype = torch.float64,
    requires_grad = true })
  local patch = torch.ones(1, 2, { dtype = torch.float64,
    requires_grad = true })
  sliced:slice_scatter(patch, 1, 1, 1):sum():backward()
  assert_eq(sliced:grad():totable(), { { 0, 0 }, { 1, 1 } })
  assert_eq(patch:grad():totable(), { { 1, 1 } })
end)

test("structural scatters validate arguments and selection shapes", function()
  local x = torch.zeros(2, 2, { dtype = torch.float64 })

  assert_error(function() x:select_scatter(1, 1, 1) end,
    "source Tensor")
  assert_error(function()
    x:select_scatter(floats({ 1, 2 }), 1, 1.5)
  end, "index must be an integer")
  assert_error(function()
    x:select_scatter(floats({ 1, 2 }), 1, 0)
  end, "out of range")
  assert_error(function()
    x:select_scatter(floats({ 1, 2 }), 1, 3)
  end, "out of range")
  assert_error(function()
    x:select_scatter(floats({ 1, 2, 3 }), 1, 1)
  end, "size equal")

  assert_error(function() x:diagonal_scatter(1) end, "source Tensor")
  assert_error(function()
    x:diagonal_scatter(floats({ 1, 2 }), 0.5)
  end, "offset must be an integer")
  assert_error(function()
    x:diagonal_scatter(floats({ 1, 2 }), 0, 1, 1)
  end, "must be different")
  assert_error(function()
    x:diagonal_scatter(floats({ 1, 2 }), 0, 1, 3)
  end, "out of range")
  assert_error(function()
    x:diagonal_scatter(floats({ 1, 2, 3 }))
  end, "size")

  assert_error(function() x:slice_scatter(1, 1) end, "source Tensor")
  assert_error(function()
    x:slice_scatter(floats({ 1, 2 }), 1, 1, 2, 0)
  end, "positive integer")
  assert_error(function()
    x:slice_scatter(floats({ 1, 2 }), 1, 1, 2, -1)
  end, "positive integer")
  assert_error(function()
    x:slice_scatter(floats({ 1, 2 }), 1, 1.5)
  end, "start must be an integer")
  assert_error(function()
    x:slice_scatter(floats({ 1, 2 }), 1, 1, 2.5)
  end, "stop must be an integer")
  assert_error(function()
    x:slice_scatter(floats({ 1, 2, 3 }), 1)
  end, "size")

  assert_error(function() torch.select_scatter(1, floats({ 1 }), 1, 1) end,
    "expects a tensor")
  assert_error(function() torch.diagonal_scatter(1, floats({ 1 })) end,
    "expects a tensor")
  assert_error(function() torch.slice_scatter(1, floats({ 1 })) end,
    "expects a tensor")
end)
