local torch = require("torch")

local function f64(values)
  return torch.tensor(values, {dtype = torch.float64})
end

local index = torch.tensor({1, 1, 3}, {dtype = torch.int64})

test("scatter_reduce sums duplicate indices", function()
  local base = torch.zeros(4, {dtype = torch.float64})
  local source = f64({10, 20, 30})
  assert_eq(base:scatter_reduce(1, index, source, "sum"):totable(),
    {30, 0, 30, 0})
end)

test("scatter_reduce supports prod, mean, amax and amin", function()
  local base = torch.ones(2, {dtype = torch.float64})
  local pair = torch.tensor({1, 2}, {dtype = torch.int64})
  local source = f64({4, 5})
  assert_eq(base:scatter_reduce(1, pair, source, "prod"):totable(), {4, 5})
  local zeros = torch.zeros(2, {dtype = torch.float64})
  local duplicates = torch.tensor({1, 1}, {dtype = torch.int64})
  assert_eq(zeros:scatter_reduce(1, duplicates, f64({10, 20}), "mean",
    false):totable(), {15, 0})
  local base2 = f64({1, 9})
  assert_eq(base2:scatter_reduce(1, pair, f64({5, 3}), "amax"):totable(),
    {5, 9})
  assert_eq(base2:scatter_reduce(1, pair, f64({0, 20}), "amin"):totable(),
    {0, 9})
end)

test("include_self=false ignores the existing value", function()
  local base = f64({5, 5, 5})
  local single = torch.tensor({1}, {dtype = torch.int64})
  assert_eq(base:scatter_reduce(1, single, f64({2}), "sum", false):totable(),
    {2, 5, 5})
  assert_eq(base:scatter_reduce(1, single, f64({2}), "sum", true):totable(),
    {7, 5, 5})
end)

test("index_reduce supports prod and mean but not sum", function()
  local base = f64({2, 3})
  local pair = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_eq(base:index_reduce(1, pair, f64({4, 5}), "prod"):totable(),
    {8, 15})
  assert_eq(base:index_reduce(1, pair, f64({4, 5}), "mean"):totable(),
    {3, 4})
  assert_error(function()
    base:index_reduce(1, pair, f64({4, 5}), "sum")
  end, "use index_add")
end)

test("narrow_copy returns a contiguous copy", function()
  local base = torch.arange(0, 6):reshape(2, 3)
  local piece = base:narrow_copy(2, 2, 2)
  assert_eq(piece:sizes(), {2, 2})
  assert_eq(piece:totable(), {{1, 2}, {4, 5}})
  piece:fill_(9)
  assert_eq(base:totable(), {{0, 1, 2}, {3, 4, 5}},
    "mutating the copy must not touch the base")
end)

test("reduce operations validate modes, dimensions and tensors", function()
  local base = f64({1, 2, 3})
  assert_error(function()
    base:scatter_reduce(1, index, f64({1, 2, 3}), "bogus")
  end, "reduce must be one of")
  assert_error(function()
    base:scatter_reduce(3, index, f64({1, 2, 3}), "sum")
  end, "dim")
  assert_error(function()
    base:scatter_reduce(1, "nope", f64({1, 2, 3}), "sum")
  end, "Tensors")
  assert_error(function()
    base:index_reduce(1, torch.tensor({{1}}, {dtype = torch.int64}),
      f64({1}), "sum")
  end, "1-D")
end)
