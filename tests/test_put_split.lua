local torch = require("torch")

test("put writes flat positions and the last duplicate wins", function()
  local base = torch.zeros(5)
  local index = torch.tensor({1, 3, 3}, {dtype = torch.int64})
  local source = torch.tensor({10, 20, 30})
  assert_eq(torch.put(base, index, source):totable(), {10, 0, 30, 0, 0})
  assert_near(base:totable(), {0, 0, 0, 0, 0}, 0)
end)

test("put accumulates when asked", function()
  local base = torch.zeros(5)
  local index = torch.tensor({1, 3, 3}, {dtype = torch.int64})
  local source = torch.tensor({10, 20, 30})
  assert_eq(torch.put(base, index, source, true):totable(), {10, 0, 50, 0, 0})
end)

test("put_ mutates and returns the same tensor", function()
  local base = torch.zeros(5, {dtype = torch.float64})
  local index = torch.tensor({2, 5}, {dtype = torch.int64})
  local source = torch.tensor({7.0, 9.0}, {dtype = torch.float64})
  local result = base:put_(index, source)
  assert_true(rawequal(result, base), "put_ returns self")
  assert_near(base:totable(), {0, 7, 0, 0, 9}, 0)
end)

test("put validates index, source and range", function()
  local base = torch.zeros(4)
  local index = torch.tensor({1, 2}, {dtype = torch.int64})
  assert_error(function() base:put(torch.tensor({{1}}, {dtype = torch.int64}),
    torch.ones(1)) end, "1-D")
  assert_error(function() base:put(index, torch.ones(3)) end,
    "number of indices")
  assert_error(function() base:put(torch.tensor({9}, {dtype = torch.int64}),
    torch.ones(1)) end, "out of range")
  assert_error(function() base:put("nope", torch.ones(1)) end, "Tensors")
  assert_eq(base:totable(), {0, 0, 0, 0})
end)

test("tensor_split divides into sections of equal size", function()
  local input = torch.arange(0, 10):reshape(2, 5)
  local pieces = torch.tensor_split(input, 3, 2)
  assert_eq(#pieces, 3)
  assert_eq(pieces[1]:sizes(), {2, 2})
  assert_eq(pieces[2]:sizes(), {2, 2})
  assert_eq(pieces[3]:sizes(), {2, 1})
  assert_near(pieces[1]:totable(), {{0, 1}, {5, 6}}, 0)
end)

test("tensor_split honours 1-based split points", function()
  local input = torch.arange(1, 6)
  local pieces = torch.tensor_split(input, {2, 4})
  assert_eq(#pieces, 3)
  assert_eq(pieces[1]:totable(), {1})
  assert_eq(pieces[2]:totable(), {2, 3})
  assert_eq(pieces[3]:totable(), {4, 5})
end)

test("tensor_split rejects bad sections and points", function()
  local input = torch.arange(1, 6)
  assert_error(function() torch.tensor_split(input, 0) end,
    "positive integer")
  assert_error(function() torch.tensor_split(input, 1.5) end,
    "positive integer")
  assert_error(function() torch.tensor_split(input, {0}) end,
    "out of range")
  assert_error(function() torch.tensor_split(input, {7}) end,
    "out of range")
  assert_error(function() torch.tensor_split(input, {2.5}) end,
    "integers")
  assert_error(function() torch.tensor_split(input, "nope") end,
    "number or a table")
  assert_error(function() torch.tensor_split(1, 2) end, "expects a tensor")
end)

test("tensor_split keeps empty sections for duplicate points", function()
  local input = torch.arange(1, 6)
  local pieces = torch.tensor_split(input, {2, 2})
  assert_eq(#pieces, 3)
  assert_eq(pieces[1]:numel(), 1)
  assert_eq(pieces[2]:numel(), 0)
  assert_eq(pieces[3]:numel(), 4)
  assert_eq(pieces[3]:totable(), {2, 3, 4, 5})
end)

test("tensor_split returns the requested number of sections", function()
  local input = torch.arange(1, 6)
  local pieces = torch.tensor_split(input, 7)
  assert_eq(#pieces, 7)
  for index = 1, 5 do
    assert_eq(pieces[index]:numel(), 1)
  end
  assert_eq(pieces[6]:numel(), 0)
  assert_eq(pieces[7]:numel(), 0)
  local at_end = torch.tensor_split(input, {6})
  assert_eq(#at_end, 2)
  assert_eq(at_end[1]:numel(), 5)
  assert_eq(at_end[2]:numel(), 0)
end)
