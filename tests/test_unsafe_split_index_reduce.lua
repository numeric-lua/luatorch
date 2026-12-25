-- Top-level index_reduce_ and unsafe split/chunk aliases.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("torch.index_reduce_ applies reduce in place", function()
  local input = t({2, 3, 4})
  local index = torch.tensor({1, 3}, { dtype = torch.int64 })
  local source = t({5, 10})
  local result = torch.index_reduce_(input, 1, index, source, "prod")
  assert_true(result == input)
  assert_eq(input:totable(), {10, 3, 40})
end)

test("torch.unsafe_split matches split", function()
  local input = t({1, 2, 3, 4})
  local parts = torch.unsafe_split(input, 2)
  assert_eq(#parts, 2)
  assert_eq(parts[1]:totable(), {1, 2})
  assert_eq(parts[2]:totable(), {3, 4})
end)

test("torch.unsafe_chunk matches chunk", function()
  local input = t({1, 2, 3, 4})
  local parts = torch.unsafe_chunk(input, 2)
  assert_eq(#parts, 2)
  assert_eq(parts[1]:totable(), {1, 2})
end)

test("torch.unsafe_split_with_sizes matches split_with_sizes", function()
  local input = t({1, 2, 3, 4})
  local parts = torch.unsafe_split_with_sizes(input, {1, 3})
  assert_eq(#parts, 2)
  assert_eq(parts[1]:totable(), {1})
  assert_eq(parts[2]:totable(), {2, 3, 4})
end)

test("Tensor unsafe split/chunk methods delegate", function()
  local input = t({1, 2, 3, 4})
  local by_size = input:unsafe_split(2)
  assert_eq(#by_size, 2)
  local by_chunk = input:unsafe_chunk(2)
  assert_eq(#by_chunk, 2)
  local by_sections = input:unsafe_split_with_sizes({2, 2})
  assert_eq(#by_sections, 2)
  assert_eq(by_sections[2]:totable(), {3, 4})
end)

test("split aliases preserve dtypes", function()
  local input = t({1, 2, 3, 4})
  assert_eq(torch.unsafe_split(input, 2)[1]:dtype(), "float64")
  assert_eq(torch.unsafe_chunk(input, 2)[1]:dtype(), "float64")
end)

test("split aliases validate tensor inputs", function()
  assert_error(function() torch.unsafe_split(1, 2) end, "tensor")
  assert_error(function() torch.index_reduce_(1, 1, 1, 1, "prod") end,
    "tensor")
end)
