-- diagflat, reshape_as, negative, split_with_sizes, renorm.

local torch = require("torch")

test("Tensor:diagflat builds a diagonal matrix", function()
  local input = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_eq(input:diagflat():totable(), {{1, 0}, {0, 2}})
  assert_eq(input:diagflat(1):totable(),
    {{0, 1, 0}, {0, 0, 2}, {0, 0, 0}})
end)

test("Tensor:reshape_as uses the other shape", function()
  local input = torch.tensor({1, 2, 3, 4}, {dtype = torch.float64})
  local other = torch.zeros(2, 2)
  local output = input:reshape_as(other)
  assert_shape(output, {2, 2})
  assert_eq(output:get(2, 1), 3)
end)

test("Tensor:negative negates values", function()
  local input = torch.tensor({1, -2}, {dtype = torch.float64})
  assert_eq(input:negative():totable(), {-1, 2})
  assert_eq(input:totable(), {1, -2})
end)

test("split_with_sizes splits along a dimension", function()
  local input = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64})
  local pieces = input:split_with_sizes({1, 2}, 2)
  assert_eq(#pieces, 2)
  assert_shape(pieces[1], {2, 1})
  assert_shape(pieces[2], {2, 2})
  assert_eq(pieces[2]:get(1, 2), 3)
  local top = torch.split_with_sizes(input, {1, 1}, 1)
  assert_eq(#top, 2)
end)

test("renorm rescales vectors exceeding maxnorm", function()
  local input = torch.tensor({{3, 4}}, {dtype = torch.float64})
  local output = torch.renorm(input, 2, 2, 1)
  assert_near(output:get(1, 1), 0.6, 1e-9)
  assert_near(output:get(1, 2), 0.8, 1e-9)
  local inside = torch.tensor({{0, 1}}, {dtype = torch.float64})
  assert_true(torch.renorm(inside, 2, 2, 5):allclose(inside))
end)

test("Tensor:renorm matches top-level renorm", function()
  local input = torch.tensor({{3, 4}}, {dtype = torch.float64})
  assert_true(input:renorm(2, 2, 1):allclose(torch.renorm(input, 2, 2, 1)))
end)

test("new helpers validate inputs", function()
  assert_error(function()
    torch.split_with_sizes(torch.ones(4), {1, 2})
  end, "sum")
  assert_error(function()
    torch.ones(2):reshape_as(1)
  end, "tensor")
end)
