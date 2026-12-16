-- Additional Tensor methods: argwhere, bincount, histc, matrix_rank, eig.

local torch = require("torch")

test("Tensor:argwhere returns one-based indices", function()
  local input = torch.tensor({{1, 0}, {0, 1}}, {dtype = torch.int64})
  local indices = input:argwhere()
  assert_eq(indices:totable(), {{1, 1}, {2, 2}})
end)

test("Tensor:bincount counts integer occurrences", function()
  local input = torch.tensor({0, 1, 1, 3}, {dtype = torch.int64})
  assert_eq(input:bincount():totable(), {1, 2, 0, 1})
end)

test("Tensor:bincount supports minlength", function()
  local input = torch.tensor({0, 1}, {dtype = torch.int64})
  assert_eq(input:bincount(nil, 5):totable(), {1, 1, 0, 0, 0})
end)

test("Tensor:histc computes histogram bins", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  assert_eq(input:histc(3, 1, 3):totable(), {1, 1, 1})
end)

test("Tensor:matrix_rank computes rank", function()
  local full = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(full:matrix_rank(), 2)
  local deficient = torch.tensor({{1, 2}, {2, 4}}, {dtype = torch.float64})
  assert_eq(deficient:matrix_rank(), 1)
end)

test("Tensor:eig returns eigenvalues and eigenvectors", function()
  local input = torch.tensor({{2, 1}, {1, 2}}, {dtype = torch.float64})
  local values, vectors = input:eig()
  assert_shape(values, {2, 2})
  assert_shape(vectors, {2, 2, 2})
end)

test("Tensor methods preserve dtypes", function()
  local integers = torch.tensor({0, 1}, {dtype = torch.int64})
  assert_eq(integers:bincount():dtype(), "int64")
  local floats = torch.tensor({1, 2}, {dtype = torch.float64})
  assert_eq(floats:histc(2, 1, 2):dtype(), "int64")
  assert_eq(floats:argwhere():dtype(), "int64")
end)
