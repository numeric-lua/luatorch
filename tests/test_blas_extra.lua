-- BLAS-like helpers: inner, addmv, addbmm, addr, bilinear.

local torch = require("torch")

test("inner computes the last-dimension dot product", function()
  local first = torch.tensor({1, 2, 3}, {dtype = torch.float64})
  local second = torch.tensor({4, 5, 6}, {dtype = torch.float64})
  assert_eq(torch.inner(first, second):item(), 32)
  local matrix = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  assert_eq(torch.inner(matrix, matrix):totable(), {5, 25})
end)

test("addmv applies beta and alpha scaling", function()
  local input = torch.tensor({1, 1}, {dtype = torch.float64})
  local matrix = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float64})
  local vector = torch.tensor({1, 1}, {dtype = torch.float64})
  assert_eq(torch.addmv(input, matrix, vector, 2, 3):totable(), {11, 23})
  assert_eq(torch.addmv(input, matrix, vector):totable(), {4, 8})
end)

test("addbmm sums a batch of matrix products", function()
  local input = torch.ones(2, 2, {dtype = torch.float64})
  local batch1 = torch.tensor({{{1, 2}, {3, 4}}}, {dtype = torch.float64})
  local batch2 = torch.tensor({{{1, 0}, {0, 1}}}, {dtype = torch.float64})
  assert_eq(torch.addbmm(input, batch1, batch2, 1, 2):totable(),
    {{3, 5}, {7, 9}})
end)

test("addr adds an outer product", function()
  local input = torch.zeros(2, 2, {dtype = torch.float64})
  local first = torch.tensor({1, 2}, {dtype = torch.float64})
  local second = torch.tensor({3, 4}, {dtype = torch.float64})
  assert_eq(torch.addr(input, first, second):totable(), {{3, 4}, {6, 8}})
  assert_eq(torch.addr(torch.ones(2, 2, {dtype = torch.float64}),
    first, second, 2, 0.5):totable(), {{3.5, 4}, {5, 6}})
end)

test("bilinear evaluates the bilinear form with bias", function()
  local first = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local second = torch.tensor({{0, 1}}, {dtype = torch.float64})
  local weight = torch.tensor({{{1, 2}, {3, 4}}}, {dtype = torch.float64})
  local bias = torch.tensor({3}, {dtype = torch.float64})
  assert_eq(torch.bilinear(first, second, weight, bias):totable(), {{5}})
  assert_eq(torch.bilinear(first, second, weight):totable(), {{2}})
end)

test("BLAS helpers remain differentiable", function()
  local first = torch.tensor({1, 2}, {dtype = torch.float64,
    requires_grad = true})
  local second = torch.tensor({3, 4}, {dtype = torch.float64})
  torch.inner(first, second):backward()
  assert_shape(first:grad(), {2})

  local input = torch.zeros(2, 2, {dtype = torch.float64,
    requires_grad = true})
  torch.addr(input, second, second):sum():backward()
  assert_shape(input:grad(), {2, 2})
end)

test("BLAS helpers validate shapes and tensors", function()
  local vector = torch.zeros(2)
  assert_error(function() torch.inner(vector, torch.zeros(3)) end,
    "matching last")
  assert_error(function() torch.inner(1, vector) end, "two tensors")
  assert_error(function()
    torch.bilinear(vector, vector, torch.zeros(2, 2))
  end, "3-D weight")
  assert_error(function()
    torch.bilinear(torch.zeros(1, 2), torch.zeros(1, 2),
      torch.zeros(1, 2, 2), torch.zeros(2))
  end, "bias")
end)
