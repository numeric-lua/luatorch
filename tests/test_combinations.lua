local torch = require("torch")

test("combinations enumerates pairs in lexicographic order", function()
  local input = torch.tensor({10, 20, 30, 40})
  local result = torch.combinations(input, 2)
  assert_eq(result:shape(), {6, 2})
  assert_eq(result:totable(), {
    {10, 20}, {10, 30}, {10, 40},
    {20, 30}, {20, 40}, {30, 40},
  })
end)

test("combinations defaults to r = 2 and keeps the dtype", function()
  local input = torch.tensor({1.5, 2.5, 3.5}, {dtype = torch.float64})
  local result = torch.combinations(input)
  assert_eq(result:shape(), {3, 2})
  assert_eq(result:dtype(), "float64")
  assert_eq(result:totable(), {{1.5, 2.5}, {1.5, 3.5}, {2.5, 3.5}})
end)

test("combinations with r equal to the length returns one row", function()
  local result = torch.combinations(torch.tensor({7, 8, 9}), 3)
  assert_eq(result:shape(), {1, 3})
  assert_eq(result:totable(), {{7, 8, 9}})
end)

test("combinations support replacement", function()
  local result = torch.combinations(torch.tensor({1, 2}), 2, true)
  assert_eq(result:shape(), {3, 2})
  assert_eq(result:totable(), {{1, 1}, {1, 2}, {2, 2}})
end)

test("combinations are differentiable through indexing", function()
  local input = torch.tensor({1, 2, 3}, {dtype = torch.float64,
    requires_grad = true})
  local result = torch.combinations(input, 2)
  result:sum():backward()
  -- Every element appears in n - 1 pairs.
  assert_near(input:grad():totable(), {2, 2, 2}, 1e-12)
end)

test("combinations reject invalid shapes and r", function()
  assert_error(function()
    torch.combinations(torch.tensor({{1, 2}, {3, 4}}), 2)
  end, "1-D")
  assert_error(function()
    torch.combinations(torch.tensor({1, 2}), 0)
  end, "positive integer")
  assert_error(function()
    torch.combinations(torch.tensor({1, 2}), 3)
  end, "r <= input length")
  assert_error(function()
    torch.combinations(torch.tensor({1, 2}), 2, "yes")
  end, "boolean")
  assert_error(function()
    torch.combinations(42, 2)
  end, "tensor")
end)
