-- Functional: softmax2d, normalize, one_hot, embedding, embedding_bag.

local torch = require("torch")
local F = require("torch.nn.functional")

test("softmax2d normalizes channels", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}, {{1, 2}, {3, 4}}}},
    {dtype = torch.float64})
  local output = F.softmax2d(input)
  assert_shape(output, {1, 2, 2, 2})
  for i = 1, 2 do
    for j = 1, 2 do
      assert_near(output:get(1, 1, i, j) + output:get(1, 2, i, j), 1,
        1e-12)
    end
  end
end)

test("normalize divides by the dimension norm", function()
  local input = torch.tensor({{3, 4}}, {dtype = torch.float64})
  local output = F.normalize(input, 2, 2)
  assert_near(output:get(1, 1), 0.6, 1e-12)
  assert_near(output:get(1, 2), 0.8, 1e-12)
  assert_near(output:norm(2, 2):item(), 1, 1e-12)
end)

test("one_hot builds int64 labels", function()
  local labels = torch.tensor({{1, 3}, {2, 1}}, {dtype = torch.int64})
  local output = F.one_hot(labels, 3)
  assert_shape(output, {2, 2, 3})
  assert_eq(output:dtype(), "int64")
  assert_eq(output:get(1, 1, 1), 1)
  assert_eq(output:get(1, 2, 3), 1)
  assert_eq(output:get(2, 1, 2), 1)
  assert_eq(output:sum():item(), 4)
end)

test("embedding selects rows", function()
  local weight = torch.tensor({{1, 2}, {3, 4}, {5, 6}},
    {dtype = torch.float64})
  local output = F.embedding(torch.tensor({1, 3}, {dtype = torch.int64}),
    weight)
  assert_eq(output:totable(), {{1, 2}, {5, 6}})
end)

test("embedding supports padding and max_norm", function()
  local weight = torch.tensor({{3, 4}, {5, 6}}, {dtype = torch.float64})
  local padded = F.embedding(torch.tensor({1, 2}, {dtype = torch.int64}),
    weight, 2)
  assert_eq(padded:get(2, 1), 0)
  assert_eq(padded:get(2, 2), 0)
  local normalized = F.embedding(torch.tensor({2}, {dtype = torch.int64}),
    weight, nil, 1)
  assert_near(normalized:norm(2, 2):item(), 1, 1e-12)
end)

test("embedding_bag supports sum and mean modes", function()
  local weight = torch.tensor({{1, 2}, {3, 4}, {5, 6}},
    {dtype = torch.float64})
  local input = torch.tensor({1, 2, 3}, {dtype = torch.int64})
  local offsets = torch.tensor({1, 3}, {dtype = torch.int64})
  local sum = F.embedding_bag(input, weight, offsets, nil, nil, nil, "sum")
  assert_eq(sum:totable(), {{4, 6}, {5, 6}})
  local mean = F.embedding_bag(input, weight, offsets, nil, nil, nil, "mean")
  assert_eq(mean:totable(), {{2, 3}, {5, 6}})
  local maximum = F.embedding_bag(input, weight, offsets, nil, nil, nil,
    "max")
  assert_eq(maximum:totable(), {{3, 4}, {5, 6}})
end)

test("new functional helpers validate their inputs", function()
  assert_error(function() F.softmax2d(torch.zeros(2)) end, "3-D")
  assert_error(function() F.one_hot(torch.tensor({0}), 3) end, "out of range")
  local weight = torch.zeros(2, 3)
  assert_error(function() F.embedding(torch.tensor({3}), weight) end,
    "out of range")
  assert_error(function()
    F.embedding_bag(torch.tensor({1}), weight, nil, nil, nil, nil, "bad")
  end, "mode")
end)
