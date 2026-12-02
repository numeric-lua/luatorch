-- Distance and similarity helpers: cosine_similarity, pairwise_distance,
-- pdist, cdist, and their nn modules.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("cosine_similarity reduces along the requested dimension", function()
  local first = torch.tensor({{1, 0}, {0, 1}}, {dtype = torch.float64})
  local second = torch.tensor({{1, 0}, {1, 0}}, {dtype = torch.float64})
  assert_true(torch.cosine_similarity(first, second, 2):allclose(
    torch.tensor({1, 0}, {dtype = torch.float64}), 1e-12, 1e-12))
  assert_true(nn.CosineSimilarity(2)(first, second):allclose(
    torch.tensor({1, 0}, {dtype = torch.float64}), 1e-12, 1e-12))
end)

test("pairwise_distance supports p and keepdim", function()
  local first = torch.tensor({{0, 0}, {3, 4}}, {dtype = torch.float64})
  local second = torch.tensor({{0, 0}, {0, 0}}, {dtype = torch.float64})
  local l2 = torch.pairwise_distance(first, second)
  assert_near(l2:get(1), math.sqrt(2) * 1e-6, 1e-12)
  assert_near(l2:get(2), 5, 1e-5)
  local l1 = torch.pairwise_distance(first, second, 1)
  assert_near(l1:get(2), 7, 1e-5)
  assert_shape(torch.pairwise_distance(first, second, 2, 1e-6, true),
    {2, 1})
  assert_near(nn.PairwiseDistance()(first, second):get(2), 5, 1e-5)
end)

test("pdist builds the pairwise distance matrix", function()
  local points = torch.tensor({{0, 0}, {3, 4}, {6, 8}},
    {dtype = torch.float64})
  assert_eq(torch.pdist(points):totable(), {
    {0, 5, 10},
    {5, 0, 5},
    {10, 5, 0},
  })
  assert_eq(torch.pdist(points, 1):totable(), {
    {0, 7, 14},
    {7, 0, 7},
    {14, 7, 0},
  })
end)

test("cdist supports unbatched and batched inputs", function()
  local first = torch.tensor({{0, 0}, {3, 4}}, {dtype = torch.float64})
  local second = torch.tensor({{0, 0}, {6, 8}}, {dtype = torch.float64})
  assert_eq(torch.cdist(first, second):totable(), {{0, 10}, {5, 5}})
  assert_eq(torch.cdist(first, second, 1):totable(), {{0, 14}, {7, 7}})

  local batched_first = torch.tensor({{{0, 0}, {3, 4}}, {{1, 1}, {2, 2}}},
    {dtype = torch.float64})
  local batched_second = torch.tensor({{{0, 0}}, {{1, 1}}},
    {dtype = torch.float64})
  assert_shape(torch.cdist(batched_first, batched_second), {2, 2, 1})
end)

test("functional distance wrappers delegate correctly", function()
  local first = torch.tensor({{1, 0}}, {dtype = torch.float64})
  local second = torch.tensor({{0, 1}}, {dtype = torch.float64})
  assert_near(F.cosine_similarity(first, second, 2):get(1), 0, 1e-12)
  assert_near(F.pairwise_distance(first, second):get(1), math.sqrt(2), 1e-5)
  assert_eq(F.pdist(torch.tensor({{0}, {1}}, {dtype = torch.float64}))
    :totable(), {{0, 1}, {1, 0}})
  -- ATen's sqrt and the C library's may differ by one ulp; compare loosely.
  assert_near(F.cdist(first, second):totable(), {{math.sqrt(2)}}, 1e-12)
end)

test("distance helpers remain differentiable", function()
  local first = torch.tensor({{1, 0}, {0, 1}}, {dtype = torch.float64,
    requires_grad = true})
  local second = torch.tensor({{1, 0}, {1, 0}}, {dtype = torch.float64})
  torch.cosine_similarity(first, second, 2):sum():backward()
  assert_shape(first:grad(), {2, 2})

  local points = torch.tensor({{0, 0}, {3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.pdist(points):sum():backward()
  assert_shape(points:grad(), {2, 2})
end)

test("distance helpers validate dimensions and arguments", function()
  local matrix = torch.zeros(2, 2)
  assert_error(function() torch.pdist(torch.zeros(2, 2, 2)) end, "2-D")
  assert_error(function() torch.cdist(matrix, torch.zeros(2, 3)) end,
    "matching feature")
  assert_error(function() torch.pairwise_distance(matrix, matrix, 0) end,
    "positive")
  assert_error(function() torch.cosine_similarity(1, matrix) end,
    "two tensors")
end)
