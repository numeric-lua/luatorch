-- Tensor distance and similarity methods.

local torch = require("torch")

local a = torch.tensor({{1, 0}, {0, 1}}, { dtype = torch.float64 })

test("Tensor:dist computes p-norm distance", function()
  local first = torch.tensor({1, 0}, { dtype = torch.float64 })
  local second = torch.tensor({4, 4}, { dtype = torch.float64 })
  assert_near(first:dist(second):item(), 5, 1e-9)
  assert_near(first:dist(second, 1):item(), 7, 1e-9)
  assert_near(first:dist(first):item(), 0, 1e-9)
end)

test("Tensor:cdist computes pairwise matrix", function()
  local output = a:cdist(a)
  assert_shape(output, {2, 2})
  assert_near(output:get(1, 1), 0, 1e-9)
  assert_near(output:get(1, 2), math.sqrt(2), 1e-9)
end)

test("Tensor:pdist computes condensed distances", function()
  local output = a:pdist()
  assert_shape(output, {2, 2})
  assert_near(output:get(1, 2), math.sqrt(2), 1e-9)
end)

test("Tensor:pairwise_distance", function()
  local first = torch.tensor({1, 2}, { dtype = torch.float64 })
  local second = torch.tensor({4, 6}, { dtype = torch.float64 })
  assert_near(first:pairwise_distance(second):item(), 5, 1e-5)
end)

test("Tensor:cosine_similarity", function()
  local first = torch.tensor({1, 0}, { dtype = torch.float64 })
  local second = torch.tensor({1, 1}, { dtype = torch.float64 })
  assert_near(first:cosine_similarity(second, 1):item(), math.sqrt(0.5),
    1e-9)
  local perpendicular = torch.tensor({0, 1}, { dtype = torch.float64 })
  assert_near(first:cosine_similarity(perpendicular, 1):item(), 0, 1e-9)
end)

test("distance methods preserve dtypes", function()
  assert_eq(a:cdist(a):dtype(), "float64")
  assert_eq(a:pdist():dtype(), "float64")
  assert_eq(a:cosine_similarity(a, 2):dtype(), "float64")
end)

test("distance methods validate tensor arguments", function()
  local first = torch.tensor({1, 2})
  assert_error(function() first:dist(1) end, "tensor")
  assert_error(function() first:cdist(1) end, "tensor")
  assert_error(function() first:pairwise_distance(1) end, "tensor")
  assert_error(function() first:cosine_similarity(1) end, "tensor")
end)
