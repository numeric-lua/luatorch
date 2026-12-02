-- Statistics helpers: var_mean, std_mean, remainder, cov, corrcoef.

local torch = require("torch")

test("var_mean and std_mean return paired reductions", function()
  local x = torch.tensor({{1, 2, 3, 4}, {4, 3, 2, 1}},
    {dtype = torch.float64})
  local variance, mean = x:var_mean(2)
  assert_near(variance:get(1), 5 / 3, 1e-12)
  assert_near(mean:get(1), 2.5, 1e-12)
  local deviation, average = x:std_mean(2, true)
  assert_near(deviation:get(1), math.sqrt(5 / 3), 1e-12)
  assert_near(average:get(2), 2.5, 1e-12)
  local kept_variance = x:var_mean(2, true, true)
  assert_shape(kept_variance, {2, 1})
end)

test("remainder follows the divisor sign", function()
  local values = torch.tensor({-5, -4, 4, 5}, {dtype = torch.float64})
  assert_eq(torch.remainder(values, 3):totable(), {1, 2, 1, 2})
  assert_eq(torch.remainder(values, -3):totable(), {-2, -1, -2, -1})
  local divisor = torch.tensor({2, 2, 3, 3}, {dtype = torch.float64})
  assert_eq(values:remainder(divisor):totable(), {1, 0, 1, 2})
end)

test("cov returns the sample covariance matrix", function()
  local x = torch.tensor({{1, 2, 3, 4}, {4, 3, 2, 1}},
    {dtype = torch.float64})
  local covariance = torch.cov(x)
  assert_near(covariance:get(1, 1), 5 / 3, 1e-12)
  assert_near(covariance:get(1, 2), -5 / 3, 1e-12)
  local biased = torch.cov(x, 0)
  assert_near(biased:get(1, 1), 1.25, 1e-12)
end)

test("corrcoef normalizes the covariance matrix", function()
  local x = torch.tensor({{1, 2, 3, 4}, {4, 3, 2, 1}},
    {dtype = torch.float64})
  assert_true(torch.corrcoef(x):allclose(
    torch.tensor({{1, -1}, {-1, 1}}, {dtype = torch.float64}), 1e-12, 1e-12))
  local independent = torch.tensor({{1, 2, 3}, {1, 1, 1}},
    {dtype = torch.float64})
  assert_true(torch.corrcoef(independent):get(1, 2) ~= 
    torch.corrcoef(independent):get(1, 2))
end)

test("statistics helpers remain differentiable", function()
  local x = torch.tensor({{1, 2, 3}, {4, 5, 6}},
    {dtype = torch.float64, requires_grad = true})
  x:var_mean(2):sum():backward()
  assert_shape(x:grad(), {2, 3})

  local y = torch.tensor({{1, 2, 3, 4}}, {dtype = torch.float64,
    requires_grad = true})
  torch.cov(y):sum():backward()
  assert_shape(y:grad(), {1, 4})
end)

test("statistics helpers preserve dtype and aliases", function()
  local x = torch.tensor({{1, 2}, {3, 4}}, {dtype = torch.float32})
  local variance, mean = torch.var_mean(x, 2)
  assert_eq(variance:dtype(), "float32")
  assert_eq(mean:dtype(), "float32")
  assert_eq(torch.std_mean(x, 2):dtype(), "float32")
  assert_true(tostring(torch.cov(x)):find("tensor", 1, true) ~= nil)
end)

test("statistics helpers validate dimensions and arguments", function()
  assert_error(function() torch.cov(torch.zeros(3)) end, "2-D")
  assert_error(function() torch.cov(torch.zeros(2, 2), 2) end, "correction")
  assert_error(function() torch.corrcoef(1) end, "expects a tensor")
  assert_error(function() torch.remainder(1, 2) end, "tensor")
end)
