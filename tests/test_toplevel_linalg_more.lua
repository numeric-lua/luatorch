-- Top-level eigvalsh/vdot/cond/multi_dot/tensorsolve aliases.

local torch = require("torch")

test("torch.eigvalsh returns symmetric eigenvalues", function()
  local input = torch.tensor({{2, 0}, {0, 3}}, { dtype = torch.float64 })
  assert_true(torch.eigvalsh(input):allclose(
    torch.tensor({2, 3}, { dtype = torch.float64 })))
end)

test("torch.vdot computes the dot product", function()
  local a = torch.tensor({1, 2}, { dtype = torch.float64 })
  local b = torch.tensor({3, 4}, { dtype = torch.float64 })
  assert_near(torch.vdot(a, b):item(), 11, 1e-12)
end)

test("torch.cond computes condition numbers", function()
  local input = torch.tensor({{2, 0}, {0, 3}}, { dtype = torch.float64 })
  assert_near(torch.cond(input), 1.5, 1e-9)
end)

test("torch.multi_dot multiplies a matrix list", function()
  local a = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  local identity = torch.eye(2, 2, { dtype = torch.float64 })
  assert_true(torch.multi_dot({ a, identity }):allclose(a))
end)

test("torch.tensorsolve solves a tensor system", function()
  local a = torch.tensor({{2, 0}, {0, 3}}, { dtype = torch.float64 })
  local b = torch.tensor({2, 3}, { dtype = torch.float64 })
  assert_true(torch.tensorsolve(a, b):allclose(
    torch.tensor({1, 1}, { dtype = torch.float64 })))
end)

test("aliases preserve dtypes", function()
  local a = torch.tensor({1, 2}, { dtype = torch.float64 })
  assert_eq(torch.vdot(a, a):dtype(), "float64")
  local matrix = torch.eye(2, 2, { dtype = torch.float64 })
  assert_eq(torch.eigvalsh(matrix):dtype(), "float64")
end)

test("aliases validate inputs", function()
  assert_error(function() torch.vdot(1, 2) end, "tensors")
  assert_error(function() torch.eigvalsh(torch.ones(2)) end, "matrix")
end)
