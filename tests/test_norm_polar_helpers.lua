-- matrix_norm/vector_norm top-level/methods and linalg.polar.

local torch = require("torch")

test("torch.vector_norm computes vector norms", function()
  local input = torch.tensor({3, 4}, { dtype = torch.float64 })
  assert_near(torch.vector_norm(input):item(), 5, 1e-9)
  assert_near(torch.vector_norm(input, 1):item(), 7, 1e-9)
end)

test("Tensor:vector_norm delegates", function()
  local input = torch.tensor({3, 4}, { dtype = torch.float64 })
  assert_near(input:vector_norm():item(), 5, 1e-9)
end)

test("torch.matrix_norm computes matrix norms", function()
  local input = torch.tensor({{3, 0}, {0, 4}}, { dtype = torch.float64 })
  assert_near(torch.matrix_norm(input), 5, 1e-9)
  assert_near(torch.matrix_norm(input, 1), 4, 1e-9)
end)

test("Tensor:matrix_norm delegates", function()
  local input = torch.tensor({{3, 0}, {0, 4}}, { dtype = torch.float64 })
  assert_near(input:matrix_norm(), 5, 1e-9)
end)

test("torch.linalg.polar reconstructs the matrix", function()
  local input = torch.tensor({{2, 0}, {0, 5}}, { dtype = torch.float64 })
  local unitary, positive = torch.linalg.polar(input)
  assert_shape(unitary, {2, 2})
  assert_shape(positive, {2, 2})
  assert_true(unitary:mm(positive):allclose(input, 1e-8, 1e-8))
  assert_true(unitary:t():mm(unitary):allclose(
    torch.eye(2, 2, { dtype = torch.float64 }), 1e-8, 1e-8))
end)

test("norm helpers preserve dtypes", function()
  local input = torch.tensor({3, 4}, { dtype = torch.float64 })
  assert_eq(torch.vector_norm(input):dtype(), "float64")
  local matrix = torch.tensor({{2, 0}, {0, 3}}, { dtype = torch.float64 })
  local unitary, positive = torch.linalg.polar(matrix)
  assert_eq(unitary:dtype(), "float64")
  assert_eq(positive:dtype(), "float64")
end)

test("polar validates square matrices", function()
  assert_error(function()
    torch.linalg.polar(torch.ones(2, 3, { dtype = torch.float64 }))
  end, "square")
end)
