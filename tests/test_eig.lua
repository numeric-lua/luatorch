local torch = require("torch")

test("eig returns real/imag pairs for a diagonal matrix", function()
  local values, vectors = torch.linalg.eig(
    torch.tensor({ { 2.0, 0.0 }, { 0.0, 3.0 } }, { dtype = torch.float64 }))
  assert_eq(values:sizes(), { 2, 2 })
  assert_eq(vectors:sizes(), { 2, 2, 2 })
  local seen = {}
  for i = 1, 2 do
    assert_near(values:get(i, 2), 0)
    seen[math.floor(values:get(i, 1) + 0.5)] = true
  end
  assert_true(seen[2] and seen[3])
end)

test("eig handles a rotation with complex eigenvalues", function()
  local values = torch.linalg.eigvals(
    torch.tensor({ { 0.0, -1.0 }, { 1.0, 0.0 } }, { dtype = torch.float64 }))
  assert_eq(values:sizes(), { 2, 2 })
  local reals, imags = {}, {}
  for i = 1, 2 do
    reals[i] = values:get(i, 1)
    imags[i] = values:get(i, 2)
  end
  assert_near(reals[1], 0); assert_near(reals[2], 0)
  assert_true(math.abs(imags[1] + imags[2]) < 1e-6)
  assert_true(math.abs(math.abs(imags[1]) - 1) < 1e-6)
end)

test("eig reconstructs A v = lambda v", function()
  torch.manual_seed(21)
  local a = torch.randn(3, 3, { dtype = torch.float64 })
  local values, vectors = torch.linalg.eig(a)
  for i = 1, 3 do
    local lambda = torch.tensor({ values:get(i, 1), values:get(i, 2) },
      { dtype = torch.float64 })
    local v = vectors:select(2, i) -- (n, 2)
    local av = a:mm(v:select(2, 1):unsqueeze(2)):squeeze(2)
    local avi = a:mm(v:select(2, 2):unsqueeze(2)):squeeze(2)
    for row = 1, 3 do
      local real = lambda[1]:item() * v:get(row, 1) -
        lambda[2]:item() * v:get(row, 2)
      local imag = lambda[1]:item() * v:get(row, 2) +
        lambda[2]:item() * v:get(row, 1)
      assert_true(math.abs(av:get(row) - real) < 1e-6)
      assert_true(math.abs(avi:get(row) - imag) < 1e-6)
    end
  end
end)

test("eig validates its input", function()
  assert_error(function()
    torch.linalg.eig(torch.randn(4))
  end, "square")
  assert_error(function()
    torch.linalg.eig(torch.tensor({ { 1, 2 }, { 3, 4 } }, { dtype = torch.int64 }))
  end, "floating")
  assert_error(function()
    torch.linalg.eigvals("x")
  end, "tensor")
end)
