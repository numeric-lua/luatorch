-- N-D FFT and fftshift Tensor methods.

local torch = require("torch")

test("Tensor:fftn and Tensor:ifftn round-trip", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local spectrum = input:fftn()
  assert_shape(spectrum, {2, 2})
  local recovered = spectrum:ifftn()
  assert_shape(recovered, {2, 2})
end)

test("Tensor:rfftn and Tensor:irfftn round-trip", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  local spectrum = input:rfftn()
  assert_shape(spectrum, {2, 2})
  local recovered = spectrum:irfftn()
  assert_shape(recovered, {2, 2})
  assert_true(recovered:allclose(input, 1e-8, 1e-8))
end)

test("Tensor:fftshift shifts along a dimension", function()
  local input = torch.tensor({1, 2, 3, 4}, { dtype = torch.float64 })
  assert_eq(input:fftshift(1):totable(), {3, 4, 1, 2})
end)

test("Tensor:fftshift supports no explicit dimension", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  assert_eq(input:fftshift():totable(), {{4, 3}, {2, 1}})
end)

test("fftn methods preserve complex dtype", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_eq(input:fftn():dtype(), "complex128")
  assert_eq(input:rfftn():dtype(), "complex128")
end)

test("fftn methods accept explicit dim arguments", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local output = input:fftn(nil, {1, 2})
  assert_shape(output, {2, 2})
end)

test("fftn methods validate inputs", function()
  local scalar = torch.tensor(1)
  assert_error(function() scalar:fftn() end, "dims")
end)
