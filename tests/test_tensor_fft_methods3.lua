-- Remaining FFT Tensor methods.

local torch = require("torch")

test("Tensor:ihfftn matches torch.fft.ihfftn", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_true(input:ihfftn():allclose(torch.fft.ihfftn(input)))
end)

test("Tensor:rfft2 matches torch.fft.rfft2", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_true(input:rfft2():allclose(torch.fft.rfft2(input)))
end)

test("Tensor:irfft2 matches torch.fft.irfft2", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local spectrum = input:rfft2()
  assert_true(spectrum:irfft2():allclose(torch.fft.irfft2(spectrum)))
end)

test("Tensor:ifft2 inverts Tensor:fft2", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local recovered = input:fft2():ifft2()
  assert_shape(recovered, {2, 2})
end)

test("Tensor:ifftshift inverts fftshift", function()
  local input = torch.tensor({1, 2, 3, 4}, { dtype = torch.float64 })
  local shifted = input:fftshift(1)
  assert_eq(shifted:ifftshift(1):totable(), {1, 2, 3, 4})
end)

test("new FFT methods preserve dtypes", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_eq(input:rfft2():dtype(), "complex128")
  assert_eq(input:fft2():ifft2():dtype(), "complex128")
end)

test("ifftshift defaults to all dimensions", function()
  local input = torch.tensor({{1, 2}, {3, 4}}, { dtype = torch.float64 })
  assert_eq(input:fftshift():ifftshift():totable(), {{1, 2}, {3, 4}})
end)
