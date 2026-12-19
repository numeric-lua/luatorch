-- Hermitian FFT Tensor methods.

local torch = require("torch")

test("Tensor:hfft matches torch.fft.hfft", function()
  local spectrum = torch.ones(4, { dtype = torch.float64 }):fft()
  assert_true(spectrum:hfft():allclose(torch.fft.hfft(spectrum)))
end)

test("Tensor:ihfft matches torch.fft.ihfft", function()
  local input = torch.ones(4, { dtype = torch.float64 })
  assert_true(input:ihfft():allclose(torch.fft.ihfft(input)))
end)

test("Tensor:hfft2 matches torch.fft.hfft2", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local spectrum = input:fft2()
  assert_true(spectrum:hfft2():allclose(torch.fft.hfft2(spectrum)))
end)

test("Tensor:ihfft2 matches torch.fft.ihfft2", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  assert_true(input:ihfft2():allclose(torch.fft.ihfft2(input)))
end)

test("Tensor:hfftn matches torch.fft.hfftn", function()
  local input = torch.ones(2, 2, { dtype = torch.float64 })
  local spectrum = input:fftn()
  assert_true(spectrum:hfftn():allclose(torch.fft.hfftn(spectrum)))
end)

test("hermitian methods preserve dtypes", function()
  local input = torch.ones(4, { dtype = torch.float64 })
  assert_eq(input:ihfft():dtype(), "float64")
  local spectrum = input:fft()
  assert_eq(spectrum:hfft():dtype(), "float64")
end)

test("hermitian methods validate inputs", function()
  local scalar = torch.tensor(1)
  assert_error(function() scalar:fftn() end, "dims")
end)
