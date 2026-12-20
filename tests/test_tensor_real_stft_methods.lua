-- isreal, logical_not_, and stft/istft Tensor methods.

local torch = require("torch")

test("torch.isreal for real and complex tensors", function()
  assert_eq(torch.isreal(torch.tensor({1, 2})), true)
  local real_complex = torch.complex(torch.tensor({1, 2}),
    torch.tensor({0, 0}))
  assert_eq(torch.isreal(real_complex), true)
  local imag_complex = torch.complex(torch.tensor({1, 2}),
    torch.tensor({0, 1}))
  assert_eq(torch.isreal(imag_complex), false)
end)

test("Tensor:isreal delegates", function()
  assert_eq(torch.ones(2):isreal(), true)
  assert_eq(torch.complex(torch.ones(2), torch.ones(2)):isreal(), false)
end)

test("Tensor:logical_not_ negates in place", function()
  local input = torch.tensor({0, 1, 2})
  local result = input:logical_not_()
  assert_true(result == input)
  assert_eq(input:totable(), {1, 0, 0})
end)

test("Tensor:stft produces a complex spectrogram", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  local spectrum = input:stft(4)
  assert_shape(spectrum, {3, 9})
  assert_eq(spectrum:dtype(), "complex128")
end)

test("Tensor:istft inverts Tensor:stft", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  local recovered = input:stft(4):istft(4)
  assert_shape(recovered, {8})
  assert_true(recovered:allclose(input, 1e-6, 1e-6))
end)

test("stft methods preserve dtypes", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  assert_eq(input:stft(4):istft(4):dtype(), "float32")
end)

test("new methods validate inputs", function()
  assert_error(function() torch.isreal(1) end, "tensor")
  assert_error(function()
    torch.ones(2):istft(4)
  end, "complex")
end)
