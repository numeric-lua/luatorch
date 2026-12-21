-- Tensor signal methods and torch.tensorinv.

local torch = require("torch")

test("Tensor:spectrogram", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  local spectrum = input:spectrogram(4)
  assert_shape(spectrum, {3, 9})
end)

test("Tensor:mel_spectrogram", function()
  local input = torch.ones(8)
  local mel = input:mel_spectrogram(4, 4)
  assert_shape(mel, {4, 9})
end)

test("Tensor:resample", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  assert_shape(input:resample(4), {4})
end)

test("Tensor:griffin_lim", function()
  local input = torch.ones(8)
  local magnitude = input:spectrogram(4)
  assert_shape(magnitude:griffin_lim(4, 1), {8})
end)

test("torch.tensorinv inverts a reshaped tensor", function()
  local input = torch.tensor({{2, 0}, {0, 4}}, { dtype = torch.float64 })
  local inverse = torch.tensorinv(input, 1)
  assert_shape(inverse, {2, 2})
  assert_true(input:mm(inverse):allclose(
    torch.eye(2, 2, { dtype = torch.float64 }), 1e-9, 1e-9))
end)

test("signal methods preserve expected dtypes", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  assert_eq(input:spectrogram(4):dtype(), "float64")
  assert_eq(input:resample(4):dtype(), "float64")
end)

test("signal/tensorinv methods validate inputs", function()
  local input = torch.ones(8, { dtype = torch.float64 })
  assert_error(function() input:resample(4, 3) end, "dimension")
  assert_error(function() torch.tensorinv(torch.ones(2, 2), 2) end,
    "prod")
end)
