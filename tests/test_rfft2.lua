local torch = require("torch")

test("rfft2 produces the half-spectrum and irfft2 inverts it", function()
  local x = torch.tensor({ { 1.0, 2.0, 3.0, 4.0 },
    { 5.0, 6.0, 7.0, 8.0 }, { 9.0, 10.0, 11.0, 12.0 } })
  local half = torch.fft.rfft2(x)
  assert_true(half:is_complex())
  assert_eq(half:sizes(), { 3, 3 })
  local back = torch.fft.irfft2(half)
  assert_eq(back:sizes(), x:sizes())
  assert_true(back:allclose(x, 1e-5))
  local odd = torch.fft.irfft2(torch.fft.rfft2(x), { 3, 4 })
  assert_true(odd:allclose(x, 1e-5))
end)

test("rfft2/irfft2 validate complex/real inputs and dimensions", function()
  local x = torch.tensor({ { 1.0, 2.0 }, { 3.0, 4.0 } })
  assert_error(function() torch.fft.rfft2(torch.complex(x, x)) end, "real")
  assert_error(function() torch.fft.irfft2(x) end, "complex")
  assert_error(function() torch.fft.irfft2(torch.fft.rfft2(x), nil, { 1 }) end,
    "two dimensions")
end)
