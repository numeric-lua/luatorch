local torch = require("torch")

local function pair(out, index)
  return out:get(index, 1), out:get(index, 2)
end

test("rfft of an impulse is all real ones", function()
  local out = torch.fft.rfft(torch.tensor({ 1.0, 0.0, 0.0, 0.0 }))
  assert_eq(out:sizes(), { 3, 2 })
  assert_near(out:get(1, 1), 1)
  assert_near(out:get(2, 1), 1)
  assert_near(out:get(3, 1), 1)
  assert_near(out:get(1, 2), 0)
end)

test("fft matches the hand-computed DFT", function()
  local out = torch.fft.fft(torch.tensor({ 1.0, 2.0, 3.0, 4.0 }))
  local r1, i1 = pair(out, 1)
  local r2, i2 = pair(out, 2)
  local r3, i3 = pair(out, 3)
  local r4, i4 = pair(out, 4)
  assert_near(r1, 10); assert_near(i1, 0)
  assert_near(r2, -2); assert_near(i2, 2)
  assert_near(r3, -2); assert_near(i3, 0)
  assert_near(r4, -2); assert_near(i4, -2)
end)

test("irfft(rfft(x)) and ifft(fft(x)) round-trip", function()
  local x = torch.tensor({ 1.0, 2.0, 3.0, 4.0 })
  local back = torch.fft.irfft(torch.fft.rfft(x))
  assert_eq(back:sizes(), { 4 })
  for i = 1, 4 do assert_near(back:get(i), x:get(i)) end
  local full = torch.fft.ifft(torch.fft.fft(x))
  assert_eq(full:sizes(), { 4, 2 })
  for i = 1, 4 do
    assert_near(full:get(i, 1), x:get(i))
    assert_near(full:get(i, 2), 0)
  end
end)

test("fft frequencies and validation", function()
  local f = torch.fft.fftfreq(4, 1)
  assert_eq(f:sizes(), { 4 })
  assert_near(f:get(1), 0); assert_near(f:get(2), 0.25)
  assert_near(f:get(3), -0.5); assert_near(f:get(4), -0.25)
  local rf = torch.fft.rfftfreq(4, 1)
  assert_eq(rf:sizes(), { 3 })
  assert_near(rf:get(3), 0.5)
  assert_error(function() torch.fft.rfft(torch.tensor({ 1, 2 }, { dtype = torch.int64 })) end,
    "floating")
  assert_error(function() torch.fft.fft(torch.randn(4), 0) end, "positive")
  assert_error(function() torch.fft.fft(torch.randn(4), nil, nil, "bad") end,
    "norm")
  assert_error(function() torch.fft.ifft(torch.randn(4)) end, "real/imag")
end)

test("rfft participates in autograd through the real view", function()
  local x = torch.randn(4):requires_grad_()
  local y = torch.fft.rfft(x)
  y:sum():backward()
  assert_true(x:has_grad())
  assert_eq(x:grad():sizes(), { 4 })
end)

test("complex FFT round-trips through the complex dtype", function()
  local x = torch.complex(torch.tensor({ 1.0, 2.0, 3.0, 4.0 }),
    torch.tensor({ 0.0, 0.0, 0.0, 0.0 }))
  local spectrum = torch.fft.fft(x)
  assert_true(spectrum:is_complex())
  assert_eq(spectrum:dtype(), "complex64")
  local back = torch.fft.ifft(spectrum)
  assert_true(back:is_complex())
  for i = 1, 4 do
    assert_near(back:real():get(i), x:real():get(i))
    assert_near(back:imag():get(i), 0)
  end
  local half = torch.fft.rfft(x:real())
  local half_complex = torch.complex(half:select(2, 1), half:select(2, 2))
  local real_back = torch.fft.irfft(half_complex)
  assert_eq(real_back:sizes(), { 4 })
  for i = 1, 4 do assert_near(real_back:get(i), x:real():get(i)) end
  assert_error(function() torch.fft.rfft(x) end, "real Tensor")
end)
