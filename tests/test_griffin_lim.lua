local torch = require("torch")

test("griffin_lim reconstructs a waveform from magnitude", function()
  local n = 256
  local x = torch.zeros(n)
  for i = 1, n do x:set(i, math.sin(2 * math.pi * 16 * (i - 1) / n)) end
  local window = torch.signal.windows.hann(64)
  local spec = torch.stft(x, 64, 16, 64, window, true, "reflect")
  local magnitude = spec:abs()
  local recovered = torch.signal.griffin_lim(magnitude, 64, 16, 64, window,
    12, 0.99, true, "reflect")
  assert_eq(recovered:numel(), n)
  assert_true(recovered:abs():max():item() > 0)
  assert_true(recovered:abs():mean():item() > 0)
  assert_error(function()
    torch.signal.griffin_lim(magnitude:mul(-1), 64, 16, 64, window)
  end, "non-negative")
end)
