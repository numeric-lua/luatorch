local torch = require("torch")

test("spectrogram power modes and shapes", function()
  local x = torch.randn(256)
  local window = torch.signal.windows.hann(32)
  local power = torch.signal.spectrogram(x, 32, 8, 32, window, true, "reflect", false, true, 2)
  assert_eq(power:sizes(), { 17, 33 })
  local magnitude = torch.signal.spectrogram(x, 32, 8, 32, window, true,
    "reflect", false, true, 1)
  assert_true(magnitude:allclose(power:sqrt(), 1e-5))
  local complex = torch.signal.spectrogram(x, 32, 8, 32, window, true,
    "reflect", false, true, 0)
  assert_true(complex:is_complex())
end)

test("melscale_fbanks shapes and mel_spectrogram", function()
  local filters = torch.signal.melscale_fbanks(17, 0, 8000, 8, 16000)
  assert_eq(filters:sizes(), { 17, 8 })
  assert_true(filters:min():item() >= 0 and filters:max():item() <= 1)
  local x = torch.randn(256)
  local mel = torch.signal.mel_spectrogram(x, 8, 32, 8, 32,
    torch.signal.windows.hann(32), true, "reflect", false, true, 16000)
  assert_eq(mel:sizes(), { 8, 33 })
  assert_true(mel:min():item() >= 0)
end)

test("amplitude_to_db clamps to top_db", function()
  local x = torch.tensor({ 1.0, 0.1, 1e-6 })
  local db = torch.signal.amplitude_to_db(x, 20, 1e-10, 20)
  assert_near(db:get(1), 0, 1e-6)
  assert_true(db:min():item() >= -20 - 1e-6)
end)
