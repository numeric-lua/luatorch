local torch = require("torch")

test("resample changes length and preserves a sine amplitude", function()
  local n = 1024
  local x = torch.zeros(n)
  for i = 1, n do x:set(i, math.sin(2 * math.pi * 32 * (i - 1) / n)) end
  local up = torch.signal.resample(x, 2048)
  assert_eq(up:numel(), 2048)
  assert_near(up:abs():max():item(), 1, 0.05)
  local down = torch.signal.resample(x, 512)
  assert_eq(down:numel(), 512)
  assert_near(down:abs():max():item(), 1, 0.1)
end)

test("resample supports batches and validates inputs", function()
  local x = torch.randn(2, 128)
  local y = torch.signal.resample(x, 256)
  assert_eq(y:sizes(), { 2, 256 })
  assert_error(function() torch.signal.resample(x, 0) end, "positive")
  assert_error(function() torch.signal.resample(torch.complex(x, x), 64) end,
    "real")
end)
