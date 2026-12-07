-- Scaling benchmark: where fused elementwise kernels and linear epilogues pay.
--   luajit scripts/bench_fusion_scaling.lua
local torch = require("torch")

local function best_of(repeats, fn)
  local best = math.huge
  for _ = 1, repeats do
    local started = os.clock()
    fn()
    local elapsed = os.clock() - started
    if elapsed < best then best = elapsed end
  end
  return best
end

local fused = torch.fuse(function(a, b, c) return (a * b + c):relu() end)
print("elementwise (a*b+c).relu")
for _, size in ipairs({ 1000, 10000, 100000, 1000000, 5000000 }) do
  local a, b, c = torch.randn(size), torch.randn(size), torch.randn(size)
  fused(a, b, c) -- warm compile
  local eager = best_of(5, function() return (a * b + c):relu() end)
  local compiled = best_of(5, function() return fused(a, b, c) end)
  print(string.format("%9d  eager=%8.3f ms  fused=%8.3f ms  %5.2fx",
    size, eager * 1000, compiled * 1000, eager / compiled))
end

print("linear+bias+relu epilogue (in=128, out=64)")
local linear = torch.fuse.linear(function(y) return y:relu() end)
local weight, bias = torch.randn(64, 128), torch.randn(64)
for _, batch in ipairs({ 1, 8, 32, 128, 512, 2048 }) do
  local input = torch.randn(batch, 128)
  linear(input, weight, bias)
  local eager = best_of(5, function()
    return torch.addmm(bias, input, weight:t()):relu()
  end)
  local compiled = best_of(5, function() return linear(input, weight, bias) end)
  print(string.format("%9d  eager=%8.3f ms  fused=%8.3f ms  %5.2fx",
    batch, eager * 1000, compiled * 1000, eager / compiled))
end
