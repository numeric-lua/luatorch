-- Eager vs fused elementwise benchmark.  Run from the repository root:
--   luajit scripts/bench_fusion.lua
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

local n = tonumber(arg and arg[1]) or 1000000
local a, b, c = torch.randn(n), torch.randn(n), torch.randn(n)
local cases = {
  { "mul_add_relu", function(x, y, z) return (x * y + z):relu() end,
    function(x, y, z) return (x * y + z):relu() end },
  { "trig_chain", function(x) return x:sin():mul(x:cos()):add(x) end,
    function(x) return x:sin():mul(x:cos()):add(x) end },
}
print(string.format("elements=%d (best of 5)", n))
for _, case in ipairs(cases) do
  local fused = torch.fuse(case[2])
  local eager = best_of(5, function() case[3](a, b, c) end)
  local compiled = best_of(5, function() fused(a, b, c) end)
  print(string.format("%-14s eager=%.4f ms fused=%.4f ms speedup=%.2fx",
    case[1], eager * 1000, compiled * 1000, eager / compiled))
end
