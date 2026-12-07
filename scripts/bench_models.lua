-- Model-level eager benchmark for the documented nn subset.
--   luajit scripts/bench_models.lua [iterations]
local torch = require("torch")
local nn = require("torch.nn")

local iterations = tonumber(arg and arg[1]) or 20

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

local function report(name, milliseconds)
  print(string.format("%-22s %8.3f ms", name, milliseconds))
end

local mlp = nn.Sequential(nn.Linear(128, 256), nn.ReLU(),
  nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
local mlp_input = torch.randn(32, 128)
report("MLP forward", best_of(iterations, function() mlp(mlp_input) end) * 1000)

local fused_mlp = nn.Sequential(
  nn.Linear(128, 256),
  nn.ReLU(),
  nn.Linear(256, 64),
  nn.ReLU(),
  nn.Linear(64, 10))
report("MLP forward (repeat)",
  best_of(iterations, function() fused_mlp(mlp_input) end) * 1000)

local conv = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(),
  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
local image = torch.randn(8, 3, 32, 32)
report("CNN forward", best_of(iterations, function() conv(image) end) * 1000)

torch.manual_seed(7)
local layer = nn.TransformerEncoderLayer(32, 4, { dim_feedforward = 64,
  batch_first = true })
local sequence = torch.randn(4, 16, 32)
report("Transformer layer", best_of(iterations, function() layer(sequence) end) * 1000)

-- Fused epilogue: bias+ReLU are compiled, the matmul stays on ATen.
local linear = torch.fuse.linear(function(y) return y:relu() end)
local weight = torch.randn(64, 128)
local bias = torch.randn(64)
local input = torch.randn(32, 128)
local eager = best_of(iterations, function()
  return torch.addmm(bias, input, weight:t()):relu()
end) * 1000
local fused = best_of(iterations, function()
  return linear(input, weight, bias)
end) * 1000
report("Linear+ReLU eager", eager)
report("Linear+ReLU fused", fused)
print(string.format("epilogue speedup      %8.2fx", eager / fused))
