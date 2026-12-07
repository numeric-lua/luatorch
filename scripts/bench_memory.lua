-- Peak/allocation diagnostic for representative models.
--   luajit scripts/bench_memory.lua
local torch = require("torch")
local nn = require("torch.nn")

local function measure(name, fn)
  collectgarbage("collect")
  collectgarbage("collect")
  torch.reset_peak_memory_stats()
  local before = torch.memory_allocated()
  local output = fn()
  local after = torch.memory_allocated()
  local peak = torch.max_memory_allocated()
  print(string.format(
    "%-18s live=%8.2f MB peak=%8.2f MB delta=%8.2f MB tensors=%d",
    name, after / 1048576, peak / 1048576, (after - before) / 1048576,
    torch.memory_stats().tensor_count))
  return output
end

local mlp = nn.Sequential(nn.Linear(128, 256), nn.ReLU(),
  nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
measure("MLP 32x128", function() return mlp(torch.randn(32, 128)) end)

local conv = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(),
  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
measure("CNN 8x3x32x32", function() return conv(torch.randn(8, 3, 32, 32)) end)

torch.manual_seed(7)
local layer = nn.TransformerEncoderLayer(32, 4, { dim_feedforward = 64,
  batch_first = true })
measure("Transformer 4x16x32", function()
  return layer(torch.randn(4, 16, 32))
end)

local large = measure("zeros 64 MB", function() return torch.zeros(16 * 1024 * 1024) end)
large = nil
collectgarbage("collect")
collectgarbage("collect")
print(string.format("after free live=%8.2f MB tensors=%d",
  torch.memory_allocated() / 1048576, torch.memory_stats().tensor_count))
