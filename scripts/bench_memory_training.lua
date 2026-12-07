-- Memory behaviour across a real training loop.
--   luajit scripts/bench_memory_training.lua [steps]
local torch = require("torch")
local nn = require("torch.nn")
local optim = require("torch.optim")

local steps = tonumber(arg and arg[1]) or 100
local model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(),
  nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
local optimizer = optim.Adam(model:parameters(), { lr = 1e-3 })
local criterion = nn.CrossEntropyLoss()
local inputs = torch.randn(64, 128)
local targets = torch.randint(0, 10, { 64 }):add(1)

local function train_step()
  optimizer:zero_grad()
  local loss = criterion(model(inputs), targets)
  loss:backward()
  optimizer:step()
  return loss:item()
end

for _ = 1, 5 do train_step() end
collectgarbage("collect")
collectgarbage("collect")
torch.reset_peak_memory_stats()
local start_live = torch.memory_allocated()
local start_tensors = torch.memory_stats().tensor_count
local samples = {}
for step = 1, steps do
  train_step()
  if step == 1 or step % 10 == 0 then
    samples[#samples + 1] = { step = step,
      live = torch.memory_allocated(),
      peak = torch.max_memory_allocated(),
      tensors = torch.memory_stats().tensor_count }
  end
end
print(string.format("steps=%d start live=%.2f MB tensors=%d",
  steps, start_live / 1048576, start_tensors))
for _, sample in ipairs(samples) do
  print(string.format("step=%3d live=%7.2f MB peak=%7.2f MB tensors=%d",
    sample.step, sample.live / 1048576, sample.peak / 1048576,
    sample.tensors))
end
local growth = torch.memory_allocated() - start_live
print(string.format("pre-GC growth over %d steps: %.2f MB", steps,
  growth / 1048576))
collectgarbage("collect")
collectgarbage("collect")
print(string.format("post-GC live=%.2f MB tensors=%d",
  torch.memory_allocated() / 1048576, torch.memory_stats().tensor_count))
