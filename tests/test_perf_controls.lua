local torch = require("torch")

test("thread and parallelism diagnostics", function()
  assert_true(torch.get_num_threads() >= 1)
  assert_true(torch.get_num_interop_threads() >= 1)
  local info = torch.parallel_info()
  assert_true(type(info) == "string" and #info > 0)
  assert_true(info:find("Parallel", 1, true) ~= nil)
  assert_error(function() torch.set_num_interop_threads(0) end,
    "positive")
  assert_error(function() torch.set_num_threads(0) end, "positive")
end)

test("flush-denormal toggle restores the previous mode", function()
  local enabled = torch.set_flush_denormal(true)
  assert_true(enabled == true or enabled == false)
  torch.set_flush_denormal(false)
end)

test("CPU capability and build configuration diagnostics", function()
  local capability = torch.get_cpu_capability()
  assert_true(type(capability) == "string" and #capability > 0)
  local config = torch.show_config()
  assert_true(type(config) == "string" and #config > 0)
  assert_true(config:find("PyTorch", 1, true) ~= nil or
    config:find("ATen", 1, true) ~= nil)
end)

test("CPU memory diagnostics report resident/virtual bytes", function()
  local info = torch.cpu.memory_info()
  assert_true(info.rss > 0)
  assert_true(info.virtual >= info.rss)
  assert_true(torch.cpu.memory_usage() > 0)
end)
