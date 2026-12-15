-- Inference mode query, anomaly flags, and backward pre hooks.

local torch = require("torch")
local nn = require("torch.nn")

test("is_inference_mode_enabled tracks inference_mode", function()
  assert_eq(torch.is_inference_mode_enabled(), false)
  local inside = nil
  torch.inference_mode(function()
    inside = torch.is_inference_mode_enabled()
  end)
  assert_eq(inside, true)
  assert_eq(torch.is_inference_mode_enabled(), false)
end)

test("inference mode restores state after an error", function()
  pcall(torch.inference_mode, function() error("boom") end)
  assert_eq(torch.is_inference_mode_enabled(), false)
  assert_eq(torch.is_grad_enabled(), true)
end)

test("anomaly flag can be toggled through autograd", function()
  assert_eq(torch.is_anomaly_enabled(), false)
  torch.autograd.set_detect_anomaly(true)
  assert_eq(torch.autograd.is_anomaly_enabled(), true)
  assert_eq(torch.is_anomaly_enabled(), true)
  torch.autograd.set_detect_anomaly(false)
  assert_eq(torch.is_anomaly_enabled(), false)
end)

test("full backward pre hooks run on backward", function()
  local module = nn.Linear(2, 2)
  local seen = 0
  module:register_full_backward_pre_hook(function(self, grad_output)
    seen = seen + 1
    assert_true(self == module)
    assert_true(torch.is_tensor(grad_output))
  end)
  module(torch.ones(1, 2)):sum():backward()
  assert_eq(seen, 1)
end)

test("full backward pre hook handle can be removed", function()
  local module = nn.Linear(2, 2)
  local seen = 0
  local handle = module:register_full_backward_pre_hook(function()
    seen = seen + 1
  end)
  handle:remove()
  module(torch.ones(1, 2)):sum():backward()
  assert_eq(seen, 0)
end)

test("share_memory returns the module", function()
  local module = nn.Linear(2, 2)
  assert_true(module:share_memory() == module)
end)

test("new hook APIs validate callbacks", function()
  local module = nn.Linear(2, 2)
  assert_error(function()
    module:register_full_backward_pre_hook(1)
  end, "function")
  torch.autograd.set_detect_anomaly(true)
  torch.autograd.set_detect_anomaly(nil)
  assert_eq(torch.is_anomaly_enabled(), false)
end)
