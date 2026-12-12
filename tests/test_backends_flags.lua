-- Backend configuration flags.

local torch = require("torch")

test("cudnn flags have safe defaults", function()
  assert_eq(torch.backends.cudnn.enabled, false)
  assert_eq(torch.backends.cudnn.benchmark, false)
  assert_eq(torch.backends.cudnn.deterministic, false)
  assert_eq(torch.backends.cudnn.allow_tf32, true)
end)

test("cuda matmul flags have safe defaults", function()
  assert_eq(torch.backends.cuda.matmul.allow_tf32, true)
  assert_eq(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    true)
end)

test("cudnn flags can be toggled", function()
  local original = torch.backends.cudnn.enabled
  torch.backends.cudnn.enabled = true
  assert_eq(torch.backends.cudnn.enabled, true)
  torch.backends.cudnn.enabled = false
  assert_eq(torch.backends.cudnn.enabled, false)
  torch.backends.cudnn.enabled = original
end)

test("benchmark and deterministic are independent", function()
  torch.backends.cudnn.benchmark = true
  assert_eq(torch.backends.cudnn.benchmark, true)
  assert_eq(torch.backends.cudnn.deterministic, false)
  torch.backends.cudnn.deterministic = true
  assert_eq(torch.backends.cudnn.deterministic, true)
  torch.backends.cudnn.benchmark = false
  torch.backends.cudnn.deterministic = false
end)

test("tf32 flags are independent between cuda and cudnn", function()
  torch.backends.cuda.matmul.allow_tf32 = false
  assert_eq(torch.backends.cuda.matmul.allow_tf32, false)
  assert_eq(torch.backends.cudnn.allow_tf32, true)
  torch.backends.cuda.matmul.allow_tf32 = true
end)

test("fp16 reduction flag can be toggled", function()
  torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = false
  assert_eq(
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    false)
  torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = true
end)

test("backend flags are booleans", function()
  assert_eq(type(torch.backends.cudnn.enabled), "boolean")
  assert_eq(type(torch.backends.cudnn.allow_tf32), "boolean")
  assert_eq(type(torch.backends.cuda.matmul.allow_tf32), "boolean")
end)
