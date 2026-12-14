-- Default tensor type and extra backend flags.

local torch = require("torch")

test("default tensor type starts as FloatTensor", function()
  assert_eq(torch.get_default_tensor_type(), "torch.FloatTensor")
end)

test("set_default_tensor_type updates default dtype", function()
  torch.set_default_tensor_type("torch.DoubleTensor")
  assert_eq(torch.get_default_tensor_type(), "torch.DoubleTensor")
  assert_eq(torch.get_default_dtype(), torch.float64)
  torch.set_default_tensor_type("torch.LongTensor")
  assert_eq(torch.get_default_dtype(), torch.int64)
  torch.set_default_tensor_type("torch.FloatTensor")
  assert_eq(torch.get_default_dtype(), torch.float32)
end)

test("set_default_tensor_type validates names", function()
  assert_error(function()
    torch.set_default_tensor_type("torch.UnknownTensor")
  end, "unsupported")
end)

test("bf16 and fp16 matmul flags", function()
  assert_eq(
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, true)
  assert_eq(torch.backends.cuda.matmul.allow_fp16_accumulation, false)
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = false
  torch.backends.cuda.matmul.allow_fp16_accumulation = true
  assert_eq(
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, false)
  assert_eq(torch.backends.cuda.matmul.allow_fp16_accumulation, true)
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = true
  torch.backends.cuda.matmul.allow_fp16_accumulation = false
end)

test("mkl verbose and deterministic flags", function()
  assert_eq(torch.backends.mkl.verbose, false)
  assert_eq(torch.backends.mkl.deterministic, false)
  torch.backends.mkl.verbose = true
  torch.backends.mkl.deterministic = true
  assert_eq(torch.backends.mkl.verbose, true)
  assert_eq(torch.backends.mkl.deterministic, true)
  torch.backends.mkl.verbose = false
  torch.backends.mkl.deterministic = false
end)

test("default tensor type accepts all documented names", function()
  for _, name in ipairs({ "torch.FloatTensor", "torch.DoubleTensor",
    "torch.HalfTensor", "torch.LongTensor", "torch.IntTensor",
    "torch.ByteTensor", "torch.BoolTensor" }) do
    torch.set_default_tensor_type(name)
    assert_eq(torch.get_default_tensor_type(), name)
  end
  torch.set_default_tensor_type("torch.FloatTensor")
end)

test("new flags have expected types", function()
  assert_eq(type(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
    "boolean")
  assert_eq(type(torch.backends.cuda.matmul.allow_fp16_accumulation),
    "boolean")
  assert_eq(type(torch.backends.mkl.verbose), "boolean")
  assert_eq(type(torch.backends.mkl.deterministic), "boolean")
end)
