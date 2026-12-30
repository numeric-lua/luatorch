-- untyped_storage/storage wrappers, storage_type, coalesce, has_names.

local torch = require("torch")

test("untyped_storage exposes pointer and byte size", function()
  local input = torch.ones(2, 3, { dtype = torch.float64 })
  local storage = input:untyped_storage()
  assert_eq(storage.data_ptr(), input:data_ptr())
  assert_eq(storage.nbytes(), input:numel() * input:element_size())
  assert_eq(storage.size(), storage.nbytes())
end)

test("storage aliases untyped_storage", function()
  local input = torch.arange(1, 5, { dtype = torch.int64 })
  local storage = input:storage()
  assert_eq(storage.data_ptr(), input:data_ptr())
  assert_eq(storage.nbytes(), input:nbytes())
end)

test("storage_type maps dtypes", function()
  assert_eq(torch.ones(1, { dtype = torch.float64 }):storage_type(),
    "torch.DoubleStorage")
  assert_eq(torch.ones(1, { dtype = torch.float32 }):storage_type(),
    "torch.FloatStorage")
  assert_eq(torch.ones(1, { dtype = torch.int64 }):storage_type(),
    "torch.LongStorage")
  assert_eq(torch.tensor({true}):storage_type(), "torch.BoolStorage")
end)

test("storage_type maps int16/int8/uint8", function()
  assert_eq(torch.ones(1, { dtype = torch.int16 }):storage_type(),
    "torch.ShortStorage")
  assert_eq(torch.ones(1, { dtype = torch.int8 }):storage_type(),
    "torch.CharStorage")
  assert_eq(torch.ones(1, { dtype = torch.uint8 }):storage_type(),
    "torch.ByteStorage")
end)

test("coalesce returns self on dense tensors", function()
  local input = torch.ones(2, 2)
  assert_true(input:coalesce() == input)
end)

test("has_names returns false", function()
  assert_eq(torch.ones(2):has_names(), false)
end)

test("storage wrapper works on views and keeps pointer stable", function()
  local input = torch.ones(4)
  local view = input:reshape(2, 2)
  assert_eq(view:storage().data_ptr(), input:data_ptr())
  assert_eq(view:storage().nbytes(), 4 * view:element_size())
end)
