-- Dtype predicates and module aliases.

local torch = require("torch")

test("is_signed distinguishes signed, unsigned, and bool dtypes", function()
  assert_true(torch.zeros(2):is_signed())
  assert_true(torch.zeros(2, { dtype = torch.int64 }):is_signed())
  assert_true(torch.zeros(2, { dtype = torch.int8 }):is_signed())
  assert_true(torch.zeros(2, { dtype = torch.float16 }):is_signed())
  assert_false(torch.zeros(2, { dtype = torch.uint8 }):is_signed())
  assert_false(torch.zeros(2, { dtype = torch.bool }):is_signed())
end)

test("real tensors are neither complex nor conjugate/negative views", function()
  for _, dtype in ipairs({ torch.float32, torch.float64, torch.int64,
      torch.int16, torch.uint8, torch.bool, torch.float16 }) do
    local tensor = torch.zeros(2, { dtype = dtype })
    assert_false(tensor:is_complex())
    assert_false(tensor:is_conj())
    assert_false(tensor:is_neg())
  end
end)

test("dtype predicate aliases validate their argument", function()
  local integers = torch.zeros(2, { dtype = torch.int32 })
  assert_true(torch.is_signed(integers))
  assert_false(torch.is_complex(integers))
  assert_false(torch.is_conj(integers))
  assert_false(torch.is_neg(integers))
  assert_error(function() torch.is_signed(1) end, "expects a tensor")
  assert_error(function() torch.is_complex(1) end, "expects a tensor")
  assert_error(function() torch.is_conj(1) end, "expects a tensor")
  assert_error(function() torch.is_neg(1) end, "expects a tensor")
end)
