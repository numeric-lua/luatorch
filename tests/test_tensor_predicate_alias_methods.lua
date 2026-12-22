-- is_strided/is_distributed/is_non_overlapping_and_dense, fix, char.

local torch = require("torch")

test("Tensor:is_strided is true for dense tensors", function()
  assert_eq(torch.ones(2, 2):is_strided(), true)
end)

test("Tensor:is_distributed is false on CPU", function()
  assert_eq(torch.ones(2, 2):is_distributed(), false)
end)

test("Tensor:is_non_overlapping_and_dense follows contiguity", function()
  local input = torch.arange(1, 7, { dtype = torch.float64 }):reshape(2, 3)
  assert_eq(input:is_non_overlapping_and_dense(), true)
  assert_eq(input:t():is_non_overlapping_and_dense(), false)
end)

test("Tensor:fix truncates toward zero", function()
  local input = torch.tensor({2.7, -2.7, 0.5}, { dtype = torch.float64 })
  assert_eq(input:fix():totable(), {2, -2, 0})
end)

test("Tensor:char casts to int8", function()
  local input = torch.tensor({1, 2, 3}, { dtype = torch.int64 })
  local output = input:char()
  assert_eq(output:dtype(), "int8")
  assert_eq(output:totable(), {1, 2, 3})
end)

test("fix and char preserve shapes", function()
  local input = torch.tensor({{1.5, 2.5}, {3.5, 4.5}},
    { dtype = torch.float64 })
  assert_shape(input:fix(), {2, 2})
  assert_shape(input:char(), {2, 2})
  assert_eq(input:fix():dtype(), "float64")
  assert_eq(input:char():dtype(), "int8")
end)

test("fix and char do not mutate the receiver", function()
  local input = torch.tensor({1.5}, { dtype = torch.float64 })
  input:fix()
  input:char()
  assert_eq(input:dtype(), "float64")
  assert_near(input:get(1), 1.5, 1e-12)
end)
