-- Regression guards for Tensor:totable and Tensor:iter without Luar helpers.

local torch = require("torch")

test("totable covers supported dtypes and shapes", function()
  assert_eq(torch.tensor({{1, 2}, {3, 4}}):totable(), {{1, 2}, {3, 4}})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.float64 }):totable(), {1, 2})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.int64 }):totable(), {1, 2})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.int32 }):totable(), {1, 2})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.int16 }):totable(), {1, 2})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.int8 }):totable(), {1, 2})
  assert_eq(torch.tensor({1, 2}, { dtype = torch.uint8 }):totable(), {1, 2})
  assert_eq(torch.tensor({true, false}):totable(), {true, false})
  assert_eq(torch.tensor({1.5, 2.5}, { dtype = torch.float16 }):totable(),
    {1.5, 2.5})
  assert_eq(torch.tensor(7, { dtype = torch.int64 }):totable(), 7)
  assert_eq(torch.zeros(0):totable(), {})
end)

test("iter yields every element for floating and integer dtypes", function()
  local function collect(tensor)
    local values = {}
    for value in tensor:iter() do
      values[#values + 1] = value
    end
    return values
  end

  assert_eq(collect(torch.tensor({{1, 2}, {3, 4}})), {1, 2, 3, 4})
  assert_eq(collect(torch.tensor({1, 2}, { dtype = torch.int64 })), {1, 2})
  assert_eq(collect(torch.tensor({1, 2}, { dtype = torch.int16 })), {1, 2})
  assert_eq(collect(torch.tensor({true, false})), {true, false})
  assert_eq(collect(torch.tensor({1.5, 2.5}, { dtype = torch.float16 })),
    {1.5, 2.5})
end)

test("iter returns the source tensor as loop state", function()
  local tensor = torch.tensor({1, 2, 3})
  local iterator, state, control = tensor:iter()
  assert_eq(type(iterator), "function")
  assert_eq(state:totable(), tensor:totable())
  assert_eq(control, nil)
end)
