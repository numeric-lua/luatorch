local torch = require("torch")

test("isin keeps shapes and handles duplicate test elements", function()
  local elements = torch.tensor({{1, 2, 3}, {4, 5, 6}})
  local tests = torch.tensor({2, 2, 4, 4, 9})
  local mask = torch.isin(elements, tests)
  assert_eq(mask:sizes(), {2, 3})
  assert_eq(mask:dtype(), "bool")
  assert_eq(mask:totable(), {{false, true, false}, {true, false, false}})
end)

test("isin supports scalar inputs", function()
  assert_true(torch.isin(torch.tensor(3), torch.tensor({1, 3})):item())
  assert_false(torch.isin(torch.tensor(7), torch.tensor({1, 3})):item())
  assert_false(torch.isin(torch.tensor(7), torch.tensor({})):item())
end)

test("isin scales past the broadcast implementation", function()
  -- The previous implementation materialised 20000 x 20000 booleans here;
  -- the sort-and-search version only stores the sorted test set.
  local elements = torch.arange(0, 20000)
  local tests = torch.arange(0, 20000, 3)
  local mask = torch.isin(elements, tests)
  assert_eq(mask:to(torch.int64):sum():item(), 6667)
  assert_true(mask[1]:item(), "zero is divisible by three")
  assert_false(mask[2]:item(), "one is not")
  assert_true(mask[19999]:item(), "19998 is divisible by three")
end)
