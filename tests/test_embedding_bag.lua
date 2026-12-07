local torch = require("torch")
local nn = require("torch.nn")

test("EmbeddingBag sums and means 2-D bags", function()
  local module = nn.EmbeddingBag(5, 3, { mode = "sum" })
  torch.no_grad(function()
    module.weight:copy_(torch.tensor({
      { 1, 1, 1 }, { 2, 2, 2 }, { 3, 3, 3 }, { 4, 4, 4 }, { 5, 5, 5 },
    }))
  end)
  local input = torch.tensor({ { 1, 2 }, { 3, 5 } }, { dtype = torch.int64 })
  local sums = module(input)
  assert_eq(sums:sizes(), { 2, 3 })
  assert_eq(sums:get(1, 1), 3)
  assert_eq(sums:get(2, 3), 8)
  local mean = nn.EmbeddingBag(5, 3, { mode = "mean" })
  torch.no_grad(function() mean.weight:copy_(module.weight) end)
  local means = mean(input)
  assert_near(means:get(1, 1), 1.5, 1e-6)
end)

test("EmbeddingBag max, padding and offsets", function()
  local module = nn.EmbeddingBag(4, 2, { mode = "max", padding_idx = 1 })
  torch.no_grad(function()
    module.weight:copy_(torch.tensor({ { 0, 0 }, { 1, 1 }, { 3, 3 }, { 2, 2 } }))
  end)
  local input = torch.tensor({ 1, 2, 4, 3 }, { dtype = torch.int64 })
  local offsets = torch.tensor({ 1, 3 }, { dtype = torch.int64 })
  local output = module(input, offsets)
  assert_eq(output:sizes(), { 2, 2 })
  assert_eq(output:get(1, 1), 1) -- padding 1 excluded, only row 2
  assert_eq(output:get(2, 1), 3) -- max of 4 and 3
end)

test("EmbeddingBag validates inputs", function()
  local module = nn.EmbeddingBag(3, 2)
  assert_error(function() module(torch.tensor({ { 1.5 } })) end, "integral")
  assert_error(function() module(torch.tensor({ 1 }, { dtype = torch.int64 }), torch.tensor({ 5 },
    { dtype = torch.int64 })) end, "out of range")
  assert_error(function() nn.EmbeddingBag(3, 2, { mode = "bad" }) end,
    "mode")
end)
