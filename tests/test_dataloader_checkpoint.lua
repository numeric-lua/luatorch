local torch = require("torch")
local data = require("torch.utils.data")

local function order_of(loader)
  local batches = {}
  for batch in loader:iter() do
    for i = 1, batch:size(1) do batches[#batches + 1] = batch:get(i) end
  end
  return batches
end

local function make_loader()
  local dataset = data.TensorDataset(torch.arange(0, 10))
  return data.DataLoader(dataset, { batch_size = 2, shuffle = true, seed = 123 })
end

test("DataLoader state_dict resumes the next epoch", function()
  local first = make_loader()
  order_of(first)
  local state = first:state_dict()
  local expected = order_of(first)
  local resumed = make_loader()
  resumed:load_state_dict(state)
  local got = order_of(resumed)
  assert_eq(#got, #expected)
  for i = 1, #got do assert_eq(got[i], expected[i]) end
end)

test("DataLoader set_epoch controls the shuffle stream", function()
  local a = make_loader()
  local b = make_loader()
  order_of(a)
  b:set_epoch(1)
  local expected = order_of(a)
  local got = order_of(b)
  for i = 1, #got do assert_eq(got[i], expected[i]) end
end)

test("DataLoader checkpoint validates and requires a seed", function()
  local dataset = data.TensorDataset(torch.arange(0, 4))
  local unseeded = data.DataLoader(dataset, { batch_size = 2, shuffle = true })
  assert_error(function() unseeded:load_state_dict({ epoch = 1 }) end, "seeded")
  local seeded = make_loader()
  assert_error(function() seeded:load_state_dict({ epoch = -1 }) end,
    "invalid")
end)
