-- torch.random namespace.

local torch = require("torch")

test("torch.random exposes seed APIs", function()
  for _, name in ipairs({ "manual_seed", "seed", "get_rng_state",
    "set_rng_state", "initial_seed" }) do
    assert_eq(type(torch.random[name]), "function")
  end
end)

test("torch.random.manual_seed is deterministic", function()
  torch.random.manual_seed(123)
  local first = torch.rand(3):totable()
  torch.random.manual_seed(123)
  local second = torch.rand(3):totable()
  assert_eq(first, second)
end)

test("torch.random.initial_seed tracks manual_seed", function()
  torch.random.manual_seed(42)
  assert_eq(torch.random.initial_seed(), 42)
end)

test("torch.random.get_rng_state and set_rng_state restore streams", function()
  torch.random.manual_seed(7)
  local state = torch.random.get_rng_state()
  local first = torch.rand(2):totable()
  torch.random.manual_seed(99)
  torch.rand(2)
  torch.random.set_rng_state(state)
  local restored = torch.rand(2):totable()
  assert_eq(first, restored)
end)

test("torch.random.seed returns an integer", function()
  local seed = torch.random.seed()
  assert_eq(type(seed), "number")
  assert_eq(seed % 1, 0)
end)

test("torch.random state is a tensor", function()
  torch.random.manual_seed(5)
  assert_true(torch.is_tensor(torch.random.get_rng_state()))
end)

test("set_rng_state validates its argument", function()
  assert_error(function() torch.random.set_rng_state(1) end, "tensor")
end)
