-- new_tensor/new_empty_strided/layout and Module extra_repr/set_submodule.

local torch = require("torch")
local nn = require("torch.nn")

test("Tensor:new_tensor copies dtype", function()
  local base = torch.zeros(2, { dtype = torch.float64 })
  local created = base:new_tensor({{1, 2}, {3, 4}})
  assert_shape(created, {2, 2})
  assert_eq(created:dtype(), "float64")
  assert_eq(created:get(1, 1), 1)
end)

test("Tensor:new_tensor accepts dtype override", function()
  local base = torch.zeros(2, { dtype = torch.float64 })
  local created = base:new_tensor({1, 2}, { dtype = torch.int64 })
  assert_eq(created:dtype(), "int64")
end)

test("Tensor:new_empty_strided creates strided tensor", function()
  local base = torch.zeros(2, { dtype = torch.float64 })
  local created = base:new_empty_strided({2, 2}, {1, 2})
  assert_shape(created, {2, 2})
  assert_eq(created:dtype(), "float64")
  assert_eq(created:stride(1), 1)
  assert_eq(created:stride(2), 2)
end)

test("Tensor:layout returns strided", function()
  assert_eq(torch.ones(2, 2):layout(), "strided")
end)

test("Module:extra_repr is used by format", function()
  local module = nn.Module.new()
  module.extra_repr = function(self) return "arg=1" end
  assert_true(module:format():find("arg=1", 1, true) ~= nil)
end)

test("Module:set_submodule replaces nested modules", function()
  local model = nn.Sequential({ nn.Linear(2, 2), nn.Linear(2, 2) })
  local replacement = nn.Linear(2, 2)
  local result = model:set_submodule("2", replacement)
  assert_true(result == model)
  assert_true(model:get_submodule("2") == replacement)
end)

test("Module:set_submodule validates paths/modules", function()
  local model = nn.Sequential({ nn.Linear(2, 2) })
  assert_error(function() model:set_submodule("", nn.Linear(2, 2)) end,
    "non-empty")
  assert_error(function() model:set_submodule("1", 1) end, "Module")
end)
