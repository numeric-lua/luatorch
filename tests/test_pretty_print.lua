local pp = require("torch.pretty_print")

test("pretty_print dump, colors and widths", function()
  pp.loadColors(256)
  assert_eq(pp.dump({ 1, 2, 3 }, { color = false }), "{ 1, 2, 3 }")
  assert_eq(pp.dump({ b = 2, a = 1 }, { color = false }), "{ a = 1, b = 2 }")
  local wrapped = pp.dump({ alpha = 1, beta = 2, gamma = 3 },
    { color = false, width = 20 })
  assert_true(wrapped:find("\n", 1, true) ~= nil)
  local colored = pp.dump({ a = 1 }, { color = true })
  assert_true(colored:find("\27[", 1, true) ~= nil)
  assert_eq(pp.strip(colored), "{ a = 1 }")
  local cycle = {}
  cycle.self = cycle
  assert_eq(pp.dump(cycle, { color = false }), "{ self = <cycle> }")
  local tensor = setmetatable({ secret = 1 }, {
    __tostring = function() return "TENSOR" end,
  })
  assert_eq(pp.dump(tensor, { color = false }), "TENSOR")
end)
