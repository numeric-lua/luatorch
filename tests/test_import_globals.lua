--
-- Torch7-style global import through the module call.
--

test("require('torch')() installs torch, tensor and Tensor", function()
  local saved = {
    torch = rawget(_G, "torch"),
    tensor = rawget(_G, "tensor"),
    Tensor = rawget(_G, "Tensor"),
  }
  local ok, err = pcall(function()
    local imported = require("torch")()
    assert_true(imported == require("torch"), "call returns the module")
    assert_true(rawget(_G, "torch") == imported, "global torch")
    assert_true(rawget(_G, "tensor") == imported.tensor, "global tensor")
    assert_true(rawget(_G, "Tensor") == imported.Tensor, "global Tensor")
    local value = tensor({ 1, 2, 3 }):cumsum()
    assert_eq(value:totable(), { 1, 3, 6 })
  end)
  rawset(_G, "torch", saved.torch)
  rawset(_G, "tensor", saved.tensor)
  rawset(_G, "Tensor", saved.Tensor)
  assert_true(ok, err)
end)
