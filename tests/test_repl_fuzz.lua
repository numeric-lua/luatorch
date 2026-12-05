--
-- Deterministic fuzz of the REPL lexer/highlighter and completion entry points.
--
local repl = require("torch.repl")

local seed = 123456789
local function random(limit)
  seed = (seed * 1103515245 + 12345) % 2147483648
  return seed % limit
end

local alphabet = {
  "a", "b", "x", "0", "1", "9", ".", " ", "(", ")", "{", "}", "[", "]",
  "'", '"', "=", "+", "-", "*", "/", ":", ",", ";", "#", "~", "\\n",
  "--", "--[[", "]]", "local", "if", "then", "end", "torch", "tensor",
  "_", "e", "\\204\\129",
}

test("repl lexer/highlighter fuzz", function()
  for _ = 1, 400 do
    local parts = {}
    for _ = 1, random(24) do
      parts[#parts + 1] = alphabet[random(#alphabet) + 1]
    end
    local sample = table.concat(parts)
    local highlighted = repl.highlight(sample)
    assert_eq(repl.strip_ansi(highlighted), sample)
    repl.incomplete(sample)
    repl.complete(sample:sub(1, random(#sample + 1)), { torch = {} })
  end
end)
