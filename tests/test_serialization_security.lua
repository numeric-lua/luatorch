local torch = require("torch")
local nn = require("torch.nn")

local function write(path, header, payload)
  local file = assert(io.open(path, "wb"))
  file:write("LUATORCH-NN 1\n" .. header)
  if payload then file:write(payload) end
  file:close()
  return path
end

local function load_error(header, payload, pattern)
  local path = write(os.tmpname(), header, payload)
  local ok, message = pcall(function() nn.load(nn.Linear(2, 2), path) end)
  os.remove(path)
  assert_false(ok)
  assert_true(tostring(message):find(pattern, 1, true) ~= nil,
    "expected '" .. pattern .. "' in " .. tostring(message))
end

test("checkpoint parser rejects malformed sizes and payloads", function()
  load_error("1\nweight 0 2 -1 2 8\n", nil, "shape")
  load_error("1\nweight 0 2 1 2 4\n" .. "1234", nil, "payload size")
  load_error("1\nweight 0 2 1 2 8\n" .. "1234", nil, "truncated")
  load_error("1\nweight 0 65 " .. string.rep("1 ", 65) .. "1\n", nil,
    "header")
end)

test("checkpoint parser rejects duplicate keys", function()
  load_error("2\nweight 0 1 1 4\n" .. "1234" ..
    "weight 0 1 1 4\n" .. "1234", nil, "duplicate")
end)
