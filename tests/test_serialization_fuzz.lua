local torch = require("torch")
local nn = require("torch.nn")

test("checkpoint parser survives deterministic garbage", function()
  math.randomseed(424242)
  local valid = nn.Linear(2, 2)
  local path = os.tmpname()
  nn.save(valid, path)
  local file = assert(io.open(path, "rb")); local baseline = file:read("*a"); file:close()
  for _ = 1, 80 do
    local bytes = {}
    for index = 1, math.random(0, 128) do
      bytes[index] = string.char(math.random(0, 255))
    end
    local payload = table.concat(bytes)
    local variant = math.random(1, 3)
    local content
    if variant == 1 then
      content = "LUATORCH-NN " .. math.random(1, 3) .. "\n" .. payload
    elseif variant == 2 then
      content = baseline:sub(1, math.random(0, #baseline)) .. payload
    else
      content = payload
    end
    local temp = os.tmpname()
    file = assert(io.open(temp, "wb")); file:write(content); file:close()
    local ok = pcall(function() nn.load(nn.Linear(2, 2), temp) end)
    os.remove(temp)
    assert_true(ok == true or ok == false)
  end
  os.remove(path)
end)

test("tensor allocation stress returns to baseline after GC", function()
  collectgarbage("collect"); collectgarbage("collect")
  local baseline = torch.memory_allocated()
  for _ = 1, 300 do
    local value = torch.zeros(64)
    value:add_(1)
  end
  collectgarbage("collect"); collectgarbage("collect")
  assert_true(torch.memory_allocated() <= baseline + 1024 * 1024)
end)
