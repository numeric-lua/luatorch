local torch = require("torch")
local fusec = require("torch.fusec")

local has_c = fusec.available()

local function values(tensor)
  return tensor:totable()
end

test("fused chain, Lua backend", function()
  local fused = torch.fuse(function(a, b, c)
    return (a * b + c):relu()
  end, { backend = "lua" })

  local a = torch.randn(128)
  local b = torch.randn(128)
  local c = torch.randn(128)
  local output = fused(a, b, c)
  local expected = (a * b + c):relu()
  assert_true(output:allclose(expected, 1e-4, 1e-4))
  assert_dtype(output, "float32")
  assert_eq(fused.kernels[next(fused.kernels)].kind, "lua")
end)

test("fused chain, C backend", function()
  if not has_c then
    return
  end
  local fused = torch.fuse(function(a, b, c)
    return (a * b + c):relu()
  end, { backend = "c" })

  local a = torch.randn(1024)
  local b = torch.randn(1024)
  local c = torch.randn(1024)
  local output = fused(a, b, c)
  assert_true(output:allclose((a * b + c):relu(), 1e-5, 1e-5))
  assert_eq(fused.kernels[next(fused.kernels)].kind, "c")
end)

test("fused expression with many unary ops", function()
  for _, backend in ipairs(has_c and { "lua", "c" } or { "lua" }) do
    local fused = torch.fuse(function(x)
      return ((x * 1.5 + 0.25):abs():sigmoid() + x:exp():clamp(0, 2))
        :tanh()
    end, { backend = backend })

    local x = torch.randn(512)
    local output = fused(x)
    local expected = ((x * 1.5 + 0.25):abs():sigmoid() +
      x:exp():clamp(0, 2)):tanh()
    assert_true(output:allclose(expected, 1e-4, 1e-4),
      "backend " .. backend .. " mismatch")
  end
end)

test("fused scalar arguments are runtime values", function()
  for _, backend in ipairs(has_c and { "lua", "c" } or { "lua" }) do
    local fused = torch.fuse(function(x, scale, offset)
      return x * scale + offset
    end, { backend = backend })

    local x = torch.randn(64)
    assert_true(fused(x, 2, 1):allclose(x * 2 + 1, 1e-5, 1e-5))
    assert_true(fused(x, 3, -1):allclose(x * 3 - 1, 1e-5, 1e-5))
  end
end)

test("fused float64", function()
  local fused = torch.fuse(function(x, y)
    return (x * y + x):sqrt()
  end, { backend = has_c and "c" or "lua" })

  local x = torch.randn(128, { dtype = torch.float64 }):abs():add(1)
  local y = torch.randn(128, { dtype = torch.float64 }):abs()
  local output = fused(x, y)
  assert_dtype(output, "float64")
  assert_true(output:allclose((x * y + x):sqrt(), 1e-10, 1e-10))
end)

test("fused non-contiguous inputs", function()
  local fused = torch.fuse(function(x, y)
    return x + y
  end, { backend = has_c and "c" or "lua" })

  local matrix = torch.randn(8, 8):t()
  local other = torch.randn(8, 8)
  local output = fused(matrix, other)
  assert_true(output:allclose(matrix + other, 1e-5, 1e-5))
end)

test("fused into reuses the output buffer", function()
  local fused = torch.fuse(function(x, y)
    return (x * y):relu()
  end, { backend = has_c and "c" or "lua" })

  local x = torch.randn(256)
  local y = torch.randn(256)
  local buffer = torch.empty(256)
  local returned = fused:into(buffer, x, y)
  assert_true(returned == buffer)
  assert_true(buffer:allclose((x * y):relu(), 1e-5, 1e-5))
end)

test("fused into validates the output buffer", function()
  local fused = torch.fuse(function(x, y)
    return x + y
  end, { backend = "lua" })
  local x = torch.randn(4, 4)
  local y = torch.randn(4, 4)

  assert_error(function()
    fused:into(torch.empty(16), x, y)
  end, "shape")
  assert_error(function()
    fused:into(torch.empty(4, 4, { dtype = torch.float64 }), x, y)
  end, "dtype")
  assert_error(function()
    fused:into(torch.zeros(4, 4):t(), x, y)
  end, "contiguous")
  assert_error(function()
    fused:into(torch.empty(4, 4, { requires_grad = true }), x, y)
  end, "grad")
end)

test("fused autograd falls back to eager", function()
  local fused = torch.fuse(function(x, y)
    return x * y
  end)
  local x = torch.randn(8, { requires_grad = true })
  local y = torch.randn(8)
  local output = fused(x, y)
  assert_true(output:requires_grad())
  output:sum():backward()
  assert_true(x:grad() ~= nil)
  assert_true(x:grad():allclose(y, 1e-6, 1e-6))
end)

test("fused unsupported operations fall back", function()
  local fused = torch.fuse(function(x)
    return x:sum()
  end)
  local x = torch.randn(16)
  assert_near(fused(x):item(), x:sum():item(), 1e-5)
  assert_true(fused.last_error ~= nil)
end)

test("fused shape mismatch broadcasts through the fused kernel", function()
  local fused = torch.fuse(function(x, y)
    return x + y
  end)
  local x = torch.randn(8, 1)
  local y = torch.randn(1, 8)
  local output = fused(x, y)
  assert_shape(output, { 8, 8 })
  assert_true(output:allclose(x + y, 1e-5, 1e-5))
  assert_true(next(fused.kernels) ~= nil, "expected a fused broadcast kernel")
end)

test("fused broadcasting matches eager", function()
  for _, backend in ipairs(has_c and { "lua", "c" } or { "lua" }) do
    local cases = {
      { { 16, 8 }, { 8 } },
      { { 16, 8 }, { 16, 1 } },
      { { 2, 3, 4 }, { 4 } },
      { { 8, 1 }, { 1, 8 } },
    }
    for _, case in ipairs(cases) do
      local fused = torch.fuse(function(x, y)
        return (x * y + 1):relu()
      end, { backend = backend })
      local x = torch.randn(unpack(case[1]))
      local y = torch.randn(unpack(case[2]))

      local output = fused(x, y)
      local expected = (x * y + 1):relu()
      assert_shape(output, expected:sizes())
      assert_true(output:allclose(expected, 1e-4, 1e-4),
        "backend " .. backend .. " broadcast mismatch")
      local kernel = next(fused.kernels)
      assert_true(kernel ~= nil, "expected a fused kernel")
      assert_eq(fused.kernels[kernel].kind, backend)
    end
  end
end)

test("fused broadcasting accepts 0-dim tensor inputs", function()
  for _, backend in ipairs(has_c and { "lua", "c" } or { "lua" }) do
    local fused = torch.fuse(function(x, y)
      return x + y * 2
    end, { backend = backend })
    local x = torch.randn(4, 5)
    local y = torch.tensor(2.5)
    assert_true(fused(x, y):allclose(x + y * 2, 1e-5, 1e-5),
      "backend " .. backend .. " 0-dim mismatch")
  end
end)

test("fused into accepts a broadcast output", function()
  local fused = torch.fuse(function(x, y)
    return x * y
  end, { backend = has_c and "c" or "lua" })
  local x = torch.randn(16, 8)
  local row = torch.randn(8)
  local buffer = torch.empty(16, 8)
  local returned = fused:into(buffer, x, row)
  assert_true(returned == buffer)
  assert_true(buffer:allclose(x * row, 1e-5, 1e-5))
  assert_error(function()
    fused:into(torch.empty(16), x, row)
  end, "shape")
end)

test("fused incompatible shapes raise like eager", function()
  local fused = torch.fuse(function(x, y)
    return x + y
  end, { backend = "lua" })
  local x = torch.randn(16, 8)
  local y = torch.randn(16)
  assert_error(function()
    fused(x, y)
  end)
  assert_error(function()
    local _ = x + y
  end)
end)

test("fused broadcast kernels are cached per layout", function()
  if not has_c then
    return
  end
  local ffi = require("ffi")
  ffi.cdef[[
    int setenv(const char* name, const char* value, int overwrite);
    int unsetenv(const char* name);
  ]]
  local previous = os.getenv("LUATORCH_CACHE")
  local directory = os.tmpname()
  os.remove(directory)
  os.execute("mkdir -p '" .. directory .. "'")
  ffi.C.setenv("LUATORCH_CACHE", directory, 1)

  local ok, err = pcall(function()
    local expression = function(x, y)
      return x + y
    end
    local x = torch.randn(16, 8)
    local row = torch.randn(8)
    local before_compiles, before_loads =
      fusec.stats.compiles, fusec.stats.loads

    local first = torch.fuse(expression, { backend = "c" })
    first(x, row)
    assert_eq(fusec.stats.compiles, before_compiles + 1)
    assert_eq(fusec.stats.loads, before_loads)

    first(x, row)
    assert_eq(fusec.stats.compiles, before_compiles + 1)
    assert_eq(fusec.stats.loads, before_loads)

    local second = torch.fuse(expression, { backend = "c" })
    second(x, row)
    assert_eq(fusec.stats.compiles, before_compiles + 1)
    assert_eq(fusec.stats.loads, before_loads + 1)

    local column = torch.randn(16, 1)
    local third = torch.fuse(expression, { backend = "c" })
    third(x, column)
    assert_eq(fusec.stats.compiles, before_compiles + 2)
    assert_eq(fusec.stats.loads, before_loads + 1)
  end)

  os.execute("rm -rf '" .. directory .. "'")
  if previous ~= nil then
    ffi.C.setenv("LUATORCH_CACHE", previous, 1)
  else
    ffi.C.unsetenv("LUATORCH_CACHE")
  end
  if not ok then
    error(err, 0)
  end
end)

test("fused callable handles changing shapes", function()
  local fused = torch.fuse(function(x)
    return x * 2 + 1
  end, { backend = has_c and "c" or "lua" })
  local first = fused(torch.randn(10))
  local second = fused(torch.randn(1000))
  assert_shape(first, { 10 })
  assert_shape(second, { 1000 })
end)

test("fused reuses one instance across dtype and shape patterns", function()
  for _, backend in ipairs(has_c and { "lua", "c" } or { "lua" }) do
    local fused = torch.fuse(function(a, b, c)
      return (a * b + c):relu()
    end, { backend = backend })

    local a = torch.randn(4, 8)
    local b = torch.randn(4, 8)
    local c = torch.randn(4, 8)
    assert_true(fused(a, b, c):allclose((a * b + c):relu(), 1e-4, 1e-4),
      backend .. " float32 shape A mismatch")

    local a64 = a:to(torch.float64)
    local b64 = b:to(torch.float64)
    local c64 = c:to(torch.float64)
    local output64 = fused(a64, b64, c64)
    assert_dtype(output64, "float64")
    assert_true(output64:allclose((a64 * b64 + c64):relu(), 1e-9, 1e-9),
      backend .. " float64 mismatch")

    local x = torch.randn(16)
    local y = torch.randn(16)
    local z = torch.randn(16)
    local short = fused(x, y, z)
    assert_shape(short, { 16 })
    assert_true(short:allclose((x * y + z):relu(), 1e-4, 1e-4),
      backend .. " float32 shape B mismatch")

    -- The first entry must still be valid after the shape and dtype changes.
    assert_true(fused(a, b, c):allclose((a * b + c):relu(), 1e-4, 1e-4),
      backend .. " float32 shape A after reuse mismatch")
    assert_true(next(fused.kernels) ~= nil, "expected fused kernels")
  end
end)

test("fused backend option validation", function()
  assert_error(function()
    torch.fuse(function(x) return x end, { backend = "nope" })
  end, "backend")
  assert_error(function()
    torch.fuse(42)
  end, "function")
end)

test("fused toString", function()
  local fused = torch.fuse(function(x) return x + 1 end, { backend = "lua" })
  fused(torch.randn(4))
  assert_true(tostring(fused):find("Fused", 1, true) ~= nil)
end)
