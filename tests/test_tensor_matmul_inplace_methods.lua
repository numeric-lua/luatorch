-- Tensor:vdot and in-place matmul accumulation methods.

local torch = require("torch")

local function t(x)
  return torch.tensor(x, { dtype = torch.float64 })
end

test("Tensor:vdot computes vector dot product", function()
  local a, b = t({1, 2}), t({3, 4})
  assert_near(a:vdot(b):item(), 11, 1e-12)
end)

test("Tensor:addmm_ accumulates in place", function()
  local input = t({{1, 0}, {0, 1}})
  local result = input:addmm_(t({{1, 2}, {3, 4}}), t({{1, 0}, {0, 1}}))
  assert_true(result == input)
  assert_true(input:allclose(t({{2, 2}, {3, 5}})))
end)

test("Tensor:addmv_ accumulates in place", function()
  local input = t({1, 2})
  local result = input:addmv_(t({{1, 2}, {3, 4}}), t({1, 1}))
  assert_true(result == input)
  assert_true(input:allclose(t({4, 9})))
end)

test("Tensor:addbmm_ accumulates in place", function()
  local input = t({{1, 0}, {0, 1}})
  local batch1 = torch.stack({ t({{1, 0}, {0, 1}}),
    t({{1, 0}, {0, 1}}) }, 1)
  local batch2 = torch.stack({ t({{1, 0}, {0, 1}}),
    t({{1, 0}, {0, 1}}) }, 1)
  local result = input:addbmm_(batch1, batch2)
  assert_true(result == input)
  assert_true(input:allclose(t({{3, 0}, {0, 3}})))
end)

test("Tensor:baddbmm_ accumulates in place", function()
  local input = torch.stack({ t({{1, 0}, {0, 1}}),
    t({{0, 1}, {1, 0}}) }, 1)
  local batch1 = torch.stack({ t({{1, 0}, {0, 1}}),
    t({{1, 0}, {0, 1}}) }, 1)
  local batch2 = torch.stack({ t({{1, 0}, {0, 1}}),
    t({{1, 0}, {0, 1}}) }, 1)
  local result = input:baddbmm_(batch1, batch2)
  assert_true(result == input)
  assert_true(input:get(1, 1, 1) == 2)
  assert_true(input:get(2, 1, 2) == 1)
end)

test("in-place matmul methods preserve dtype", function()
  local input = t({{1, 0}, {0, 1}})
  assert_eq(input:addmm_(input, input):dtype(), "float64")
  assert_eq(t({1, 2}):vdot(t({3, 4})):dtype(), "float64")
end)

test("vdot validates tensor arguments", function()
  assert_error(function() t({1, 2}):vdot(1) end, "tensors")
end)
