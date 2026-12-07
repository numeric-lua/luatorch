local torch = require("torch")
local nn = require("torch.nn")

test("torch.fuse accepts callable modules", function()
  local cell = nn.Linear(3, 3)
  local fused = torch.fuse(cell)
  local input = torch.randn(4, 3)
  assert_true(fused(input):allclose(cell(input), 1e-5))
end)

test("differentiable fuse.train supports second-order gradients", function()
  local fused = torch.fuse.train(function(x) return x * x end,
    { differentiable = true })
  local x = torch.tensor({ 2.0, 3.0 }):requires_grad_()
  local y = fused(x)
  local gradient = torch.autograd.grad(y, { x }, torch.ones(2),
    { create_graph = true })
  assert_true(gradient[1]:requires_grad())
  local second = torch.autograd.grad(gradient[1], { x }, torch.ones(2))
  assert_eq(second[1]:totable(), { 2, 2 })
  assert_error(function()
    torch.fuse.train(function(v) return v end, { differentiable = 1 })
  end, "boolean")
end)
