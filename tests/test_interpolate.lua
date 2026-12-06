-- Functional interpolation: F.interpolate / torch.interpolate and nn.Upsample.

local torch = require("torch")
local nn = require("torch.nn")
local F = require("torch.nn.functional")

test("F.interpolate nearest 1-D follows scale and size mappings", function()
  local input = torch.tensor({{{0, 10, 20}}}, {dtype = torch.float64})
  local scaled = F.interpolate(input, {scale_factor = 2.0})
  assert_shape(scaled, {1, 1, 6})
  assert_eq(scaled:totable(), {{{0, 0, 10, 10, 20, 20}}})

  local fractional = F.interpolate(input, {scale_factor = 1.6})
  assert_shape(fractional, {1, 1, 4})
  assert_eq(fractional:totable(), {{{0, 0, 10, 10}}})

  assert_eq(F.interpolate(input, {size = 4}):totable(), {{{0, 0, 10, 20}}})
  assert_eq(F.interpolate(input, {size = {4}}):totable(), {{{0, 0, 10, 20}}})

  -- recompute_scale_factor drops the user scale and lets the kernel derive
  -- its own from the integer output size.
  assert_eq(F.interpolate(input, {
    scale_factor = 1.6, recompute_scale_factor = true,
  }):totable(), {{{0, 0, 10, 20}}})
end)

test("F.interpolate nearest 2-D repeats each cell", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local output = F.interpolate(input, {scale_factor = 2})
  assert_shape(output, {1, 1, 4, 4})
  assert_eq(output:totable(), {{
    {
      {1, 1, 2, 2},
      {1, 1, 2, 2},
      {3, 3, 4, 4},
      {3, 3, 4, 4},
    },
  }})
end)

test("F.interpolate nearest 3-D repeats each cell", function()
  local input = torch.arange(1, 9):reshape(1, 1, 2, 2, 2)
    :to(torch.float64)
  local output = F.interpolate(input, {scale_factor = 2})
  assert_shape(output, {1, 1, 4, 4, 4})
  local flat = output:reshape(-1):totable()
  assert_eq(flat[1], 1)
  assert_eq(flat[2], 1)
  assert_eq(flat[3], 2)
  assert_eq(flat[4], 2)
  assert_eq(flat[#flat], 8)
end)

test("F.interpolate bilinear matches align_corners mappings", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})

  local false_aligned = F.interpolate(input, {size = {4, 4}, mode = "bilinear"})
  assert_shape(false_aligned, {1, 1, 4, 4})
  assert_near(false_aligned:totable(), {{
    {
      {1.00, 1.25, 1.75, 2.00},
      {1.50, 1.75, 2.25, 2.50},
      {2.50, 2.75, 3.25, 3.50},
      {3.00, 3.25, 3.75, 4.00},
    },
  }}, 1e-6)

  local true_aligned = F.interpolate(input, {
    size = {4, 4}, mode = "bilinear", align_corners = true,
  })
  assert_near(true_aligned:totable(), {{
    {
      {1.000000, 1.333333, 1.666667, 2.000000},
      {1.666667, 2.000000, 2.333333, 2.666667},
      {2.333333, 2.666667, 3.000000, 3.333333},
      {3.000000, 3.333333, 3.666667, 4.000000},
    },
  }}, 1e-6)
end)

test("F.interpolate bilinear accepts a scale factor table", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local output = F.interpolate(input, {
    scale_factor = {2, 2}, mode = "bilinear",
  })
  assert_shape(output, {1, 1, 4, 4})
  assert_near(output:totable(), {{
    {
      {1.00, 1.25, 1.75, 2.00},
      {1.50, 1.75, 2.25, 2.50},
      {2.50, 2.75, 3.25, 3.50},
      {3.00, 3.25, 3.75, 4.00},
    },
  }}, 1e-6)
end)

test("F.interpolate linear 1-D interpolates along width", function()
  local input = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local output = F.interpolate(input, {
    size = 3, mode = "linear", align_corners = true,
  })
  assert_shape(output, {1, 1, 3})
  assert_near(output:totable(), {{{1, 1.5, 2}}}, 1e-6)
end)

test("F.interpolate trilinear maps its ramp linearly", function()
  local input = torch.arange(1, 9):reshape(1, 1, 2, 2, 2)
    :to(torch.float64)
  local output = F.interpolate(input, {
    size = {3, 3, 3}, mode = "trilinear", align_corners = true,
  })
  assert_shape(output, {1, 1, 3, 3, 3})
  local expected = {}
  for d = 0, 2 do
    for h = 0, 2 do
      for w = 0, 2 do
        expected[#expected + 1] = 1 + 2 * d + h + 0.5 * w
      end
    end
  end
  assert_near(output:reshape(-1):totable(), expected, 1e-6)
end)

test("F.interpolate bicubic keeps corners and stays finite", function()
  local input = torch.arange(1, 17):reshape(1, 1, 4, 4):to(torch.float64)
  local output = F.interpolate(input, {
    size = {8, 8}, mode = "bicubic", align_corners = true,
  })
  assert_shape(output, {1, 1, 8, 8})
  assert_true(output:isfinite():all():item() ~= false)
  local grid = output:select(1, 1):select(1, 1):totable()
  assert_near(grid[1][1], 1, 1e-6)
  assert_near(grid[1][8], 4, 1e-6)
  assert_near(grid[8][8], 16, 1e-6)
end)

test("F.interpolate is differentiable", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}},
    {dtype = torch.float64}):requires_grad_(true)
  F.interpolate(input, {size = {4, 4}, mode = "bilinear"}):sum():backward()
  assert_eq(input:grad():totable(), {{{
    {4, 4},
    {4, 4},
  }}})
end)

test("F.interpolate validates size and scale_factor", function()
  local input = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  assert_error(function()
    F.interpolate(input, {size = 4, scale_factor = 2})
  end, "only one of size or scale_factor")
  assert_error(function()
    F.interpolate(input, {})
  end, "either size or scale_factor")
  assert_error(function()
    F.interpolate(input, {size = {4, 4}})
  end, "same number of spatial dimensions")
  assert_error(function()
    F.interpolate(input, {scale_factor = {2, 2}})
  end, "same number of spatial dimensions")
  assert_error(function()
    F.interpolate(input, {size = 4.5})
  end, "size entries must be integers")
  assert_error(function()
    F.interpolate(input, {scale_factor = {true}})
  end, "scale_factor entries must be numbers")
end)

test("F.interpolate validates mode, align_corners and recompute", function()
  local input1d = torch.tensor({{{1, 2}}}, {dtype = torch.float64})
  local input2d = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local input3d = torch.arange(1, 9):reshape(1, 1, 2, 2, 2)
    :to(torch.float64)

  assert_error(function()
    F.interpolate(input1d, {size = 4, align_corners = true})
  end, "align_corners option can only be set")
  assert_error(function()
    F.interpolate(input1d, {size = 4, recompute_scale_factor = true})
  end, "recompute_scale_factor is not meaningful")
  assert_error(function()
    F.interpolate(input1d, {size = 4, mode = "bogus"})
  end, "unsupported mode")
  assert_error(function()
    F.interpolate(input1d, {size = 4, mode = "bilinear"})
  end, "bilinear mode expects")
  assert_error(function()
    F.interpolate(input2d, {size = 4, mode = "linear"})
  end, "linear mode expects")
  assert_error(function()
    F.interpolate(input2d, {size = 4, mode = "trilinear"})
  end, "trilinear mode expects")
  assert_error(function()
    F.interpolate(input1d, {size = 4, mode = "area"})
  end, "not supported")
  assert_error(function()
    F.interpolate(input1d, {size = 4, antialias = true})
  end, "antialias is not supported")

  assert_error(function()
    F.interpolate(torch.tensor({{1, 2}}, {dtype = torch.float64}),
      {size = 4})
  end, "nearest mode expects")
  assert_shape(F.interpolate(input3d, {size = 4, mode = "nearest"}),
    {1, 1, 4, 4, 4})
end)

test("torch.interpolate aliases F.interpolate", function()
  local input = torch.tensor({{{0, 10, 20}}}, {dtype = torch.float64})
  assert_eq(torch.interpolate(input, {scale_factor = 2}):totable(),
    {{{0, 0, 10, 10, 20, 20}}})
end)

test("nn.Upsample delegates to F.interpolate", function()
  local input = torch.tensor({{{{1, 2}, {3, 4}}}}, {dtype = torch.float64})
  local module = nn.Upsample({
    size = {4, 4}, mode = "bilinear", align_corners = false,
  })
  assert_eq(module.size, {4, 4})
  assert_eq(module.mode, "bilinear")
  assert_eq(module.align_corners, false)
  assert_eq(module.scale_factor, nil)
  assert_eq(#module:parameters(), 0)
  assert_eq(next(module:state_dict()), nil)
  assert_eq(module:forward(input):totable(),
    F.interpolate(input, {size = {4, 4}, mode = "bilinear"}):totable())

  local scaled = nn.Upsample({scale_factor = 2})
  assert_eq(scaled.mode, "nearest")
  assert_eq(scaled:forward(input):totable(),
    F.interpolate(input, {scale_factor = 2}):totable())
end)
