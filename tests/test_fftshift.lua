local torch = require("torch")

test("fftshift/ifftshift round-trip even and odd lengths", function()
  local even = torch.tensor({ 1, 2, 3, 4 })
  local shifted = torch.fft.fftshift(even)
  assert_eq(shifted:totable(), { 3, 4, 1, 2 })
  assert_eq(torch.fft.ifftshift(shifted):totable(), { 1, 2, 3, 4 })
  local odd = torch.tensor({ 1, 2, 3, 4, 5 })
  assert_eq(torch.fft.ifftshift(torch.fft.fftshift(odd)):totable(),
    { 1, 2, 3, 4, 5 })
end)

test("fftshift handles a dimension table and complex tensors", function()
  local matrix = torch.tensor({ { 1, 2 }, { 3, 4 } })
  local shifted = torch.fft.fftshift(matrix, 1)
  assert_eq(shifted:totable(), { { 3, 4 }, { 1, 2 } })
  local complex = torch.complex(matrix, matrix:mul(-1))
  local shifted_complex = torch.fft.fftshift(complex, 2)
  assert_true(shifted_complex:real():allclose(
    torch.tensor({ { 2, 1 }, { 4, 3 } }), 0))
end)
