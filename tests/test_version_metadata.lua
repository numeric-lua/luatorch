local torch = require("torch")

test("version, ABI and build metadata", function()
  assert_true(torch.version_info.major >= 0)
  assert_true(torch.version_info.minor >= 0)
  assert_eq(torch.get_abi_version(), "1")
  local build = torch.build_info()
  assert_eq(build.backend, "libtorch/ATen")
  assert_eq(build.cuda, false)
  assert_eq(build.mkl, true)
  assert_true(type(build.cpu_capability) == "string")
end)

test("ABI check rejects a Lua/shim mismatch", function()
  assert_true(torch.check_abi())
  local saved = torch.abi_version
  torch.abi_version = "999"
  assert_error(function() torch.check_abi() end, "mismatch")
  torch.abi_version = saved
end)

test("build_info includes library versions", function()
  local build = torch.build_info()
  assert_true(type(build.mkl_version) == "string")
  assert_true(type(build.mkldnn_version) == "string")
  assert_true(type(build.openmp_version) == "string")
  assert_true(#build.cxx_flags > 0)
end)
