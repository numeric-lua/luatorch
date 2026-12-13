-- Additional backend configuration state.

local torch = require("torch")

test("cudnn benchmark limit defaults to zero", function()
  assert_eq(torch.backends.cudnn.benchmark_limit, 0)
  torch.backends.cudnn.benchmark_limit = 10
  assert_eq(torch.backends.cudnn.benchmark_limit, 10)
  torch.backends.cudnn.benchmark_limit = 0
end)

test("mkldnn deterministic flag toggles", function()
  assert_eq(torch.backends.mkldnn.deterministic, false)
  torch.backends.mkldnn.deterministic = true
  assert_eq(torch.backends.mkldnn.deterministic, true)
  torch.backends.mkldnn.deterministic = false
end)

test("cufft plan cache exposes size and clear", function()
  local cache = torch.backends.cuda.cufft_plan_cache
  assert_eq(cache.size, 0)
  assert_eq(cache.max_size, 4096)
  cache.size = 5
  cache.clear()
  assert_eq(cache.size, 0)
end)

test("preferred linalg library round-trips", function()
  assert_eq(torch.backends.cuda.preferred_linalg_library(), "default")
  assert_eq(torch.backends.cuda.preferred_linalg_library("magma"), "magma")
  assert_eq(torch.backends.cuda.preferred_linalg_library(), "magma")
  torch.backends.cuda.preferred_linalg_library("default")
end)

test("preferred blas library round-trips", function()
  assert_eq(torch.backends.cuda.preferred_blas_library(), "default")
  torch.backends.cuda.preferred_blas_library("cublaslt")
  assert_eq(torch.backends.cuda.preferred_blas_library(), "cublaslt")
  torch.backends.cuda.preferred_blas_library("default")
end)

test("library preferences are independent", function()
  torch.backends.cuda.preferred_linalg_library("magma")
  torch.backends.cuda.preferred_blas_library("cublas")
  assert_eq(torch.backends.cuda.preferred_linalg_library(), "magma")
  assert_eq(torch.backends.cuda.preferred_blas_library(), "cublas")
  torch.backends.cuda.preferred_linalg_library("default")
  torch.backends.cuda.preferred_blas_library("default")
end)

test("new backend fields have expected types", function()
  assert_eq(type(torch.backends.cudnn.benchmark_limit), "number")
  assert_eq(type(torch.backends.mkldnn.deterministic), "boolean")
  assert_eq(type(torch.backends.cuda.cufft_plan_cache.clear), "function")
  assert_eq(type(torch.backends.cuda.preferred_linalg_library()), "string")
end)
