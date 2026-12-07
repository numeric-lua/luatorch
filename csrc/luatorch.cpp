/*
 * luatorch C shim implementation.
 *
 * Everything in this file is plain C-compatible at the ABI level; the
 * at::Tensor handles are heap-allocated and owned by the caller (Lua's
 * GC, via ffi.gc).  Each entry point catches C++ exceptions and turns
 * them into messages retrievable with lt_last_error().
 */
#include "luatorch.h"

#include <ATen/ATen.h>
#include <ATen/ops/_make_dual.h>
#include <ATen/cpu/FlushDenormal.h>
#include <ATen/Parallel.h>
#include <ATen/Version.h>
#include <ATen/ops/col2im.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/serialize.h>
#include <ATen/ops/_unpack_dual.h>
#include <ATen/ops/fft_fft.h>
#include <ATen/ops/linalg_eig.h>
#include <ATen/ops/linalg_eigvals.h>
#include <ATen/ops/fft_ifft.h>
#include <ATen/ops/fft_irfft.h>
#include <ATen/ops/fft_rfft.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/pad.h>
#include <ATen/ops/special_bessel_j0.h>
#include <ATen/ops/special_bessel_j1.h>
#include <ATen/ops/special_bessel_y0.h>
#include <ATen/ops/special_bessel_y1.h>
#include <ATen/ops/special_i0e.h>
#include <ATen/ops/special_i1.h>
#include <ATen/ops/special_i1e.h>
#include <ATen/ops/special_log_ndtr.h>
#include <ATen/ops/special_modified_bessel_k0.h>
#include <ATen/ops/special_modified_bessel_k1.h>
#include <ATen/ops/special_ndtr.h>
#include <ATen/ops/special_ndtri.h>
#include <ATen/ops/special_spherical_bessel_j0.h>
#include <ATen/ops/upsample_bicubic2d.h>
#include <ATen/ops/upsample_bilinear2d.h>
#include <ATen/ops/upsample_linear1d.h>
#include <ATen/ops/upsample_nearest1d.h>
#include <ATen/ops/upsample_nearest2d.h>
#include <ATen/ops/upsample_nearest3d.h>
#include <ATen/ops/upsample_trilinear3d.h>
#include <ATen/Parallel.h>
#include <c10/util/Logging.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/autograd.h>
#include <optional>
#include <limits>
#include <algorithm>
#include <random>

extern "C" {
void lt_log_softmax_f32(
    const float*, float*, int64_t, int64_t);
void lt_log_softmax_f64(
    const double*, double*, int64_t, int64_t);
void lt_log_softmax_backward_f32(
    const float*, const float*, float*, int64_t, int64_t);
void lt_log_softmax_backward_f64(
    const double*, const double*, double*, int64_t, int64_t);
void lt_cross_entropy_backward_f32(
    const float*, const int64_t*, float*, double, int64_t, int64_t);
void lt_cross_entropy_backward_f64(
    const double*, const int64_t*, double*, double, int64_t, int64_t);
void lt_softmax_f32(const float*, float*, int64_t, int64_t);
void lt_softmax_f64(const double*, double*, int64_t, int64_t);
void lt_softmax_backward_f32(
    const float*, const float*, float*, int64_t, int64_t);
void lt_softmax_backward_f64(
    const double*, const double*, double*, int64_t, int64_t);
}
#include <torch/serialize.h>
#include <torch/version.h>

#include <cmath>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// libtorch is built with GCC.  Clang mangles the dependent enable_if template
// argument of at::TensorBase::const_data_ptr<T>() differently from GCC, so a
// Clang-compiled shim leaves an undefined symbol that only fails when that
// code path first runs.  Read through the non-template void* overload instead;
// it has one stable C++ mangling and is exported by libtorch_cpu.
template <typename T>
inline const T* tensor_const_ptr(const at::Tensor& tensor) {
  return static_cast<const T*>(tensor.const_data_ptr());
}

struct lt_tensor {
  at::Tensor t;
};

namespace {

thread_local std::string g_last_error;

// c10::Error normally unwinds the C++ stack to build an error backtrace.  When
// the throw happens under LuaJIT's JIT-compiled frames, _Unwind_Backtrace can
// abort because those frames are not unwindable.  We do not expose the C++
// backtrace to users anyway (the message and source location are kept), so
// install an empty stack-trace fetcher before any ATen call can throw.
struct StackTraceSilencer {
  StackTraceSilencer() {
    // There are two fetcher overloads; disable both.  The lazy Backtrace
    // overload is the one used while constructing c10::Error.
    c10::SetStackTraceFetcher([]() -> c10::Backtrace { return nullptr; });
    c10::SetStackTraceFetcher([]() { return std::string(); });
  }
};

const StackTraceSilencer g_stacktrace_silencer;

void clear_error() {
  g_last_error.clear();
}

void set_error(const std::string& message) {
  g_last_error = message;
}

void set_error(const std::exception& error) {
  g_last_error = error.what();
}

at::ScalarType to_scalar_type(int dtype) {
  switch (dtype) {
    case LT_DTYPE_F32:  return at::kFloat;
    case LT_DTYPE_F64:  return at::kDouble;
    case LT_DTYPE_I64:  return at::kLong;
    case LT_DTYPE_I32:  return at::kInt;
    case LT_DTYPE_I16:  return at::kShort;
    case LT_DTYPE_I8:   return at::kChar;
    case LT_DTYPE_U8:   return at::kByte;
    case LT_DTYPE_BOOL: return at::kBool;
    case LT_DTYPE_F16:  return at::kHalf;
    case LT_DTYPE_C64:  return at::kComplexFloat;
    case LT_DTYPE_C128: return at::kComplexDouble;
    default:
      throw std::runtime_error("unknown dtype id " + std::to_string(dtype));
  }
}

int from_scalar_type(at::ScalarType type) {
  switch (type) {
    case at::kFloat:  return LT_DTYPE_F32;
    case at::kDouble: return LT_DTYPE_F64;
    case at::kLong:   return LT_DTYPE_I64;
    case at::kInt:    return LT_DTYPE_I32;
    case at::kShort:  return LT_DTYPE_I16;
    case at::kChar:   return LT_DTYPE_I8;
    case at::kByte:   return LT_DTYPE_U8;
    case at::kBool:   return LT_DTYPE_BOOL;
    case at::kHalf:   return LT_DTYPE_F16;
    case at::kComplexFloat:  return LT_DTYPE_C64;
    case at::kComplexDouble: return LT_DTYPE_C128;
    default:
      throw std::runtime_error(
          std::string("unsupported scalar type: ") +
          c10::toString(type));
  }
}

at::TensorOptions make_options(int dtype) {
  return at::TensorOptions().dtype(to_scalar_type(dtype));
}

std::vector<int64_t> make_shape(int64_t ndim, const int64_t* sizes) {
  if (ndim < 0) {
    throw std::runtime_error("rank must be non-negative");
  }
  if (ndim > 0 && sizes == nullptr) {
    throw std::runtime_error("null shape pointer");
  }
  std::vector<int64_t> shape;
  shape.reserve(static_cast<size_t>(ndim));
  for (int64_t i = 0; i < ndim; ++i) {
    shape.push_back(sizes[i]);
  }
  return shape;
}

int64_t resolve_dim(int64_t dim, int64_t ndim, const char* what) {
  int64_t d = dim;
  if (d < 0) {
    d += ndim;
  }
  if (d < 0 || d >= ndim) {
    throw std::runtime_error(
        std::string(what) + ": dimension " + std::to_string(dim) +
        " out of range for tensor with " + std::to_string(ndim) + " dims");
  }
  return d;
}

int64_t resolve_index(int64_t index, int64_t size, const char* what) {
  int64_t i = index;
  if (i < 0) {
    i += size;
  }
  if (i < 0 || i >= size) {
    throw std::runtime_error(
        std::string(what) + ": index " + std::to_string(index) +
        " out of range for size " + std::to_string(size));
  }
  return i;
}

std::vector<int64_t> all_dims(int64_t ndim) {
  std::vector<int64_t> dims(static_cast<size_t>(ndim));
  for (int64_t i = 0; i < ndim; ++i) {
    dims[static_cast<size_t>(i)] = i;
  }
  return dims;
}

std::vector<int64_t> resolve_dims(
    const int64_t* dims, int64_t ndim, int64_t rank, const char* what) {
  if (dims == nullptr) {
    throw std::runtime_error(std::string(what) + ": null dims pointer");
  }
  if (ndim <= 0) {
    throw std::runtime_error(std::string(what) +
                             ": dim table must not be empty");
  }
  std::vector<int64_t> resolved;
  resolved.reserve(static_cast<size_t>(ndim));
  for (int64_t i = 0; i < ndim; ++i) {
    int64_t d = resolve_dim(dims[i], rank, what);
    if (std::find(resolved.begin(), resolved.end(), d) != resolved.end()) {
      throw std::runtime_error(std::string(what) +
                               ": dim table must not repeat dimensions");
    }
    resolved.push_back(d);
  }
  std::sort(resolved.begin(), resolved.end());
  return resolved;
}

lt_tensor* wrap(at::Tensor tensor) {
  auto* handle = new lt_tensor();
  handle->t = std::move(tensor);
  return handle;
}

// ATen's upsample kernels take an optional per-dimension scale factor.  When
// present, it is used directly for coordinate mapping; when absent, ATen
// derives it from the input and output sizes.
std::optional<double> optional_scale(int has_scale, double scale) {
  if (!has_scale) {
    return std::nullopt;
  }
  return scale;
}

// Lua only has doubles, but users expect `long_tensor + 1` to stay integral.
// When the tensor is integral and the value is a whole number, build an
// integer Scalar so ATen does not promote the result to float.
at::Scalar scalar_for(const at::Tensor& tensor, double value) {
  switch (tensor.scalar_type()) {
    case at::kLong:
    case at::kInt:
    case at::kShort:
    case at::kChar:
    case at::kByte:
    case at::kBool:
      if (std::isfinite(value) && value == std::floor(value)) {
        return at::Scalar(static_cast<int64_t>(value));
      }
      break;
    default:
      break;
  }
  return at::Scalar(value);
}

at::Tensor scalar_like(const at::Tensor& like, double value) {
  switch (like.scalar_type()) {
    case at::kBool:
      return at::scalar_tensor(at::Scalar(value != 0.0), like.options());
    case at::kLong:
      return at::scalar_tensor(at::Scalar(static_cast<int64_t>(value)), like.options());
    case at::kInt:
      return at::scalar_tensor(at::Scalar(static_cast<int32_t>(value)), like.options());
    case at::kShort:
      return at::scalar_tensor(at::Scalar(static_cast<int16_t>(value)), like.options());
    case at::kChar:
      return at::scalar_tensor(at::Scalar(static_cast<int8_t>(value)), like.options());
    case at::kByte:
      return at::scalar_tensor(at::Scalar(static_cast<uint8_t>(value)), like.options());
    default:
      return at::scalar_tensor(at::Scalar(value), like.options());
  }
}

at::Tensor item_prefix(const at::Tensor& tensor, int64_t ndim, const int64_t* index) {
  if (ndim != tensor.dim()) {
    throw std::runtime_error(
        "expected " + std::to_string(tensor.dim()) + " indices, got " +
        std::to_string(ndim));
  }
  at::Tensor view = tensor;
  for (int64_t i = 0; i < ndim; ++i) {
    int64_t idx = resolve_index(index[i], view.size(0), "index");
    view = view.select(0, idx);
  }
  return view;
}

at::Tensor variance_impl(
    const at::Tensor& tensor,
    int64_t dim,
    bool keepdim,
    bool unbiased) {
  if (dim == LT_ALL_DIMS) {
    at::Tensor flat = tensor.flatten();
    at::Tensor mean = flat.mean();
    at::Tensor diff = flat - mean;
    at::Tensor value = (diff * diff).sum();
    int64_t n = flat.numel();
    if (n == 0) {
      return at::full_like(value, std::numeric_limits<double>::quiet_NaN());
    }
    value = unbiased ? value / (n - 1) : value / n;
    if (keepdim) {
      value = value.reshape(std::vector<int64_t>(static_cast<size_t>(tensor.dim()), 1));
    }
    return value;
  }
  int64_t d = resolve_dim(dim, tensor.dim(), "var");
  at::Tensor mean = tensor.mean(at::IntArrayRef(&d, 1), true);
  at::Tensor diff = tensor - mean;
  at::Tensor value = (diff * diff).sum(at::IntArrayRef(&d, 1), true);
  if (!keepdim) {
    value = value.squeeze(d);
  }
  int64_t n = tensor.size(d);
  if (n == 0) {
    return at::full_like(value, std::numeric_limits<double>::quiet_NaN());
  }
  value = unbiased ? value / (n - 1) : value / n;
  return value;
}

at::Tensor variance_dims_impl(
    const at::Tensor& tensor,
    const std::vector<int64_t>& dims,
    bool keepdim,
    bool unbiased) {
  if (dims.size() == 1) {
    return variance_impl(tensor, dims[0], keepdim, unbiased);
  }
  at::Tensor mean = tensor.mean(dims, true);
  at::Tensor diff = tensor - mean;
  at::Tensor value = (diff * diff).sum(dims, true);
  if (!keepdim) {
    for (size_t i = dims.size(); i-- > 0;) {
      value = value.squeeze(dims[i]);
    }
  }
  int64_t n = 1;
  for (int64_t d : dims) {
    n *= tensor.size(d);
  }
  if (n == 0) {
    return at::full_like(value, std::numeric_limits<double>::quiet_NaN());
  }
  return unbiased ? value / (n - 1) : value / n;
}

at::Tensor prod_dims_impl(
    const at::Tensor& tensor,
    const std::vector<int64_t>& dims,
    bool keepdim) {
  at::Tensor value = tensor;
  for (size_t i = dims.size(); i-- > 0;) {
    value = value.prod(dims[i], keepdim);
  }
  return value;
}

at::Tensor norm_impl(
    const at::Tensor& tensor,
    double p,
    int64_t dim,
    bool keepdim) {
  at::Tensor values = tensor.abs();
  if (std::isinf(p)) {
    if (p < 0) {
      throw std::runtime_error("norm: infinite p with negative sign is not supported");
    }
    if (dim == LT_ALL_DIMS) {
      return values.max();
    }
    int64_t d = resolve_dim(dim, tensor.dim(), "norm");
    return std::get<0>(values.max(d, keepdim));
  }
  if (p == 0.0) {
    at::Tensor nz = values.ne(0).to(tensor.scalar_type());
    if (dim == LT_ALL_DIMS) {
      return nz.sum();
    }
    int64_t d = resolve_dim(dim, tensor.dim(), "norm");
    return nz.sum(at::IntArrayRef(&d, 1), keepdim);
  }
  if (p < 0.0) {
    throw std::runtime_error("norm: negative p is not supported");
  }
  at::Tensor powered = values.pow(p);
  if (dim == LT_ALL_DIMS) {
    return powered.sum().pow(1.0 / p);
  }
  int64_t d = resolve_dim(dim, tensor.dim(), "norm");
  return powered.sum(at::IntArrayRef(&d, 1), keepdim).pow(1.0 / p);
}

#define LT_CATCH_NULL                                  \
  catch (const std::exception& error) {                \
    set_error(error);                                  \
    return nullptr;                                    \
  }                                                    \
  catch (...) {                                        \
    set_error("unknown native error");                 \
    return nullptr;                                    \
  }

#define LT_CATCH_INT                                   \
  catch (const std::exception& error) {                \
    set_error(error);                                  \
    return 1;                                          \
  }                                                    \
  catch (...) {                                        \
    set_error("unknown native error");                 \
    return 1;                                          \
  }



}  // namespace

/* ------------------------------------------------------------------ */
/* fused optimizer updates                                             */
/* ------------------------------------------------------------------ */

namespace {

void require_optimizer_tensor(
    const at::Tensor& reference, const at::Tensor& other, const char* what) {
  if (!other.defined()) {
    return;
  }
  if (reference.scalar_type() != other.scalar_type()) {
    throw std::runtime_error(std::string(what) + ": dtype mismatch");
  }
  if (reference.dim() != other.dim()) {
    throw std::runtime_error(std::string(what) + ": rank mismatch");
  }
  for (int64_t i = 0; i < reference.dim(); ++i) {
    if (reference.size(i) != other.size(i)) {
      throw std::runtime_error(std::string(what) + ": shape mismatch");
    }
  }
  if (!reference.is_contiguous() || !other.is_contiguous()) {
    throw std::runtime_error(std::string(what) + ": tensors must be contiguous");
  }
  if (!reference.device().is_cpu() || !other.device().is_cpu()) {
    throw std::runtime_error(std::string(what) + ": CPU tensors required");
  }
}

template <typename scalar_t>
struct AdamCoefficients {
  scalar_t beta1;
  scalar_t one_minus_beta1;
  scalar_t beta2;
  scalar_t one_minus_beta2;
  scalar_t step_size;
  scalar_t inverse_bias_correction2_sqrt;
  scalar_t eps;
  scalar_t decay;
  scalar_t weight_decay;
};

// Variant flags are template parameters so each fused update has a
// branch-free inner loop; the dispatch below picks one instantiation.
template <typename scalar_t, bool HasDecay, bool Decoupled, bool Amsgrad>
void adam_step_loop(
    scalar_t* __restrict p, const scalar_t* __restrict g,
    scalar_t* __restrict m, scalar_t* __restrict v,
    scalar_t* __restrict vmax, int64_t n,
    const AdamCoefficients<scalar_t>& c) {
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && n > 20000) num_threads(threads)
  for (int64_t i = 0; i < n; ++i) {
    scalar_t parameter_value = p[i];
    scalar_t gradient_value = g[i];
    if constexpr (HasDecay) {
      if constexpr (Decoupled) {
        parameter_value *= (static_cast<scalar_t>(1) - c.decay);
      } else {
        gradient_value += c.weight_decay * parameter_value;
      }
    }
    scalar_t first_moment;
    scalar_t second_moment;
    if constexpr (HasDecay || Amsgrad) {
      first_moment = c.beta1 * m[i] + c.one_minus_beta1 * gradient_value;
      second_moment =
          c.beta2 * v[i] + c.one_minus_beta2 * gradient_value * gradient_value;
    } else {
      // Plain Adam rounds beta1*m and beta2*v before the fused multiply-add,
      // which is the order the pre-specialization build used for its
      // non-AMSGrad copy. The decay and AMSGrad instantiations keep the
      // expression above to match the other copy.
      first_moment =
          std::fma(c.one_minus_beta1, gradient_value, c.beta1 * m[i]);
      second_moment = std::fma(gradient_value,
                               c.one_minus_beta2 * gradient_value,
                               c.beta2 * v[i]);
    }
    m[i] = first_moment;
    v[i] = second_moment;
    scalar_t denominator_source = second_moment;
    if constexpr (Amsgrad) {
      if (second_moment > vmax[i]) vmax[i] = second_moment;
      denominator_source = vmax[i];
    }
    const scalar_t denominator =
        std::sqrt(denominator_source) * c.inverse_bias_correction2_sqrt +
        c.eps;
    const scalar_t update = c.step_size * first_moment / denominator;
    if constexpr (Decoupled) {
      // Round the decayed parameter first, then subtract, so the vector loop
      // reproduces the pre-specialization rounding of the decoupled path.
      parameter_value = std::fma(static_cast<scalar_t>(-1), update,
                                 parameter_value);
    } else {
      parameter_value -= update;
    }
    p[i] = parameter_value;
  }
}

template <typename scalar_t>
void adam_step_typed(
    at::Tensor& parameter, const at::Tensor& gradient,
    at::Tensor& exp_avg, at::Tensor& exp_avg_sq,
    at::Tensor* max_exp_avg_sq,
    double lr, double beta1, double beta2, double eps,
    double weight_decay, int64_t step, bool decoupled) {
  scalar_t* p = parameter.mutable_data_ptr<scalar_t>();
  const scalar_t* g = tensor_const_ptr<scalar_t>(gradient);
  scalar_t* m = exp_avg.mutable_data_ptr<scalar_t>();
  scalar_t* v = exp_avg_sq.mutable_data_ptr<scalar_t>();
  scalar_t* vmax = max_exp_avg_sq != nullptr
      ? max_exp_avg_sq->mutable_data_ptr<scalar_t>() : nullptr;
  const int64_t n = parameter.numel();

  const scalar_t bias_correction1 =
      static_cast<scalar_t>(1.0 - std::pow(beta1, static_cast<double>(step)));
  const scalar_t bias_correction2 =
      static_cast<scalar_t>(1.0 - std::pow(beta2, static_cast<double>(step)));
  const AdamCoefficients<scalar_t> coefficients{
      static_cast<scalar_t>(beta1),
      static_cast<scalar_t>(1.0 - beta1),
      static_cast<scalar_t>(beta2),
      static_cast<scalar_t>(1.0 - beta2),
      static_cast<scalar_t>(lr) / bias_correction1,
      static_cast<scalar_t>(1.0 / std::sqrt(bias_correction2)),
      static_cast<scalar_t>(eps),
      static_cast<scalar_t>(lr * weight_decay),
      static_cast<scalar_t>(weight_decay),
  };
  const bool amsgrad = vmax != nullptr;

  if (weight_decay != 0.0) {
    if (decoupled) {
      if (amsgrad) {
        adam_step_loop<scalar_t, true, true, true>(p, g, m, v, vmax, n,
                                                   coefficients);
      } else {
        adam_step_loop<scalar_t, true, true, false>(p, g, m, v, vmax, n,
                                                    coefficients);
      }
    } else if (amsgrad) {
      adam_step_loop<scalar_t, true, false, true>(p, g, m, v, vmax, n,
                                                  coefficients);
    } else {
      adam_step_loop<scalar_t, true, false, false>(p, g, m, v, vmax, n,
                                                   coefficients);
    }
  } else if (amsgrad) {
    adam_step_loop<scalar_t, false, false, true>(p, g, m, v, vmax, n,
                                                 coefficients);
  } else {
    adam_step_loop<scalar_t, false, false, false>(p, g, m, v, vmax, n,
                                                  coefficients);
  }
}

template <typename scalar_t>
struct SgdCoefficients {
  scalar_t lr;
  scalar_t momentum;
  scalar_t one_minus_dampening;
  scalar_t weight_decay;
};

template <typename scalar_t, bool HasDecay, bool Momentum, bool Nesterov,
          bool FirstStep>
void sgd_step_loop(
    scalar_t* __restrict p, const scalar_t* __restrict g,
    scalar_t* __restrict buffer, int64_t n,
    const SgdCoefficients<scalar_t>& c) {
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && n > 20000) num_threads(threads)
  for (int64_t i = 0; i < n; ++i) {
    scalar_t parameter_value = p[i];
    scalar_t gradient_value = g[i];
    if constexpr (HasDecay) {
      gradient_value += c.weight_decay * parameter_value;
    }
    if constexpr (Momentum) {
      scalar_t buffer_value;
      if constexpr (FirstStep) {
        buffer_value = gradient_value;
      } else {
        buffer_value =
            c.momentum * buffer[i] + c.one_minus_dampening * gradient_value;
      }
      buffer[i] = buffer_value;
      if constexpr (Nesterov) {
        gradient_value += c.momentum * buffer_value;
      } else {
        gradient_value = buffer_value;
      }
    }
    p[i] = parameter_value - c.lr * gradient_value;
  }
}

template <typename scalar_t>
void sgd_step_typed(
    at::Tensor& parameter, const at::Tensor& gradient,
    at::Tensor* momentum_buffer,
    double lr, double momentum, double dampening,
    double weight_decay, bool nesterov, bool first_step) {
  scalar_t* p = parameter.mutable_data_ptr<scalar_t>();
  const scalar_t* g = tensor_const_ptr<scalar_t>(gradient);
  scalar_t* buffer = momentum_buffer != nullptr
      ? momentum_buffer->mutable_data_ptr<scalar_t>()
      : nullptr;
  const int64_t n = parameter.numel();

  const SgdCoefficients<scalar_t> coefficients{
      static_cast<scalar_t>(lr),
      static_cast<scalar_t>(momentum),
      static_cast<scalar_t>(1.0 - dampening),
      static_cast<scalar_t>(weight_decay),
  };
  const bool has_decay = weight_decay != 0.0;
  const bool has_momentum = momentum != 0.0;

  if (has_decay) {
    if (has_momentum) {
      if (nesterov) {
        if (first_step) {
          sgd_step_loop<scalar_t, true, true, true, true>(p, g, buffer, n,
                                                         coefficients);
        } else {
          sgd_step_loop<scalar_t, true, true, true, false>(p, g, buffer, n,
                                                          coefficients);
        }
      } else if (first_step) {
        sgd_step_loop<scalar_t, true, true, false, true>(p, g, buffer, n,
                                                        coefficients);
      } else {
        sgd_step_loop<scalar_t, true, true, false, false>(p, g, buffer, n,
                                                         coefficients);
      }
    } else {
      sgd_step_loop<scalar_t, true, false, false, false>(p, g, buffer, n,
                                                        coefficients);
    }
  } else if (has_momentum) {
    if (nesterov) {
      if (first_step) {
        sgd_step_loop<scalar_t, false, true, true, true>(p, g, buffer, n,
                                                        coefficients);
      } else {
        sgd_step_loop<scalar_t, false, true, true, false>(p, g, buffer, n,
                                                         coefficients);
      }
    } else if (first_step) {
      sgd_step_loop<scalar_t, false, true, false, true>(p, g, buffer, n,
                                                       coefficients);
    } else {
      sgd_step_loop<scalar_t, false, true, false, false>(p, g, buffer, n,
                                                        coefficients);
    }
  } else {
    sgd_step_loop<scalar_t, false, false, false, false>(p, g, buffer, n,
                                                       coefficients);
  }
}

template <typename scalar_t>
struct RmspropCoefficients {
  scalar_t alpha;
  scalar_t one_minus_alpha;
  scalar_t lr;
  scalar_t eps;
  scalar_t weight_decay;
  scalar_t momentum;
};

template <typename scalar_t, bool HasDecay, bool Centered, bool Momentum>
void rmsprop_step_loop(
    scalar_t* __restrict p, const scalar_t* __restrict g,
    scalar_t* __restrict square, scalar_t* __restrict average_grad,
    scalar_t* __restrict buffer, int64_t n,
    const RmspropCoefficients<scalar_t>& c) {
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && n > 20000) num_threads(threads)
  for (int64_t i = 0; i < n; ++i) {
    scalar_t gradient_value = g[i];
    if constexpr (HasDecay) {
      gradient_value += c.weight_decay * p[i];
    }
    const scalar_t square_value =
        c.alpha * square[i] +
        c.one_minus_alpha * gradient_value * gradient_value;
    square[i] = square_value;

    scalar_t average = square_value;
    if constexpr (Centered) {
      const scalar_t average_grad_value =
          c.alpha * average_grad[i] +
          c.one_minus_alpha * gradient_value;
      average_grad[i] = average_grad_value;
      average -= average_grad_value * average_grad_value;
    }

    const scalar_t denominator = std::sqrt(average) + c.eps;
    if constexpr (Momentum) {
      const scalar_t buffer_value =
          c.momentum * buffer[i] + gradient_value / denominator;
      buffer[i] = buffer_value;
      p[i] -= c.lr * buffer_value;
    } else {
      p[i] -= c.lr * gradient_value / denominator;
    }
  }
}

template <typename scalar_t>
void rmsprop_step_typed(
    at::Tensor& parameter, const at::Tensor& gradient,
    at::Tensor& square_avg, at::Tensor* grad_avg, at::Tensor* momentum_buffer,
    double lr, double alpha, double eps, double weight_decay,
    double momentum, bool centered) {
  scalar_t* p = parameter.mutable_data_ptr<scalar_t>();
  const scalar_t* g = tensor_const_ptr<scalar_t>(gradient);
  scalar_t* square = square_avg.mutable_data_ptr<scalar_t>();
  scalar_t* average_grad = grad_avg != nullptr
      ? grad_avg->mutable_data_ptr<scalar_t>()
      : nullptr;
  scalar_t* buffer = momentum_buffer != nullptr
      ? momentum_buffer->mutable_data_ptr<scalar_t>()
      : nullptr;
  const int64_t n = parameter.numel();

  const RmspropCoefficients<scalar_t> coefficients{
      static_cast<scalar_t>(alpha),
      static_cast<scalar_t>(1.0 - alpha),
      static_cast<scalar_t>(lr),
      static_cast<scalar_t>(eps),
      static_cast<scalar_t>(weight_decay),
      static_cast<scalar_t>(momentum),
  };
  const bool has_decay = weight_decay != 0.0;
  const bool has_momentum = momentum != 0.0;

  if (has_decay) {
    if (centered) {
      if (has_momentum) {
        rmsprop_step_loop<scalar_t, true, true, true>(
            p, g, square, average_grad, buffer, n, coefficients);
      } else {
        rmsprop_step_loop<scalar_t, true, true, false>(
            p, g, square, average_grad, buffer, n, coefficients);
      }
    } else if (has_momentum) {
      rmsprop_step_loop<scalar_t, true, false, true>(
          p, g, square, average_grad, buffer, n, coefficients);
    } else {
      rmsprop_step_loop<scalar_t, true, false, false>(
          p, g, square, average_grad, buffer, n, coefficients);
    }
  } else if (centered) {
    if (has_momentum) {
      rmsprop_step_loop<scalar_t, false, true, true>(
          p, g, square, average_grad, buffer, n, coefficients);
    } else {
      rmsprop_step_loop<scalar_t, false, true, false>(
          p, g, square, average_grad, buffer, n, coefficients);
    }
  } else if (has_momentum) {
    rmsprop_step_loop<scalar_t, false, false, true>(
        p, g, square, average_grad, buffer, n, coefficients);
  } else {
    rmsprop_step_loop<scalar_t, false, false, false>(
        p, g, square, average_grad, buffer, n, coefficients);
  }
}

template <typename scalar_t, bool HasDecay>
void adagrad_step_loop(
    scalar_t* __restrict p, const scalar_t* __restrict g,
    scalar_t* __restrict accumulator, int64_t n,
    scalar_t learning_rate, scalar_t eps, scalar_t weight_decay) {
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && n > 20000) num_threads(threads)
  for (int64_t i = 0; i < n; ++i) {
    scalar_t gradient_value = g[i];
    if constexpr (HasDecay) {
      gradient_value += weight_decay * p[i];
    }
    const scalar_t sum_value =
        accumulator[i] + gradient_value * gradient_value;
    accumulator[i] = sum_value;
    p[i] -= learning_rate * gradient_value / (std::sqrt(sum_value) + eps);
  }
}

template <typename scalar_t>
void adagrad_step_typed(
    at::Tensor& parameter, const at::Tensor& gradient,
    at::Tensor& sum,
    double lr, double lr_decay, double weight_decay,
    double eps, int64_t step) {
  scalar_t* p = parameter.mutable_data_ptr<scalar_t>();
  const scalar_t* g = tensor_const_ptr<scalar_t>(gradient);
  scalar_t* accumulator = sum.mutable_data_ptr<scalar_t>();
  const int64_t n = parameter.numel();

  const scalar_t eps_s = static_cast<scalar_t>(eps);
  const scalar_t weight_decay_s = static_cast<scalar_t>(weight_decay);
  const scalar_t learning_rate = static_cast<scalar_t>(lr) /
      (static_cast<scalar_t>(1) +
       static_cast<scalar_t>((step - 1) * lr_decay));

  if (weight_decay != 0.0) {
    adagrad_step_loop<scalar_t, true>(p, g, accumulator, n, learning_rate,
                                      eps_s, weight_decay_s);
  } else {
    adagrad_step_loop<scalar_t, false>(p, g, accumulator, n, learning_rate,
                                       eps_s, weight_decay_s);
  }
}

template <typename scalar_t>
double gradient_norm_squared(const at::Tensor& gradient) {
  const scalar_t* data = tensor_const_ptr<scalar_t>(gradient);
  const int64_t count = gradient.numel();
  const int threads = at::get_num_threads();
  double total = 0.0;
  // A threaded reduction reassociates the sum, the same trade-off as the
  // fused reductions in lua/torch/fusec.lua; each thread accumulates a
  // partial and the runtime combines them.
#pragma omp parallel for reduction(+ : total) if(threads > 1 && count > 20000) num_threads(threads)
  for (int64_t i = 0; i < count; ++i) {
    const double value = static_cast<double>(data[i]);
    total += value * value;
  }
  return total;
}

template <typename scalar_t>
double gradient_max_abs(const at::Tensor& gradient) {
  const scalar_t* data = tensor_const_ptr<scalar_t>(gradient);
  const int64_t count = gradient.numel();
  const int threads = at::get_num_threads();
  double maximum = 0.0;
#pragma omp parallel for reduction(max : maximum) if(threads > 1 && count > 20000) num_threads(threads)
  for (int64_t i = 0; i < count; ++i) {
    const double value = std::fabs(static_cast<double>(data[i]));
    if (value > maximum) maximum = value;
  }
  return maximum;
}

template <typename scalar_t>
void gradient_scale(at::Tensor& gradient, double coefficient) {
  scalar_t* data = gradient.mutable_data_ptr<scalar_t>();
  const int64_t count = gradient.numel();
  const scalar_t scale = static_cast<scalar_t>(coefficient);
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && count > 20000) num_threads(threads)
  for (int64_t i = 0; i < count; ++i) {
    data[i] = static_cast<scalar_t>(data[i] * scale);
  }
}

template <typename scalar_t>
void gradient_clamp(at::Tensor& gradient, double clip_value) {
  scalar_t* data = gradient.mutable_data_ptr<scalar_t>();
  const int64_t count = gradient.numel();
  const scalar_t low = static_cast<scalar_t>(-clip_value);
  const scalar_t high = static_cast<scalar_t>(clip_value);
  const int threads = at::get_num_threads();
#pragma omp parallel for simd if(threads > 1 && count > 20000) num_threads(threads)
  for (int64_t i = 0; i < count; ++i) {
    const scalar_t value = data[i];
    data[i] = value < low ? low : (value > high ? high : value);
  }
}

void require_clipping_gradient(
    const lt_tensor* gradient, const char* what) {
  if (gradient == nullptr) {
    throw std::runtime_error(std::string(what) + ": null gradient");
  }
  const at::Tensor& tensor = gradient->t;
  if (tensor.scalar_type() != at::kFloat && tensor.scalar_type() != at::kDouble) {
    throw std::runtime_error(
        std::string(what) + ": float32 or float64 gradients required");
  }
  if (!tensor.is_contiguous()) {
    throw std::runtime_error(
        std::string(what) + ": gradients must be contiguous");
  }
  if (!tensor.device().is_cpu()) {
    throw std::runtime_error(std::string(what) + ": CPU tensors required");
  }
}

}  // namespace

int lt_adam_step(
    lt_tensor* parameter, const lt_tensor* gradient,
    lt_tensor* exp_avg, lt_tensor* exp_avg_sq,
    double lr, double beta1, double beta2, double eps,
    double weight_decay, int64_t step, int decoupled) {
  try {
    clear_error();
    if (step <= 0) {
      throw std::runtime_error("adam_step: step must be positive");
    }
    require_optimizer_tensor(parameter->t, gradient->t, "adam_step gradient");
    require_optimizer_tensor(parameter->t, exp_avg->t, "adam_step exp_avg");
    require_optimizer_tensor(parameter->t, exp_avg_sq->t, "adam_step exp_avg_sq");

    if (parameter->t.scalar_type() == at::kFloat) {
      adam_step_typed<float>(parameter->t, gradient->t, exp_avg->t,
        exp_avg_sq->t, nullptr, lr, beta1, beta2, eps, weight_decay, step,
        decoupled != 0);
    } else if (parameter->t.scalar_type() == at::kDouble) {
      adam_step_typed<double>(parameter->t, gradient->t, exp_avg->t,
        exp_avg_sq->t, nullptr, lr, beta1, beta2, eps, weight_decay, step,
        decoupled != 0);
    } else {
      throw std::runtime_error("adam_step: float32 or float64 parameters required");
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_adam_amsgrad_step(
    lt_tensor* parameter, const lt_tensor* gradient,
    lt_tensor* exp_avg, lt_tensor* exp_avg_sq, lt_tensor* max_exp_avg_sq,
    double lr, double beta1, double beta2, double eps,
    double weight_decay, int64_t step, int decoupled) {
  try {
    clear_error();
    if (step <= 0) {
      throw std::runtime_error("adam_amsgrad_step: step must be positive");
    }
    require_optimizer_tensor(parameter->t, gradient->t, "adam_amsgrad_step gradient");
    require_optimizer_tensor(parameter->t, exp_avg->t, "adam_amsgrad_step exp_avg");
    require_optimizer_tensor(parameter->t, exp_avg_sq->t, "adam_amsgrad_step exp_avg_sq");
    require_optimizer_tensor(parameter->t, max_exp_avg_sq->t,
                             "adam_amsgrad_step max_exp_avg_sq");
    if (parameter->t.scalar_type() == at::kFloat) {
      adam_step_typed<float>(parameter->t, gradient->t, exp_avg->t,
        exp_avg_sq->t, &max_exp_avg_sq->t, lr, beta1, beta2, eps,
        weight_decay, step, decoupled != 0);
    } else if (parameter->t.scalar_type() == at::kDouble) {
      adam_step_typed<double>(parameter->t, gradient->t, exp_avg->t,
        exp_avg_sq->t, &max_exp_avg_sq->t, lr, beta1, beta2, eps,
        weight_decay, step, decoupled != 0);
    } else {
      throw std::runtime_error(
        "adam_amsgrad_step: float32 or float64 parameters required");
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_sgd_step(
    lt_tensor* parameter, const lt_tensor* gradient,
    lt_tensor* momentum_buffer,
    double lr, double momentum, double dampening,
    double weight_decay, int nesterov, int first_step) {
  try {
    clear_error();
    require_optimizer_tensor(parameter->t, gradient->t, "sgd_step gradient");
    if (momentum_buffer != nullptr) {
      require_optimizer_tensor(parameter->t, momentum_buffer->t, "sgd_step buffer");
    }

    if (parameter->t.scalar_type() == at::kFloat) {
      sgd_step_typed<float>(parameter->t, gradient->t,
        momentum_buffer != nullptr ? &momentum_buffer->t : nullptr,
        lr, momentum, dampening, weight_decay, nesterov != 0, first_step != 0);
    } else if (parameter->t.scalar_type() == at::kDouble) {
      sgd_step_typed<double>(parameter->t, gradient->t,
        momentum_buffer != nullptr ? &momentum_buffer->t : nullptr,
        lr, momentum, dampening, weight_decay, nesterov != 0, first_step != 0);
    } else {
      throw std::runtime_error("sgd_step: float32 or float64 parameters required");
    }
    return 0;
  }
  LT_CATCH_INT
}


namespace {

using FusedKernel = void (*)(const void**, const double*, int64_t, int);

struct FusedKernelSpec {
  FusedKernel forward = nullptr;
  FusedKernel backward = nullptr;
  std::vector<double> scalars;
};

thread_local FusedKernelSpec g_fused_spec;
thread_local bool g_fused_pending = false;
thread_local bool g_fused_reduce_pending = false;

struct FusedPendingGuard {
  ~FusedPendingGuard() {
    g_fused_pending = false;
    g_fused_reduce_pending = false;
  }
};

class FusedAutogradFunction
    : public torch::autograd::Function<FusedAutogradFunction> {
 public:
  template <typename... Args>
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, Args... args) {
    if (!g_fused_pending) {
      throw std::runtime_error("fused autograd called without a kernel spec");
    }
    FusedKernelSpec spec = g_fused_spec;
    g_fused_pending = false;

    std::vector<at::Tensor> inputs{args...};
    if (inputs.empty()) {
      throw std::runtime_error("fused autograd needs at least one input");
    }

    const auto dtype = inputs[0].scalar_type();
    if (dtype != at::kFloat && dtype != at::kDouble) {
      throw std::runtime_error("fused autograd supports float32/float64 only");
    }
    for (const auto& input : inputs) {
      if (input.scalar_type() != dtype) {
        throw std::runtime_error("fused autograd: input dtype mismatch");
      }
      if (!input.sizes().equals(inputs[0].sizes())) {
        throw std::runtime_error("fused autograd: input shape mismatch");
      }
    }

    std::vector<at::Tensor> contiguous;
    contiguous.reserve(inputs.size());
    for (const auto& input : inputs) {
      contiguous.push_back(input.contiguous());
    }

    at::Tensor output = at::empty_like(contiguous[0]);
    std::vector<const void*> pointers;
    pointers.reserve(contiguous.size() + 1);
    for (const auto& input : contiguous) {
      pointers.push_back(input.const_data_ptr());
    }
    pointers.push_back(output.mutable_data_ptr());

    spec.forward(
        pointers.data(),
        spec.scalars.empty() ? nullptr : spec.scalars.data(),
        output.numel(),
        at::get_num_threads());

    ctx->save_for_backward(contiguous);
    ctx->saved_data["forward"] =
        static_cast<int64_t>(reinterpret_cast<intptr_t>(spec.forward));
    ctx->saved_data["backward"] =
        static_cast<int64_t>(reinterpret_cast<intptr_t>(spec.backward));
    ctx->saved_data["inputs"] = static_cast<int64_t>(contiguous.size());
    at::Tensor scalars_tensor;
    if (spec.scalars.empty()) {
      scalars_tensor = at::empty({0}, at::kDouble);
    } else {
      scalars_tensor = at::from_blob(
          spec.scalars.data(),
          {static_cast<int64_t>(spec.scalars.size())},
          at::kDouble).clone();
    }
    ctx->saved_data["scalars"] = scalars_tensor;
    return {output};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto forward_kernel = reinterpret_cast<FusedKernel>(
        static_cast<intptr_t>(ctx->saved_data["forward"].toInt()));
    auto backward_kernel = reinterpret_cast<FusedKernel>(
        static_cast<intptr_t>(ctx->saved_data["backward"].toInt()));
    auto scalars_tensor = ctx->saved_data["scalars"].toTensor();
    const int64_t scalar_count = scalars_tensor.numel();
    const double* scalars = scalar_count > 0
        ? tensor_const_ptr<double>(scalars_tensor)
        : nullptr;
    (void)forward_kernel;

    if (grad_outputs.empty() || !grad_outputs[0].defined()) {
      return torch::autograd::variable_list(saved.size(), at::Tensor());
    }
    at::Tensor grad_output = grad_outputs[0].contiguous();
    if (!grad_output.sizes().equals(saved[0].sizes())) {
      throw std::runtime_error("fused autograd: gradient shape mismatch");
    }

    std::vector<const void*> pointers;
    pointers.reserve(saved.size() * 2 + 1);
    for (const auto& input : saved) {
      pointers.push_back(input.const_data_ptr());
    }
    pointers.push_back(grad_output.const_data_ptr());

    std::vector<at::Tensor> gradients;
    gradients.reserve(saved.size());
    for (const auto& input : saved) {
      gradients.push_back(at::empty_like(input));
      pointers.push_back(gradients.back().mutable_data_ptr());
    }

    backward_kernel(
        pointers.data(),
        scalars,
        saved[0].numel(),
        at::get_num_threads());

    torch::autograd::variable_list result;
    result.reserve(saved.size());
    for (size_t i = 0; i < saved.size(); ++i) {
      if (saved[i].requires_grad()) {
        result.push_back(gradients[i]);
      } else {
        result.push_back(at::Tensor());
      }
    }
    return result;
  }
};

class FusedReduceAutogradFunction
    : public torch::autograd::Function<FusedReduceAutogradFunction> {
 public:
  template <typename... Args>
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, Args... args) {
    if (!g_fused_reduce_pending) {
      throw std::runtime_error(
          "fused reduction autograd called without a kernel spec");
    }
    FusedKernelSpec spec = g_fused_spec;
    g_fused_reduce_pending = false;

    std::vector<at::Tensor> inputs{args...};
    if (inputs.empty()) {
      throw std::runtime_error(
          "fused reduction autograd needs at least one input");
    }
    const auto dtype = inputs[0].scalar_type();
    if (dtype != at::kFloat && dtype != at::kDouble) {
      throw std::runtime_error(
          "fused reduction autograd supports float32/float64 only");
    }
    for (const auto& input : inputs) {
      if (input.scalar_type() != dtype) {
        throw std::runtime_error("fused reduction autograd: dtype mismatch");
      }
      if (!input.sizes().equals(inputs[0].sizes())) {
        throw std::runtime_error("fused reduction autograd: shape mismatch");
      }
    }

    std::vector<at::Tensor> contiguous;
    contiguous.reserve(inputs.size());
    for (const auto& input : inputs) {
      contiguous.push_back(input.contiguous());
    }

    at::Tensor output = at::empty(
        at::IntArrayRef{},
        at::TensorOptions().dtype(dtype).device(contiguous[0].device()));
    std::vector<const void*> pointers;
    pointers.reserve(contiguous.size() + 1);
    for (const auto& input : contiguous) {
      pointers.push_back(input.const_data_ptr());
    }
    pointers.push_back(output.mutable_data_ptr());

    spec.forward(
        pointers.data(),
        spec.scalars.empty() ? nullptr : spec.scalars.data(),
        contiguous[0].numel(),
        at::get_num_threads());

    ctx->save_for_backward(contiguous);
    ctx->saved_data["forward"] =
        static_cast<int64_t>(reinterpret_cast<intptr_t>(spec.forward));
    ctx->saved_data["backward"] =
        static_cast<int64_t>(reinterpret_cast<intptr_t>(spec.backward));
    ctx->saved_data["inputs"] = static_cast<int64_t>(contiguous.size());
    at::Tensor scalars_tensor;
    if (spec.scalars.empty()) {
      scalars_tensor = at::empty({0}, at::kDouble);
    } else {
      scalars_tensor = at::from_blob(
          spec.scalars.data(),
          {static_cast<int64_t>(spec.scalars.size())},
          at::kDouble).clone();
    }
    ctx->saved_data["scalars"] = scalars_tensor;
    return {output};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto backward_kernel = reinterpret_cast<FusedKernel>(
        static_cast<intptr_t>(ctx->saved_data["backward"].toInt()));
    auto scalars_tensor = ctx->saved_data["scalars"].toTensor();
    const int64_t scalar_count = scalars_tensor.numel();
    const double* scalars = scalar_count > 0
        ? tensor_const_ptr<double>(scalars_tensor)
        : nullptr;

    if (grad_outputs.empty() || !grad_outputs[0].defined()) {
      return torch::autograd::variable_list(saved.size(), at::Tensor());
    }
    at::Tensor grad_output = grad_outputs[0].contiguous();

    std::vector<const void*> pointers;
    pointers.reserve(saved.size() * 2 + 1);
    for (const auto& input : saved) {
      pointers.push_back(input.const_data_ptr());
    }
    pointers.push_back(grad_output.const_data_ptr());

    std::vector<at::Tensor> gradients;
    gradients.reserve(saved.size());
    for (const auto& input : saved) {
      gradients.push_back(at::empty_like(input));
      pointers.push_back(gradients.back().mutable_data_ptr());
    }

    backward_kernel(
        pointers.data(),
        scalars,
        saved[0].numel(),
        at::get_num_threads());

    torch::autograd::variable_list result;
    result.reserve(saved.size());
    for (size_t i = 0; i < saved.size(); ++i) {
      if (saved[i].requires_grad()) {
        result.push_back(gradients[i]);
      } else {
        result.push_back(at::Tensor());
      }
    }
    return result;
  }
};

class FusedLogSoftmaxFunction
    : public torch::autograd::Function<FusedLogSoftmaxFunction> {
 public:
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, at::Tensor input) {
    if (input.dim() < 1) {
      throw std::runtime_error("fused log_softmax expects at least 1D input");
    }
    const auto dtype = input.scalar_type();
    if (dtype != at::kFloat && dtype != at::kDouble) {
      throw std::runtime_error(
          "fused log_softmax supports float32/float64 only");
    }
    at::Tensor contiguous = input.contiguous();
    const int64_t columns = contiguous.size(-1);
    if (columns <= 0) {
      throw std::runtime_error("fused log_softmax needs a non-empty last dim");
    }
    const int64_t rows = contiguous.numel() / columns;
    at::Tensor output = at::empty_like(contiguous);
    if (dtype == at::kFloat) {
      lt_log_softmax_f32(
          tensor_const_ptr<float>(contiguous),
          output.mutable_data_ptr<float>(), rows, columns);
    } else {
      lt_log_softmax_f64(
          tensor_const_ptr<double>(contiguous),
          output.mutable_data_ptr<double>(), rows, columns);
    }
    ctx->save_for_backward({output});
    return {output};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    at::Tensor output = saved[0];
    if (grad_outputs.empty() || !grad_outputs[0].defined()) {
      return {at::Tensor()};
    }
    at::Tensor grad_output = grad_outputs[0].contiguous();
    if (!grad_output.sizes().equals(output.sizes())) {
      throw std::runtime_error("fused log_softmax: gradient shape mismatch");
    }
    const int64_t columns = output.size(-1);
    const int64_t rows = output.numel() / columns;
    at::Tensor gradient = at::empty_like(output);
    if (output.scalar_type() == at::kFloat) {
      lt_log_softmax_backward_f32(
          tensor_const_ptr<float>(output),
          tensor_const_ptr<float>(grad_output),
          gradient.mutable_data_ptr<float>(), rows, columns);
    } else {
      lt_log_softmax_backward_f64(
          tensor_const_ptr<double>(output),
          tensor_const_ptr<double>(grad_output),
          gradient.mutable_data_ptr<double>(), rows, columns);
    }
    return {gradient};
  }
};

class FusedCrossEntropyFunction
    : public torch::autograd::Function<FusedCrossEntropyFunction> {
 public:
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx,
      at::Tensor logits, at::Tensor target, int64_t reduction) {
    if (logits.dim() != 2 || target.dim() != 1 ||
        target.size(0) != logits.size(0)) {
      throw std::runtime_error("fused cross_entropy shape mismatch");
    }
    if (target.scalar_type() != at::kLong) {
      throw std::runtime_error("fused cross_entropy expects int64 targets");
    }
    const auto dtype = logits.scalar_type();
    if (dtype != at::kFloat && dtype != at::kDouble) {
      throw std::runtime_error(
          "fused cross_entropy supports float32/float64 only");
    }
    if (reduction != 1 && reduction != 2) {
      throw std::runtime_error(
          "fused cross_entropy supports mean/sum reductions");
    }
    at::Tensor logits_contiguous = logits.contiguous();
    at::Tensor target_contiguous = target.contiguous();
    const int64_t rows = logits_contiguous.size(0);
    const int64_t columns = logits_contiguous.size(1);
    if (rows <= 0 || columns <= 0) {
      throw std::runtime_error("fused cross_entropy needs a non-empty input");
    }
    const int64_t* labels = tensor_const_ptr<int64_t>(target_contiguous);
    for (int64_t row = 0; row < rows; ++row) {
      if (labels[row] < 0 || labels[row] >= columns) {
        throw std::runtime_error("fused cross_entropy target out of range");
      }
    }

    at::Tensor log_probabilities = at::empty_like(logits_contiguous);
    double total = 0.0;
    if (dtype == at::kFloat) {
      lt_log_softmax_f32(
          tensor_const_ptr<float>(logits_contiguous),
          log_probabilities.mutable_data_ptr<float>(), rows, columns);
      const float* data = tensor_const_ptr<float>(log_probabilities);
      for (int64_t row = 0; row < rows; ++row) {
        total -= static_cast<double>(data[row * columns + labels[row]]);
      }
    } else {
      lt_log_softmax_f64(
          tensor_const_ptr<double>(logits_contiguous),
          log_probabilities.mutable_data_ptr<double>(), rows, columns);
      const double* data = tensor_const_ptr<double>(log_probabilities);
      for (int64_t row = 0; row < rows; ++row) {
        total -= data[row * columns + labels[row]];
      }
    }
    const double scale = reduction == 1 ? 1.0 / static_cast<double>(rows) : 1.0;
    at::Tensor loss = at::empty(
        at::IntArrayRef{},
        at::TensorOptions().dtype(dtype).device(logits_contiguous.device()));
    if (dtype == at::kFloat) {
      loss.mutable_data_ptr<float>()[0] = static_cast<float>(total * scale);
    } else {
      loss.mutable_data_ptr<double>()[0] = total * scale;
    }

    ctx->save_for_backward({log_probabilities, target_contiguous});
    ctx->saved_data["reduction"] = reduction;
    return {loss};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    at::Tensor log_probabilities = saved[0];
    at::Tensor target = saved[1];
    const int64_t reduction = ctx->saved_data["reduction"].toInt();
    if (grad_outputs.empty() || !grad_outputs[0].defined()) {
      return {at::Tensor(), at::Tensor(), at::Tensor()};
    }
    at::Tensor grad_output = grad_outputs[0].contiguous();
    const int64_t rows = log_probabilities.size(0);
    const int64_t columns = log_probabilities.size(1);
    double scale;
    if (log_probabilities.scalar_type() == at::kFloat) {
      scale = static_cast<double>(tensor_const_ptr<float>(grad_output)[0]);
    } else {
      scale = tensor_const_ptr<double>(grad_output)[0];
    }
    if (reduction == 1) {
      scale /= static_cast<double>(rows);
    }
    at::Tensor grad_logits = at::empty_like(log_probabilities);
    if (log_probabilities.scalar_type() == at::kFloat) {
      lt_cross_entropy_backward_f32(
          tensor_const_ptr<float>(log_probabilities),
          tensor_const_ptr<int64_t>(target),
          grad_logits.mutable_data_ptr<float>(), scale, rows, columns);
    } else {
      lt_cross_entropy_backward_f64(
          tensor_const_ptr<double>(log_probabilities),
          tensor_const_ptr<int64_t>(target),
          grad_logits.mutable_data_ptr<double>(), scale, rows, columns);
    }
    return {grad_logits, at::Tensor(), at::Tensor()};
  }
};

class FusedSoftmaxFunction
    : public torch::autograd::Function<FusedSoftmaxFunction> {
 public:
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, at::Tensor input) {
    if (input.dim() < 1) {
      throw std::runtime_error("fused softmax expects at least 1D input");
    }
    const auto dtype = input.scalar_type();
    if (dtype != at::kFloat && dtype != at::kDouble) {
      throw std::runtime_error("fused softmax supports float32/float64 only");
    }
    at::Tensor contiguous = input.contiguous();
    const int64_t columns = contiguous.size(-1);
    if (columns <= 0) {
      throw std::runtime_error("fused softmax needs a non-empty last dim");
    }
    const int64_t rows = contiguous.numel() / columns;
    at::Tensor output = at::empty_like(contiguous);
    if (dtype == at::kFloat) {
      lt_softmax_f32(
          tensor_const_ptr<float>(contiguous),
          output.mutable_data_ptr<float>(), rows, columns);
    } else {
      lt_softmax_f64(
          tensor_const_ptr<double>(contiguous),
          output.mutable_data_ptr<double>(), rows, columns);
    }
    ctx->save_for_backward({output});
    return {output};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    at::Tensor output = saved[0];
    if (grad_outputs.empty() || !grad_outputs[0].defined()) {
      return {at::Tensor()};
    }
    at::Tensor grad_output = grad_outputs[0].contiguous();
    if (!grad_output.sizes().equals(output.sizes())) {
      throw std::runtime_error("fused softmax: gradient shape mismatch");
    }
    const int64_t columns = output.size(-1);
    const int64_t rows = output.numel() / columns;
    at::Tensor gradient = at::empty_like(output);
    if (output.scalar_type() == at::kFloat) {
      lt_softmax_backward_f32(
          tensor_const_ptr<float>(output),
          tensor_const_ptr<float>(grad_output),
          gradient.mutable_data_ptr<float>(), rows, columns);
    } else {
      lt_softmax_backward_f64(
          tensor_const_ptr<double>(output),
          tensor_const_ptr<double>(grad_output),
          gradient.mutable_data_ptr<double>(), rows, columns);
    }
    return {gradient};
  }
};

}  // namespace


extern "C" {

/* ------------------------------------------------------------------ */
/* lifecycle / diagnostics                                            */
/* ------------------------------------------------------------------ */

const char* lt_version(void) {
  return TORCH_VERSION;
}

const char* lt_last_error(void) {
  return g_last_error.c_str();
}

void lt_free(lt_tensor* t) {
  delete t;
}

int64_t lt_free_counted(lt_tensor* t) {
  if (t == nullptr) {
    return 0;
  }
  int64_t bytes = t->t.numel() * t->t.element_size();
  delete t;
  return bytes;
}

/* ------------------------------------------------------------------ */
/* creation                                                           */
/* ------------------------------------------------------------------ */

#define LT_CREATE(name, call)                                            \
  lt_tensor* lt_##name(int64_t ndim, const int64_t* sizes, int dtype) { \
    try {                                                                \
      clear_error();                                                     \
      return wrap(call);                                                 \
    }                                                                    \
    LT_CATCH_NULL                                                        \
  }

LT_CREATE(zeros, at::zeros(make_shape(ndim, sizes), make_options(dtype)))
LT_CREATE(ones, at::ones(make_shape(ndim, sizes), make_options(dtype)))
LT_CREATE(empty, at::empty(make_shape(ndim, sizes), make_options(dtype)))
LT_CREATE(rand, at::rand(make_shape(ndim, sizes), make_options(dtype)))
LT_CREATE(randn, at::randn(make_shape(ndim, sizes), make_options(dtype)))

int lt_rmsprop_step(
    lt_tensor* parameter, const lt_tensor* gradient,
    lt_tensor* square_avg, lt_tensor* grad_avg, lt_tensor* momentum_buffer,
    double lr, double alpha, double eps, double weight_decay,
    double momentum, int centered) {
  try {
    clear_error();
    require_optimizer_tensor(parameter->t, gradient->t, "rmsprop_step gradient");
    require_optimizer_tensor(parameter->t, square_avg->t, "rmsprop_step square_avg");
    if (grad_avg != nullptr) {
      require_optimizer_tensor(parameter->t, grad_avg->t, "rmsprop_step grad_avg");
    }
    if (momentum_buffer != nullptr) {
      require_optimizer_tensor(
          parameter->t, momentum_buffer->t, "rmsprop_step momentum_buffer");
    }
    if (centered != 0 && grad_avg == nullptr) {
      throw std::runtime_error("rmsprop_step: centered requires grad_avg");
    }
    if (momentum != 0.0 && momentum_buffer == nullptr) {
      throw std::runtime_error("rmsprop_step: momentum requires buffer");
    }

    if (parameter->t.scalar_type() == at::kFloat) {
      rmsprop_step_typed<float>(parameter->t, gradient->t, square_avg->t,
        grad_avg != nullptr ? &grad_avg->t : nullptr,
        momentum_buffer != nullptr ? &momentum_buffer->t : nullptr,
        lr, alpha, eps, weight_decay, momentum, centered != 0);
    } else if (parameter->t.scalar_type() == at::kDouble) {
      rmsprop_step_typed<double>(parameter->t, gradient->t, square_avg->t,
        grad_avg != nullptr ? &grad_avg->t : nullptr,
        momentum_buffer != nullptr ? &momentum_buffer->t : nullptr,
        lr, alpha, eps, weight_decay, momentum, centered != 0);
    } else {
      throw std::runtime_error(
          "rmsprop_step: float32 or float64 parameters required");
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_adagrad_step(
    lt_tensor* parameter, const lt_tensor* gradient,
    lt_tensor* sum,
    double lr, double lr_decay, double weight_decay,
    double eps, int64_t step) {
  try {
    clear_error();
    if (step <= 0) {
      throw std::runtime_error("adagrad_step: step must be positive");
    }
    require_optimizer_tensor(parameter->t, gradient->t, "adagrad_step gradient");
    require_optimizer_tensor(parameter->t, sum->t, "adagrad_step sum");

    if (parameter->t.scalar_type() == at::kFloat) {
      adagrad_step_typed<float>(parameter->t, gradient->t, sum->t,
        lr, lr_decay, weight_decay, eps, step);
    } else if (parameter->t.scalar_type() == at::kDouble) {
      adagrad_step_typed<double>(parameter->t, gradient->t, sum->t,
        lr, lr_decay, weight_decay, eps, step);
    } else {
      throw std::runtime_error(
          "adagrad_step: float32 or float64 parameters required");
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_zero_grads(lt_tensor* const* parameters, int64_t count) {
  try {
    clear_error();
    if (parameters == nullptr && count > 0) {
      throw std::runtime_error("zero_grads: null parameter array");
    }
    for (int64_t i = 0; i < count; ++i) {
      if (parameters[i] == nullptr) {
        throw std::runtime_error("zero_grads: null parameter");
      }
      at::Tensor grad = parameters[i]->t.grad();
      if (grad.defined()) {
        grad.zero_();
      }
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_clip_grad_norm_(
    lt_tensor* const* gradients, int64_t count,
    double max_norm, double norm_type, double* out_norm) {
  try {
    clear_error();
    if (out_norm == nullptr) {
      throw std::runtime_error("clip_grad_norm_: null output pointer");
    }
    double total = 0.0;
    if (norm_type == 2.0) {
      for (int64_t i = 0; i < count; ++i) {
        require_clipping_gradient(gradients[i], "clip_grad_norm_");
        if (gradients[i]->t.scalar_type() == at::kFloat) {
          total += gradient_norm_squared<float>(gradients[i]->t);
        } else {
          total += gradient_norm_squared<double>(gradients[i]->t);
        }
      }
      total = std::sqrt(total);
    } else if (std::isinf(norm_type)) {
      for (int64_t i = 0; i < count; ++i) {
        require_clipping_gradient(gradients[i], "clip_grad_norm_");
        double maximum;
        if (gradients[i]->t.scalar_type() == at::kFloat) {
          maximum = gradient_max_abs<float>(gradients[i]->t);
        } else {
          maximum = gradient_max_abs<double>(gradients[i]->t);
        }
        if (maximum > total) total = maximum;
      }
    } else {
      throw std::runtime_error(
          "clip_grad_norm_: fused path supports norm_type 2 or infinity");
    }

    const double coefficient = max_norm / (total + 1e-6);
    if (coefficient < 1.0) {
      for (int64_t i = 0; i < count; ++i) {
        if (gradients[i]->t.scalar_type() == at::kFloat) {
          gradient_scale<float>(gradients[i]->t, coefficient);
        } else {
          gradient_scale<double>(gradients[i]->t, coefficient);
        }
      }
    }
    *out_norm = total;
    return 0;
  }
  LT_CATCH_INT
}

int lt_clip_grad_value_(
    lt_tensor* const* gradients, int64_t count, double clip_value) {
  try {
    clear_error();
    for (int64_t i = 0; i < count; ++i) {
      require_clipping_gradient(gradients[i], "clip_grad_value_");
      if (gradients[i]->t.scalar_type() == at::kFloat) {
        gradient_clamp<float>(gradients[i]->t, clip_value);
      } else {
        gradient_clamp<double>(gradients[i]->t, clip_value);
      }
    }
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_full(int64_t ndim, const int64_t* sizes, double value, int dtype) {
  try {
    clear_error();
    return wrap(at::full(make_shape(ndim, sizes), value, make_options(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_eye(int64_t n, int64_t m, int dtype) {
  try {
    clear_error();
    if (n < 0 || m < 0) {
      throw std::runtime_error("eye: negative size");
    }
    return wrap(at::eye(n, m, make_options(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_arange(double start, double stop, double step, int dtype) {
  try {
    clear_error();
    if (step == 0.0) {
      throw std::runtime_error("arange: step must be non-zero");
    }
    return wrap(at::arange(start, stop, step, make_options(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linspace(double start, double stop, int64_t steps, int dtype) {
  try {
    clear_error();
    if (steps < 0) {
      throw std::runtime_error("linspace: negative steps");
    }
    return wrap(at::linspace(start, stop, steps, make_options(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_randperm(int64_t n, int dtype) {
  try {
    clear_error();
    if (n < 0) {
      throw std::runtime_error("randperm: negative size");
    }
    return wrap(at::randperm(n, make_options(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_from_blob(const void* data, int64_t ndim,
                        const int64_t* sizes, int dtype) {
  try {
    clear_error();
    std::vector<int64_t> shape = make_shape(ndim, sizes);
    int64_t numel = 1;
    for (int64_t size : shape) numel *= size;
    if (data == nullptr && numel > 0) {
      throw std::runtime_error("from_blob: null data pointer");
    }
    at::Tensor tensor = at::from_blob(const_cast<void*>(data), shape,
                                      make_options(dtype));
    return wrap(tensor);
  }
  LT_CATCH_NULL
}

lt_tensor* lt_from_data(const void* data, int64_t ndim, const int64_t* sizes, int dtype) {
  try {
    clear_error();
    std::vector<int64_t> shape = make_shape(ndim, sizes);
    int64_t numel = 1;
    for (int64_t size : shape) {
      numel *= size;
    }
    if (numel == 0) {
      return wrap(at::empty(shape, make_options(dtype)));
    }
    if (data == nullptr) {
      throw std::runtime_error("from_data: null data pointer");
    }
    at::Tensor tensor = at::from_blob(
        const_cast<void*>(data), shape, make_options(dtype));
    return wrap(tensor.clone());
  }
  LT_CATCH_NULL
}

void lt_manual_seed(uint64_t seed) {
  at::manual_seed(seed);
}

int lt_seed(uint64_t* out) {
  try {
    clear_error();
    std::random_device device;
    // Keep the seed within 2^53 so LuaJIT's double can round-trip it exactly;
    // manual_seed(torch.seed()) must reproduce the installed state.
    uint64_t seed = (static_cast<uint64_t>(device() & 0x1FFFFFu) << 32) ^
                    static_cast<uint64_t>(device());
    at::manual_seed(seed);
    if (out != nullptr) {
      *out = seed;
    }
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_get_rng_state(void) {
  try {
    clear_error();
    at::Generator generator = at::detail::getDefaultCPUGenerator();
    return wrap(generator.get_state());
  }
  LT_CATCH_NULL
}

int lt_set_rng_state(lt_tensor* state) {
  try {
    clear_error();
    if (state->t.scalar_type() != at::kByte) {
      throw std::runtime_error("set_rng_state: state must be a ByteTensor");
    }
    if (state->t.dim() != 1) {
      throw std::runtime_error("set_rng_state: state must be a 1-D tensor");
    }
    at::Generator generator = at::detail::getDefaultCPUGenerator();
    generator.set_state(state->t.contiguous());
    return 0;
  }
  LT_CATCH_INT
}

/* ------------------------------------------------------------------ */
/* metadata                                                           */
/* ------------------------------------------------------------------ */

#define LT_META_INT64(name, expr)                    \
  int64_t lt_##name(const lt_tensor* t) {            \
    try {                                            \
      clear_error();                                 \
      return (expr);                                 \
    }                                                \
    catch (const std::exception& error) {            \
      set_error(error);                              \
      return -1;                                     \
    }                                                \
    catch (...) {                                    \
      set_error("unknown native error");             \
      return -1;                                     \
    }                                                \
  }

LT_META_INT64(dim, t->t.dim())
LT_META_INT64(numel, t->t.numel())
LT_META_INT64(nbytes, t->t.numel() * t->t.element_size())
LT_META_INT64(element_size, t->t.element_size())

int lt_dtype(const lt_tensor* t) {
  try {
    clear_error();
    return from_scalar_type(t->t.scalar_type());
  } catch (...) {
    set_error("cannot query dtype");
    return -1;
  }
}

int lt_device(const lt_tensor* t) {
  try {
    clear_error();
    return t->t.device().is_cuda() ? 1 : 0;
  } catch (...) {
    set_error("cannot query device");
    return -1;
  }
}

int64_t lt_size(const lt_tensor* t, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, t->t.dim(), "size");
    return t->t.size(d);
  } catch (const std::exception& error) {
    set_error(error);
    return -1;
  }
}

int lt_sizes(const lt_tensor* t, int64_t* out) {
  try {
    clear_error();
    if (out == nullptr && t->t.dim() > 0) {
      throw std::runtime_error("sizes: null output pointer");
    }
    for (int64_t i = 0; i < t->t.dim(); ++i) {
      out[i] = t->t.size(i);
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_shapes_equal(const lt_tensor* a, const lt_tensor* b) {
  try {
    clear_error();
    if (a == nullptr || b == nullptr) {
      throw std::runtime_error("shapes_equal: null tensor");
    }
    return a->t.sizes().equals(b->t.sizes()) ? 1 : 0;
  } catch (const std::exception& error) {
    set_error(error);
    return -1;
  } catch (...) {
    set_error("unknown native error");
    return -1;
  }
}

int64_t lt_stride(const lt_tensor* t, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, t->t.dim(), "stride");
    return t->t.stride(d);
  } catch (const std::exception& error) {
    set_error(error);
    return -1;
  }
}

int64_t lt_storage_offset(const lt_tensor* t) {
  try {
    clear_error();
    return t->t.storage_offset();
  } catch (const std::exception& error) {
    set_error(error);
    return -1;
  }
}

#define LT_META_BOOL(name, expr)                     \
  int lt_##name(const lt_tensor* t) {                \
    try {                                            \
      clear_error();                                 \
      return (expr) ? 1 : 0;                         \
    }                                                \
    catch (const std::exception& error) {            \
      set_error(error);                              \
      return -1;                                     \
    }                                                \
    catch (...) {                                    \
      set_error("unknown native error");             \
      return -1;                                     \
    }                                                \
  }

LT_META_BOOL(is_contiguous, t->t.is_contiguous())
LT_META_BOOL(is_floating_point, t->t.is_floating_point())
LT_META_BOOL(requires_grad, t->t.requires_grad())

const void* lt_data_ptr(const lt_tensor* t) {
  try {
    clear_error();
    if (!t->t.is_contiguous()) {
      throw std::runtime_error("data_ptr: tensor is not contiguous (call contiguous())");
    }
    if (!t->t.device().is_cpu()) {
      throw std::runtime_error("data_ptr: tensor is not on CPU");
    }
    return t->t.const_data_ptr();
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  }
}

/* ------------------------------------------------------------------ */
/* copies / dtypes / autograd                                         */
/* ------------------------------------------------------------------ */

lt_tensor* lt_contiguous(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(t->t.contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_clone(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(t->t.clone());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_to_dtype(const lt_tensor* t, int dtype) {
  try {
    clear_error();
    return wrap(t->t.to(to_scalar_type(dtype)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_detach(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(t->t.detach());
  }
  LT_CATCH_NULL
}

int lt_copy_(lt_tensor* dst, const lt_tensor* src) {
  try {
    clear_error();
    dst->t.copy_(src->t);
    return 0;
  }
  LT_CATCH_INT
}

int lt_set_requires_grad(lt_tensor* t, int requires_grad) {
  try {
    clear_error();
    t->t.set_requires_grad(requires_grad != 0);
    return 0;
  }
  LT_CATCH_INT
}

int lt_has_grad(const lt_tensor* t) {
  try {
    clear_error();
    return t->t.grad().defined() ? 1 : 0;
  } catch (...) {
    set_error("has_grad failed");
    return -1;
  }
}

lt_tensor* lt_grad(const lt_tensor* t) {
  try {
    clear_error();
    at::Tensor grad = t->t.grad();
    if (!grad.defined()) {
      return nullptr;
    }
    return wrap(grad);
  }
  LT_CATCH_NULL
}

int lt_backward(lt_tensor* t, const lt_tensor* gradient) {
  try {
    clear_error();
    if (gradient != nullptr) {
      t->t.backward(gradient->t);
    } else {
      t->t.backward();
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_backward_ex(lt_tensor* t, const lt_tensor* gradient,
                   int retain_graph, int create_graph) {
  try {
    clear_error();
    if (retain_graph == 0 && create_graph == 0) {
      if (gradient != nullptr) {
        t->t.backward(gradient->t);
      } else {
        t->t.backward();
      }
      return 0;
    }
    std::vector<torch::Tensor> outputs{t->t};
    std::vector<torch::Tensor> grads;
    if (gradient != nullptr) {
      grads.push_back(gradient->t);
    } else if (t->t.numel() == 1) {
      grads.push_back(torch::ones_like(t->t));
    }
    torch::autograd::backward(outputs, grads, retain_graph != 0,
                              create_graph != 0);
    return 0;
  }
  LT_CATCH_INT
}

int lt_autograd_grad(const lt_tensor* output, const lt_tensor* grad_output,
                      lt_tensor* const* inputs, int ninputs,
                      int create_graph, int retain_graph,
                      lt_tensor** out_grads) {
  try {
    clear_error();
    std::vector<at::Tensor> outputs{output->t};
    std::vector<at::Tensor> inputs_v;
    for (int i = 0; i < ninputs; i++) {
      inputs_v.push_back(inputs[i]->t);
    }
    std::vector<at::Tensor> grad_outputs;
    if (grad_output != nullptr) {
      grad_outputs.push_back(grad_output->t);
    } else if (output->t.numel() == 1) {
      grad_outputs.push_back(torch::ones_like(output->t));
    }
    auto grads = torch::autograd::grad(outputs, inputs_v, grad_outputs,
                                       retain_graph != 0, create_graph != 0,
                                       true);
    for (int i = 0; i < ninputs; i++) {
      out_grads[i] = grads[i].defined() ? wrap(grads[i]) : nullptr;
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_register_hook(lt_tensor* t, lt_hook_fn fn, void* ud,
                     unsigned* out_position) {
  try {
    clear_error();
    if (t == nullptr || fn == nullptr || out_position == nullptr) {
      throw std::runtime_error("register_hook: null argument");
    }
    unsigned position = t->t.register_hook(
        [fn, ud](const at::Tensor& grad) -> at::Tensor {
          // The Lua trampoline takes ownership of this handle immediately.
          lt_tensor* grad_handle = wrap(grad);
          lt_tensor* replacement = fn(grad_handle, ud);
          if (replacement == nullptr) {
            return at::Tensor();
          }
          return replacement->t;
        });
    *out_position = position;
    return 0;
  }
  LT_CATCH_INT
}

int lt_remove_hook(lt_tensor* t, unsigned position) {
  try {
    clear_error();
    if (t == nullptr) {
      throw std::runtime_error("remove_hook: null tensor");
    }
    t->t.remove_hook(position);
    return 0;
  }
  LT_CATCH_INT
}

int lt_retain_grad(lt_tensor* t) {
  try {
    clear_error();
    if (t == nullptr) {
      throw std::runtime_error("retain_grad: null tensor");
    }
    t->t.retain_grad();
    return 0;
  }
  LT_CATCH_INT
}

int lt_retains_grad(const lt_tensor* t) {
  try {
    clear_error();
    if (t == nullptr) {
      throw std::runtime_error("retains_grad: null tensor");
    }
    return t->t.retains_grad() ? 1 : 0;
  } catch (const std::exception& error) {
    set_error(error);
    return -1;
  } catch (...) {
    set_error("unknown native error");
    return -1;
  }
}

/* ------------------------------------------------------------------ */
/* scalar element access                                              */
/* ------------------------------------------------------------------ */

int lt_item_f64(const lt_tensor* t, int64_t ndim, const int64_t* index, double* out) {
  try {
    clear_error();
    if (out == nullptr) {
      throw std::runtime_error("item: null output pointer");
    }
    *out = item_prefix(t->t, ndim, index).item<double>();
    return 0;
  }
  LT_CATCH_INT
}

int lt_item_i64(const lt_tensor* t, int64_t ndim, const int64_t* index, int64_t* out) {
  try {
    clear_error();
    if (out == nullptr) {
      throw std::runtime_error("item: null output pointer");
    }
    *out = item_prefix(t->t, ndim, index).item<int64_t>();
    return 0;
  }
  LT_CATCH_INT
}

int lt_item_bool(const lt_tensor* t, int64_t ndim, const int64_t* index, int* out) {
  try {
    clear_error();
    if (out == nullptr) {
      throw std::runtime_error("item: null output pointer");
    }
    *out = item_prefix(t->t, ndim, index).item<bool>() ? 1 : 0;
    return 0;
  }
  LT_CATCH_INT
}

int lt_set_item_f64(lt_tensor* t, int64_t ndim, const int64_t* index, double value) {
  try {
    clear_error();
    if (ndim == 0) {
      t->t.fill_(scalar_like(t->t, value));
      return 0;
    }
    if (ndim != t->t.dim()) {
      throw std::runtime_error(
          "set: expected " + std::to_string(t->t.dim()) + " indices, got " +
          std::to_string(ndim));
    }
    at::Tensor view = t->t;
    for (int64_t i = 0; i < ndim; ++i) {
      int64_t idx = resolve_index(index[i], view.size(0), "set");
      view = view.select(0, idx);
    }
    view.fill_(scalar_like(view, value));
    return 0;
  }
  LT_CATCH_INT
}

int lt_set_item_i64(lt_tensor* t, int64_t ndim, const int64_t* index, int64_t value) {
  try {
    clear_error();
    if (ndim == 0) {
      t->t.fill_(scalar_like(t->t, static_cast<double>(value)));
      return 0;
    }
    if (ndim != t->t.dim()) {
      throw std::runtime_error(
          "set: expected " + std::to_string(t->t.dim()) + " indices, got " +
          std::to_string(ndim));
    }
    at::Tensor view = t->t;
    for (int64_t i = 0; i < ndim; ++i) {
      int64_t idx = resolve_index(index[i], view.size(0), "set");
      view = view.select(0, idx);
    }
    view.fill_(scalar_like(view, static_cast<double>(value)));
    return 0;
  }
  LT_CATCH_INT
}

/* ------------------------------------------------------------------ */
/* binary ops                                                         */
/* ------------------------------------------------------------------ */

#define LT_BINOP(name, method)                                  \
  lt_tensor* lt_##name(lt_tensor* a, lt_tensor* b, int inplace) { \
    try {                                                       \
      clear_error();                                            \
      if (inplace) {                                            \
        a->t.method##_(b->t);                                   \
        return a;                                               \
      }                                                         \
      return wrap(a->t.method(b->t));                           \
    }                                                           \
    LT_CATCH_NULL                                               \
  }

LT_BINOP(add, add)
LT_BINOP(sub, sub)
LT_BINOP(mul, mul)
LT_BINOP(div, div)
LT_BINOP(pow, pow)

#undef LT_BINOP

lt_tensor* lt_nextafter(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.nextafter_(b->t);
      return a;
    }
    return wrap(at::nextafter(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_nextafter_scalar(lt_tensor* a, double v, int inplace) {
  try {
    clear_error();
    at::Tensor other = at::full_like(a->t, at::Scalar(v));
    if (inplace) {
      a->t.nextafter_(other);
      return a;
    }
    return wrap(at::nextafter(a->t, other));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_remainder(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(a->t.remainder(b->t));
      return a;
    }
    return wrap(a->t.remainder(b->t));
  }
  LT_CATCH_NULL
}

#define LT_BINOP_COPY(name, method)                             \
  lt_tensor* lt_##name(lt_tensor* a, lt_tensor* b, int inplace) { \
    try {                                                       \
      clear_error();                                            \
      if (inplace) {                                            \
        a->t.copy_(a->t.method(b->t));                          \
        return a;                                               \
      }                                                         \
      return wrap(a->t.method(b->t));                           \
    }                                                           \
    LT_CATCH_NULL                                               \
  }

LT_BINOP_COPY(fmod, fmod)
LT_BINOP_COPY(atan2, atan2)
LT_BINOP_COPY(copysign, copysign)
LT_BINOP_COPY(floor_divide, floor_divide)
LT_BINOP_COPY(heaviside, heaviside)

#undef LT_BINOP_COPY

lt_tensor* lt_maximum(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(at::maximum(a->t, b->t));
      return a;
    }
    return wrap(at::maximum(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_minimum(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(at::minimum(a->t, b->t));
      return a;
    }
    return wrap(at::minimum(a->t, b->t));
  }
  LT_CATCH_NULL
}

#define LT_BINOP_SCALAR(name, method)                              \
  lt_tensor* lt_##name##_scalar(lt_tensor* a, double v, int inplace) { \
    try {                                                          \
      clear_error();                                               \
      if (inplace) {                                               \
        a->t.method##_(scalar_for(a->t, v));                                         \
        return a;                                                  \
      }                                                            \
      return wrap(a->t.method(scalar_for(a->t, v)));                                 \
    }                                                              \
    LT_CATCH_NULL                                                  \
  }

LT_BINOP_SCALAR(add, add)
LT_BINOP_SCALAR(sub, sub)
LT_BINOP_SCALAR(mul, mul)
LT_BINOP_SCALAR(div, div)
LT_BINOP_SCALAR(pow, pow)

#undef LT_BINOP_SCALAR

lt_tensor* lt_remainder_scalar(lt_tensor* a, double v, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(a->t.remainder(scalar_for(a->t, v)));
      return a;
    }
    return wrap(a->t.remainder(scalar_for(a->t, v)));
  }
  LT_CATCH_NULL
}

#define LT_CMP(name, method)                       \
  lt_tensor* lt_##name(lt_tensor* a, lt_tensor* b) { \
    try {                                          \
      clear_error();                               \
      return wrap(a->t.method(b->t));              \
    }                                              \
    LT_CATCH_NULL                                  \
  }

LT_CMP(eq, eq)
LT_CMP(ne, ne)
LT_CMP(lt, lt)
LT_CMP(le, le)
LT_CMP(gt, gt)
LT_CMP(ge, ge)

#undef LT_CMP

#define LT_CMP_SCALAR(name, method)                   \
  lt_tensor* lt_##name##_scalar(lt_tensor* a, double v) { \
    try {                                             \
      clear_error();                                  \
      return wrap(a->t.method(scalar_for(a->t, v)));                    \
    }                                                 \
    LT_CATCH_NULL                                     \
  }

LT_CMP_SCALAR(eq, eq)
LT_CMP_SCALAR(ne, ne)
LT_CMP_SCALAR(lt, lt)
LT_CMP_SCALAR(le, le)
LT_CMP_SCALAR(gt, gt)
LT_CMP_SCALAR(ge, ge)

#undef LT_CMP_SCALAR

lt_tensor* lt_logical_and(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(a->t.logical_and(b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_logical_or(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(a->t.logical_or(b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_logical_not(lt_tensor* a) {
  try {
    clear_error();
    return wrap(a->t.logical_not());
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* unary ops                                                          */
/* ------------------------------------------------------------------ */

#define LT_UNARY(name, method)                          \
  lt_tensor* lt_##name(lt_tensor* a, int inplace) {     \
    try {                                               \
      clear_error();                                    \
      if (inplace) {                                    \
        a->t.copy_(a->t.method());                      \
        return a;                                       \
      }                                                 \
      return wrap(a->t.method());                       \
    }                                                   \
    LT_CATCH_NULL                                       \
  }

LT_UNARY(neg, neg)
LT_UNARY(abs, abs)
LT_UNARY(exp, exp)
LT_UNARY(expm1, expm1)
LT_UNARY(exp2, exp2)
LT_UNARY(log, log)
LT_UNARY(log1p, log1p)
LT_UNARY(log2, log2)
LT_UNARY(log10, log10)
LT_UNARY(erf, erf)
LT_UNARY(erfc, erfc)
LT_UNARY(erfinv, erfinv)
LT_UNARY(i0, i0)
LT_UNARY(lgamma, lgamma)
LT_UNARY(digamma, digamma)
LT_UNARY(sinc, sinc)
LT_UNARY(sqrt, sqrt)
LT_UNARY(rsqrt, rsqrt)
LT_UNARY(sin, sin)
LT_UNARY(cos, cos)
LT_UNARY(tan, tan)
LT_UNARY(asin, asin)
LT_UNARY(acos, acos)
LT_UNARY(atan, atan)
LT_UNARY(sinh, sinh)
LT_UNARY(cosh, cosh)
LT_UNARY(tanh, tanh)
LT_UNARY(sigmoid, sigmoid)
LT_UNARY(relu, relu)
LT_UNARY(floor, floor)
LT_UNARY(ceil, ceil)
LT_UNARY(round, round)
LT_UNARY(trunc, trunc)
LT_UNARY(sign, sign)
LT_UNARY(square, square)
LT_UNARY(reciprocal, reciprocal)

#undef LT_UNARY

lt_tensor* lt_ndtr(lt_tensor* a, int inplace) {
  try {
    clear_error();
    auto result = at::special_ndtr(a->t);
    if (inplace) {
      a->t.copy_(result);
      return a;
    }
    return wrap(result);
  }
  LT_CATCH_NULL
}

#define LT_SPECIAL_UNARY(name, function)                        \
  lt_tensor* lt_##name(lt_tensor* a, int inplace) {             \
    try {                                                       \
      clear_error();                                            \
      auto result = function(a->t);                             \
      if (inplace) {                                            \
        a->t.copy_(result);                                     \
        return a;                                               \
      }                                                         \
      return wrap(result);                                      \
    }                                                           \
    LT_CATCH_NULL                                               \
  }

LT_SPECIAL_UNARY(log_ndtr, at::special_log_ndtr)
LT_SPECIAL_UNARY(ndtri, at::special_ndtri)
LT_SPECIAL_UNARY(i0e, at::special_i0e)
LT_SPECIAL_UNARY(i1, at::special_i1)
LT_SPECIAL_UNARY(i1e, at::special_i1e)
LT_SPECIAL_UNARY(bessel_j0, at::special_bessel_j0)
LT_SPECIAL_UNARY(bessel_j1, at::special_bessel_j1)
LT_SPECIAL_UNARY(bessel_y0, at::special_bessel_y0)
LT_SPECIAL_UNARY(bessel_y1, at::special_bessel_y1)
LT_SPECIAL_UNARY(modified_bessel_k0, at::special_modified_bessel_k0)
LT_SPECIAL_UNARY(modified_bessel_k1, at::special_modified_bessel_k1)
LT_SPECIAL_UNARY(spherical_bessel_j0, at::special_spherical_bessel_j0)

lt_tensor* lt_polygamma(lt_tensor* a, int64_t order, int inplace) {
  try {
    clear_error();
    auto result = a->t.polygamma(order);
    if (inplace) {
      a->t.copy_(result);
      return a;
    }
    return wrap(result);
  }
  LT_CATCH_NULL
}

lt_tensor* lt_mvlgamma(lt_tensor* a, int64_t order, int inplace) {
  try {
    clear_error();
    auto result = a->t.mvlgamma(order);
    if (inplace) {
      a->t.copy_(result);
      return a;
    }
    return wrap(result);
  }
  LT_CATCH_NULL
}

lt_tensor* lt_igamma(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(a->t.igamma(b->t));
      return a;
    }
    return wrap(a->t.igamma(b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_igammac(lt_tensor* a, lt_tensor* b, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(a->t.igammac(b->t));
      return a;
    }
    return wrap(a->t.igammac(b->t));
  }
  LT_CATCH_NULL
}

#undef LT_SPECIAL_UNARY

lt_tensor* lt_clamp(lt_tensor* a, double lo, double hi, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.copy_(a->t.clamp(lo, hi));
      return a;
    }
    return wrap(a->t.clamp(lo, hi));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_clamp_tensor(lt_tensor* a, lt_tensor* lo, lt_tensor* hi,
                           int inplace) {
  try {
    clear_error();
    std::optional<at::Tensor> minimum;
    std::optional<at::Tensor> maximum;
    if (lo != nullptr) minimum = lo->t;
    if (hi != nullptr) maximum = hi->t;
    if (inplace) {
      a->t.clamp_(minimum, maximum);
      return a;
    }
    return wrap(a->t.clamp(minimum, maximum));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_clamp_min_tensor(lt_tensor* a, lt_tensor* minimum, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.clamp_min_(minimum->t);
      return a;
    }
    return wrap(a->t.clamp_min(minimum->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_clamp_max_tensor(lt_tensor* a, lt_tensor* maximum, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.clamp_max_(maximum->t);
      return a;
    }
    return wrap(a->t.clamp_max(maximum->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fill(lt_tensor* a, double value, int inplace) {
  try {
    clear_error();
    if (inplace) {
      a->t.fill_(value);
      return a;
    }
    return wrap(at::full_like(a->t, value));
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* linear algebra                                                     */
/* ------------------------------------------------------------------ */

lt_tensor* lt_matmul(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(a->t.matmul(b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_mm(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::mm(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_bmm(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::bmm(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_dot(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::dot(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_einsum(lt_tensor* const* tensors, int64_t n, const char* equation) {
  try {
    clear_error();
    if (equation == nullptr) {
      throw std::runtime_error("einsum: equation must be a string");
    }
    if (n <= 0 || tensors == nullptr) {
      throw std::runtime_error("einsum: at least one operand tensor is required");
    }
    std::vector<at::Tensor> operands;
    operands.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      if (tensors[i] == nullptr) {
        throw std::runtime_error(
            "einsum: null operand tensor at position " + std::to_string(i));
      }
      operands.push_back(tensors[i]->t);
    }
    return wrap(at::einsum(equation, operands));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_isnan(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::isnan(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_isinf(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::isinf(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_isfinite(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::isfinite(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_inv(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::linalg_inv(a->t));
  }
  LT_CATCH_NULL
}

int lt_linalg_inv_ex(lt_tensor* a, int check_errors,
                     lt_tensor** inverse, lt_tensor** info) {
  try {
    clear_error();
    if (inverse == nullptr || info == nullptr) {
      throw std::runtime_error("inv_ex: null output pointer");
    }
    auto result = at::linalg_inv_ex(a->t, check_errors != 0);
    *inverse = wrap(std::get<0>(result));
    *info = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_det(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::linalg_det(a->t));
  }
  LT_CATCH_NULL
}

int lt_linalg_slogdet(lt_tensor* a, lt_tensor** sign, lt_tensor** logabsdet) {
  try {
    clear_error();
    if (sign == nullptr || logabsdet == nullptr) {
      throw std::runtime_error("slogdet: null output pointer");
    }
    auto result = at::linalg_slogdet(a->t);
    *sign = wrap(std::get<0>(result));
    *logabsdet = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_lstsq(lt_tensor* a, lt_tensor* b, const char* driver,
                    double rcond, int has_rcond,
                    lt_tensor** solution, lt_tensor** residuals,
                    lt_tensor** rank, lt_tensor** singular_values) {
  try {
    clear_error();
    if (solution == nullptr || residuals == nullptr || rank == nullptr ||
        singular_values == nullptr) {
      throw std::runtime_error("lstsq: null output pointer");
    }
    std::optional<double> rcond_option;
    if (has_rcond != 0) {
      rcond_option = rcond;
    }
    std::optional<c10::string_view> driver_option;
    if (driver != nullptr) {
      driver_option = c10::string_view(driver);
    }
    auto result = at::linalg_lstsq(a->t, b->t, rcond_option, driver_option);
    *solution = wrap(std::get<0>(result));
    *residuals = wrap(std::get<1>(result));
    *rank = wrap(std::get<2>(result));
    *singular_values = wrap(std::get<3>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_solve(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::linalg_solve(a->t, b->t));
  }
  LT_CATCH_NULL
}

int lt_linalg_solve_ex(lt_tensor* a, lt_tensor* b, int left, int check_errors,
                       lt_tensor** result, lt_tensor** info) {
  try {
    clear_error();
    if (result == nullptr || info == nullptr) {
      throw std::runtime_error("solve_ex: null output pointer");
    }
    auto outputs = at::linalg_solve_ex(
        a->t, b->t, left != 0, check_errors != 0);
    *result = wrap(std::get<0>(outputs));
    *info = wrap(std::get<1>(outputs));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_solve_triangular(lt_tensor* a, lt_tensor* b,
                                      int upper, int left,
                                      int unitriangular) {
  try {
    clear_error();
    return wrap(at::linalg_solve_triangular(
        a->t, b->t, upper != 0, left != 0, unitriangular != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_cholesky(lt_tensor* a, int upper) {
  try {
    clear_error();
    return wrap(at::linalg_cholesky(a->t, upper != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_cholesky_inverse(lt_tensor* a, int upper) {
  try {
    clear_error();
    return wrap(at::cholesky_inverse(a->t, upper != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_cholesky_solve(lt_tensor* b, lt_tensor* factor,
                                    int upper) {
  try {
    clear_error();
    return wrap(at::cholesky_solve(b->t, factor->t, upper != 0));
  }
  LT_CATCH_NULL
}

int lt_linalg_cholesky_ex(lt_tensor* a, int upper, int check_errors,
                          lt_tensor** L, lt_tensor** info) {
  try {
    clear_error();
    if (L == nullptr || info == nullptr) {
      throw std::runtime_error("cholesky_ex: null output pointer");
    }
    auto result = at::linalg_cholesky_ex(a->t, upper != 0, check_errors != 0);
    *L = wrap(std::get<0>(result));
    *info = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_eigh(lt_tensor* a, const char* uplo,
                   lt_tensor** eigenvalues, lt_tensor** eigenvectors) {
  try {
    clear_error();
    if (eigenvalues == nullptr || eigenvectors == nullptr) {
      throw std::runtime_error("eigh: null output pointer");
    }
    std::string uplo_string = uplo == nullptr ? "L" : std::string(uplo);
    auto result = at::linalg_eigh(a->t, uplo_string);
    *eigenvalues = wrap(std::get<0>(result));
    *eigenvectors = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_eigvalsh(lt_tensor* a, const char* uplo) {
  try {
    clear_error();
    std::string uplo_string = uplo == nullptr ? "L" : std::string(uplo);
    return wrap(at::linalg_eigvalsh(a->t, uplo_string));
  }
  LT_CATCH_NULL
}

int lt_linalg_svd(lt_tensor* a, int full_matrices,
                  lt_tensor** U, lt_tensor** S, lt_tensor** Vh) {
  try {
    clear_error();
    if (U == nullptr || S == nullptr || Vh == nullptr) {
      throw std::runtime_error("svd: null output pointer");
    }
    auto result = at::linalg_svd(a->t, full_matrices != 0, std::nullopt);
    *U = wrap(std::get<0>(result));
    *S = wrap(std::get<1>(result));
    *Vh = wrap(std::get<2>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_qr(lt_tensor* a, const char* mode, lt_tensor** Q, lt_tensor** R) {
  try {
    clear_error();
    if (Q == nullptr || R == nullptr) {
      throw std::runtime_error("qr: null output pointer");
    }
    std::string mode_string = mode == nullptr ? "reduced" : std::string(mode);
    auto result = at::linalg_qr(a->t, mode_string);
    *Q = wrap(std::get<0>(result));
    *R = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_lu(lt_tensor* a, lt_tensor** P, lt_tensor** L, lt_tensor** U) {
  try {
    clear_error();
    if (P == nullptr || L == nullptr || U == nullptr) {
      throw std::runtime_error("lu: null output pointer");
    }
    auto result = at::linalg_lu(a->t);
    *P = wrap(std::get<0>(result));
    *L = wrap(std::get<1>(result));
    *U = wrap(std::get<2>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_lu_factor(lt_tensor* a, lt_tensor** LU, lt_tensor** pivots) {
  try {
    clear_error();
    if (LU == nullptr || pivots == nullptr) {
      throw std::runtime_error("lu_factor: null output pointer");
    }
    auto result = at::linalg_lu_factor_ex(a->t, /*pivot=*/true,
                                          /*check_errors=*/true);
    *LU = wrap(std::get<0>(result));
    *pivots = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_lu_factor_ex(lt_tensor* a, int pivot, int check_errors,
                           lt_tensor** LU, lt_tensor** pivots,
                           lt_tensor** info) {
  try {
    clear_error();
    if (LU == nullptr || pivots == nullptr || info == nullptr) {
      throw std::runtime_error("lu_factor_ex: null output pointer");
    }
    auto result = at::linalg_lu_factor_ex(
        a->t, pivot != 0, check_errors != 0);
    *LU = wrap(std::get<0>(result));
    *pivots = wrap(std::get<1>(result));
    *info = wrap(std::get<2>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_lu_solve(lt_tensor* LU, lt_tensor* pivots,
                              lt_tensor* b, int left, int adjoint) {
  try {
    clear_error();
    return wrap(at::linalg_lu_solve(
        LU->t, pivots->t, b->t, left != 0, adjoint != 0));
  }
  LT_CATCH_NULL
}

int lt_linalg_ldl_factor(lt_tensor* a, int hermitian,
                         lt_tensor** LD, lt_tensor** pivots) {
  try {
    clear_error();
    if (LD == nullptr || pivots == nullptr) {
      throw std::runtime_error("ldl_factor: null output pointer");
    }
    // libtorch 2.5 maps the sytrf positive-info code to an internal assertion
    // in linalg_ldl_factor, so factor without its error check and raise a
    // stable message ourselves when any batch element is singular.
    auto result = at::linalg_ldl_factor_ex(
        a->t, hermitian != 0, /*check_errors=*/false);
    const at::Tensor& info = std::get<2>(result);
    if (info.numel() > 0 && info.ne(0).any().item<bool>()) {
      throw std::runtime_error(
          "ldl_factor: the matrix is singular; use ldl_factor_ex to "
          "inspect info");
    }
    *LD = wrap(std::get<0>(result));
    *pivots = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_linalg_ldl_factor_ex(lt_tensor* a, int hermitian, int check_errors,
                            lt_tensor** LD, lt_tensor** pivots,
                            lt_tensor** info) {
  try {
    clear_error();
    if (LD == nullptr || pivots == nullptr || info == nullptr) {
      throw std::runtime_error("ldl_factor_ex: null output pointer");
    }
    // See lt_linalg_ldl_factor: ATen's check_errors path maps the sytrf
    // positive info to an internal assertion, so check it ourselves.
    auto result = at::linalg_ldl_factor_ex(
        a->t, hermitian != 0, /*check_errors=*/false);
    const at::Tensor& info_tensor = std::get<2>(result);
    if (check_errors != 0 && info_tensor.numel() > 0 &&
        info_tensor.ne(0).any().item<bool>()) {
      throw std::runtime_error(
          "ldl_factor_ex: the matrix is singular (positive info)");
    }
    *LD = wrap(std::get<0>(result));
    *pivots = wrap(std::get<1>(result));
    *info = wrap(info_tensor);
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_ldl_solve(lt_tensor* LD, lt_tensor* pivots,
                               lt_tensor* b, int hermitian) {
  try {
    clear_error();
    return wrap(at::linalg_ldl_solve(
        LD->t, pivots->t, b->t, hermitian != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_pinv(lt_tensor* a, double atol, double rtol,
                          int has_atol, int has_rtol) {
  try {
    clear_error();
    std::optional<double> atol_option;
    if (has_atol != 0) {
      atol_option = atol;
    }
    std::optional<double> rtol_option;
    if (has_rtol != 0) {
      rtol_option = rtol;
    }
    return wrap(at::linalg_pinv(a->t, atol_option, rtol_option,
                                /*hermitian=*/false));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_matrix_exp(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::linalg_matrix_exp(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_linalg_householder_product(lt_tensor* a, lt_tensor* tau) {
  try {
    clear_error();
    return wrap(at::linalg_householder_product(a->t, tau->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_mv(lt_tensor* a, lt_tensor* v) {
  try {
    clear_error();
    return wrap(at::mv(a->t, v->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_outer(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::outer(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_addmm(lt_tensor* self, lt_tensor* a, lt_tensor* b,
                    double beta, double alpha) {
  try {
    clear_error();
    return wrap(at::addmm(self->t, a->t, b->t, beta, alpha));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_baddbmm(lt_tensor* self, lt_tensor* a, lt_tensor* b,
                      double beta, double alpha) {
  try {
    clear_error();
    return wrap(at::baddbmm(self->t, a->t, b->t, beta, alpha));
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* neural-network primitives                                          */
/* ------------------------------------------------------------------ */

lt_tensor* lt_fused_softmax(lt_tensor* a) {
  try {
    clear_error();
    auto outputs = FusedSoftmaxFunction::apply(a->t);
    if (outputs.empty()) {
      throw std::runtime_error("fused softmax returned no output");
    }
    return wrap(outputs[0]);
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  } catch (...) {
    set_error("unknown native error in fused softmax");
    return nullptr;
  }
}

lt_tensor* lt_softmax(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "softmax");
    return wrap(at::softmax(a->t, d));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fused_log_softmax(lt_tensor* a) {
  try {
    clear_error();
    auto outputs = FusedLogSoftmaxFunction::apply(a->t);
    if (outputs.empty()) {
      throw std::runtime_error("fused log_softmax returned no output");
    }
    return wrap(outputs[0]);
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  } catch (...) {
    set_error("unknown native error in fused log_softmax");
    return nullptr;
  }
}

lt_tensor* lt_log_softmax(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "log_softmax");
    return wrap(at::log_softmax(a->t, d));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_conv2d(
    lt_tensor* input, lt_tensor* weight, const lt_tensor* bias,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dilation_h, int64_t dilation_w,
    int64_t groups) {
  try {
    clear_error();
    std::optional<at::Tensor> bias_tensor;
    if (bias != nullptr) {
      bias_tensor = bias->t;
    }
    return wrap(at::conv2d(
        input->t, weight->t, bias_tensor,
        at::IntArrayRef({stride_h, stride_w}),
        at::IntArrayRef({pad_h, pad_w}),
        at::IntArrayRef({dilation_h, dilation_w}),
        groups));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_conv_transpose2d(
    lt_tensor* input, lt_tensor* weight, const lt_tensor* bias,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t output_pad_h, int64_t output_pad_w,
    int64_t dilation_h, int64_t dilation_w,
    int64_t groups) {
  try {
    clear_error();
    std::optional<at::Tensor> bias_tensor;
    if (bias != nullptr) {
      bias_tensor = bias->t;
    }
    return wrap(at::conv_transpose2d(
        input->t, weight->t, bias_tensor,
        at::IntArrayRef({stride_h, stride_w}),
        at::IntArrayRef({pad_h, pad_w}),
        at::IntArrayRef({output_pad_h, output_pad_w}),
        groups,
        at::IntArrayRef({dilation_h, dilation_w})));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_max_pool2d(
    lt_tensor* input,
    int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dilation_h, int64_t dilation_w,
    int ceil_mode) {
  try {
    clear_error();
    return wrap(at::max_pool2d(
        input->t,
        at::IntArrayRef({kernel_h, kernel_w}),
        at::IntArrayRef({stride_h, stride_w}),
        at::IntArrayRef({pad_h, pad_w}),
        at::IntArrayRef({dilation_h, dilation_w}),
        ceil_mode != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_avg_pool2d(
    lt_tensor* input,
    int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int ceil_mode, int count_include_pad) {
  try {
    clear_error();
    return wrap(at::avg_pool2d(
        input->t,
        at::IntArrayRef({kernel_h, kernel_w}),
        at::IntArrayRef({stride_h, stride_w}),
        at::IntArrayRef({pad_h, pad_w}),
        ceil_mode != 0,
        count_include_pad != 0));
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* interpolation / upsampling                                         */
/* ------------------------------------------------------------------ */

lt_tensor* lt_upsample_nearest1d(
    lt_tensor* input, int64_t out_w, int has_scale, double scale_w) {
  try {
    clear_error();
    int64_t output[1] = {out_w};
    return wrap(at::upsample_nearest1d(
        input->t, at::IntArrayRef(output, 1),
        optional_scale(has_scale, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_nearest2d(
    lt_tensor* input, int64_t out_h, int64_t out_w,
    int has_scales, double scale_h, double scale_w) {
  try {
    clear_error();
    int64_t output[2] = {out_h, out_w};
    return wrap(at::upsample_nearest2d(
        input->t, at::IntArrayRef(output, 2),
        optional_scale(has_scales, scale_h),
        optional_scale(has_scales, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_nearest3d(
    lt_tensor* input, int64_t out_d, int64_t out_h, int64_t out_w,
    int has_scales, double scale_d, double scale_h, double scale_w) {
  try {
    clear_error();
    int64_t output[3] = {out_d, out_h, out_w};
    return wrap(at::upsample_nearest3d(
        input->t, at::IntArrayRef(output, 3),
        optional_scale(has_scales, scale_d),
        optional_scale(has_scales, scale_h),
        optional_scale(has_scales, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_linear1d(
    lt_tensor* input, int64_t out_w, int align_corners,
    int has_scale, double scale_w) {
  try {
    clear_error();
    int64_t output[1] = {out_w};
    return wrap(at::upsample_linear1d(
        input->t, at::IntArrayRef(output, 1), align_corners != 0,
        optional_scale(has_scale, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_bilinear2d(
    lt_tensor* input, int64_t out_h, int64_t out_w, int align_corners,
    int has_scales, double scale_h, double scale_w) {
  try {
    clear_error();
    int64_t output[2] = {out_h, out_w};
    return wrap(at::upsample_bilinear2d(
        input->t, at::IntArrayRef(output, 2), align_corners != 0,
        optional_scale(has_scales, scale_h),
        optional_scale(has_scales, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_bicubic2d(
    lt_tensor* input, int64_t out_h, int64_t out_w, int align_corners,
    int has_scales, double scale_h, double scale_w) {
  try {
    clear_error();
    int64_t output[2] = {out_h, out_w};
    return wrap(at::upsample_bicubic2d(
        input->t, at::IntArrayRef(output, 2), align_corners != 0,
        optional_scale(has_scales, scale_h),
        optional_scale(has_scales, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_upsample_trilinear3d(
    lt_tensor* input, int64_t out_d, int64_t out_h, int64_t out_w,
    int align_corners, int has_scales,
    double scale_d, double scale_h, double scale_w) {
  try {
    clear_error();
    int64_t output[3] = {out_d, out_h, out_w};
    return wrap(at::upsample_trilinear3d(
        input->t, at::IntArrayRef(output, 3), align_corners != 0,
        optional_scale(has_scales, scale_d),
        optional_scale(has_scales, scale_h),
        optional_scale(has_scales, scale_w)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_embedding(lt_tensor* weight, lt_tensor* indices) {
  try {
    clear_error();
    if (indices->t.scalar_type() != at::kLong) {
      throw std::runtime_error("embedding: indices must be int64");
    }
    return wrap(at::embedding(weight->t, indices->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_layer_norm(
    lt_tensor* input, const lt_tensor* weight, const lt_tensor* bias,
    int64_t ndim, const int64_t* normalized_shape, double eps) {
  try {
    clear_error();
    std::optional<at::Tensor> weight_tensor;
    std::optional<at::Tensor> bias_tensor;
    if (weight != nullptr) {
      weight_tensor = weight->t;
    }
    if (bias != nullptr) {
      bias_tensor = bias->t;
    }
    return wrap(at::layer_norm(
        input->t,
        make_shape(ndim, normalized_shape),
        weight_tensor,
        bias_tensor,
        eps));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fused_cross_entropy(
    lt_tensor* input, lt_tensor* target, int64_t reduction) {
  try {
    clear_error();
    auto outputs = FusedCrossEntropyFunction::apply(
        input->t, target->t, reduction);
    if (outputs.empty()) {
      throw std::runtime_error("fused cross_entropy returned no output");
    }
    return wrap(outputs[0]);
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  } catch (...) {
    set_error("unknown native error in fused cross_entropy");
    return nullptr;
  }
}

lt_tensor* lt_cross_entropy(lt_tensor* input, lt_tensor* target, int64_t reduction) {
  try {
    clear_error();
    at::Tensor log_probabilities = at::log_softmax(input->t, 1);
    return wrap(at::nll_loss(
        log_probabilities, target->t, std::nullopt, reduction, -100));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_nll_loss(lt_tensor* input, lt_tensor* target, int64_t reduction) {
  try {
    clear_error();
    return wrap(at::nll_loss(input->t, target->t, std::nullopt, reduction, -100));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_binary_cross_entropy_with_logits(
    lt_tensor* input, lt_tensor* target, int64_t reduction) {
  try {
    clear_error();
    return wrap(at::binary_cross_entropy_with_logits(
        input->t, target->t, std::nullopt, std::nullopt, reduction));
  }
  LT_CATCH_NULL
}

int lt_uniform_(lt_tensor* t, double low, double high) {
  try {
    clear_error();
    t->t.uniform_(low, high);
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_pad(
    lt_tensor* a, int64_t npad, const int64_t* pad, const char* mode,
    int has_value, double value) {
  try {
    clear_error();
    if (mode == nullptr) {
      throw std::runtime_error("pad: null mode");
    }
    if (npad < 0 || (npad > 0 && pad == nullptr)) {
      throw std::runtime_error("pad: invalid padding table");
    }
    std::string mode_string(mode);
    std::optional<double> pad_value;
    if (has_value) {
      pad_value = value;
    }
    return wrap(at::pad(
        a->t, at::IntArrayRef(pad, static_cast<size_t>(npad)),
        mode_string, pad_value));
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* shape manipulation                                                 */
/* ------------------------------------------------------------------ */

lt_tensor* lt_reshape(lt_tensor* a, int64_t ndim, const int64_t* sizes) {
  try {
    clear_error();
    return wrap(a->t.reshape(make_shape(ndim, sizes)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_view(lt_tensor* a, int64_t ndim, const int64_t* sizes) {
  try {
    clear_error();
    return wrap(a->t.view(make_shape(ndim, sizes)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_transpose(lt_tensor* a, int64_t d0, int64_t d1) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    int64_t dim0 = resolve_dim(d0, ndim, "transpose");
    int64_t dim1 = resolve_dim(d1, ndim, "transpose");
    return wrap(a->t.transpose(dim0, dim1));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_t(lt_tensor* a) {
  try {
    clear_error();
    return wrap(a->t.t());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_permute(lt_tensor* a, int64_t ndim, const int64_t* dims) {
  try {
    clear_error();
    if (ndim != a->t.dim()) {
      throw std::runtime_error(
          "permute: expected " + std::to_string(a->t.dim()) +
          " dimensions, got " + std::to_string(ndim));
    }
    std::vector<int64_t> resolved;
    resolved.reserve(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
      resolved.push_back(resolve_dim(dims[i], ndim, "permute"));
    }
    return wrap(a->t.permute(resolved));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_squeeze(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "squeeze");
    return wrap(a->t.squeeze(d));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_squeeze_all(lt_tensor* a) {
  try {
    clear_error();
    return wrap(a->t.squeeze());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_unsqueeze(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    int64_t d = dim;
    if (d < 0) {
      d += ndim + 1;
    }
    if (d < 0 || d > ndim) {
      throw std::runtime_error(
          "unsqueeze: dimension " + std::to_string(dim) + " out of range");
    }
    return wrap(a->t.unsqueeze(d));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_squeeze_(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "squeeze_");
    a->t.squeeze_(d);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_squeeze_all_(lt_tensor* a) {
  try {
    clear_error();
    a->t.squeeze_();
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_unsqueeze_(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    int64_t d = dim;
    if (d < 0) {
      d += ndim + 1;
    }
    if (d < 0 || d > ndim) {
      throw std::runtime_error(
          "unsqueeze_: dimension " + std::to_string(dim) + " out of range");
    }
    a->t.unsqueeze_(d);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_flatten(lt_tensor* a, int64_t start, int64_t end) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    int64_t s = resolve_dim(start, ndim, "flatten");
    int64_t e = end;
    if (e < 0) {
      e += ndim;
    }
    if (e < s || e >= ndim) {
      throw std::runtime_error("flatten: invalid end dimension");
    }
    // Lay the flattened range out explicitly instead of Tensor::flatten,
    // whose ArrayRef overload resolves to a single dimension in some
    // libtorch builds.
    std::vector<int64_t> shape;
    int64_t merged = 1;
    for (int64_t i = 0; i < ndim; ++i) {
      if (i < s) {
        shape.push_back(a->t.size(i));
      } else if (i <= e) {
        merged *= a->t.size(i);
      }
    }
    shape.push_back(merged);
    for (int64_t i = e + 1; i < ndim; ++i) {
      shape.push_back(a->t.size(i));
    }
    return wrap(a->t.reshape(shape));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_expand(lt_tensor* a, int64_t ndim, const int64_t* sizes) {
  try {
    clear_error();
    return wrap(a->t.expand(make_shape(ndim, sizes)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_unfold(lt_tensor* a, int64_t dim, int64_t size, int64_t step) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "unfold");
    return wrap(a->t.unfold(d, size, step));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_as_strided(
    lt_tensor* a, int64_t ndim, const int64_t* sizes,
    const int64_t* strides, int has_storage_offset, int64_t storage_offset) {
  try {
    clear_error();
    if (ndim > 0 && (sizes == nullptr || strides == nullptr)) {
      throw std::runtime_error("as_strided: null shape pointer");
    }
    std::vector<int64_t> shape = make_shape(ndim, sizes);
    std::vector<int64_t> stride_vec;
    stride_vec.reserve(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
      stride_vec.push_back(strides[i]);
    }
    std::optional<int64_t> offset;
    if (has_storage_offset) {
      offset = storage_offset;
    }
    return wrap(a->t.as_strided(shape, stride_vec, offset));
  }
  LT_CATCH_NULL
}

/* ------------------------------------------------------------------ */
/* indexing                                                           */
/* ------------------------------------------------------------------ */

lt_tensor* lt_select(lt_tensor* a, int64_t dim, int64_t index) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "select");
    int64_t i = resolve_index(index, a->t.size(d), "select");
    return wrap(a->t.select(d, i));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_narrow(lt_tensor* a, int64_t dim, int64_t start, int64_t length) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "narrow");
    int64_t size = a->t.size(d);
    int64_t s = start;
    if (s < 0) {
      s += size;
    }
    if (s < 0 || s > size) {
      throw std::runtime_error("narrow: start out of range");
    }
    if (length < 0) {
      throw std::runtime_error("narrow: negative length");
    }
    return wrap(a->t.narrow(d, s, std::min(length, size - s)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_slice(lt_tensor* a, int64_t dim, int64_t start, int64_t stop, int64_t step) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "slice");
    int64_t size = a->t.size(d);
    int64_t s = start < 0 ? start + size : start;
    int64_t e = stop < 0 ? stop + size : stop;
    if (s < 0) {
      s = 0;
    }
    if (e > size) {
      e = size;
    }
    if (s > size || e < 0 || e < s) {
      throw std::runtime_error("slice: invalid range");
    }
    if (step <= 0) {
      throw std::runtime_error("slice: step must be positive");
    }
    return wrap(a->t.slice(d, s, e, step));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_flip(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "flip");
    return wrap(a->t.flip(at::IntArrayRef(&d, 1)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_cat(lt_tensor* const* tensors, int64_t n, int64_t dim) {
  try {
    clear_error();
    if (n <= 0 || tensors == nullptr) {
      throw std::runtime_error("cat: empty tensor list");
    }
    std::vector<at::Tensor> values;
    values.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      values.push_back(tensors[i]->t);
    }
    return wrap(at::cat(values, dim));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_stack(lt_tensor* const* tensors, int64_t n, int64_t dim) {
  try {
    clear_error();
    if (n <= 0 || tensors == nullptr) {
      throw std::runtime_error("stack: empty tensor list");
    }
    std::vector<at::Tensor> values;
    values.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      values.push_back(tensors[i]->t);
    }
    return wrap(at::stack(values, dim));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_where(lt_tensor* cond, lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::where(cond->t, a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_fill(lt_tensor* a, lt_tensor* mask, double value) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_fill: mask must be a bool tensor");
    }
    return wrap(a->t.masked_fill(mask->t, value));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_fill_tensor(lt_tensor* a, lt_tensor* mask,
                                 lt_tensor* value) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_fill: mask must be a bool tensor");
    }
    return wrap(a->t.masked_fill(mask->t, value->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_select(lt_tensor* a, lt_tensor* mask) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_select: mask must be a bool tensor");
    }
    return wrap(at::masked_select(a->t, mask->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_scatter(lt_tensor* a, lt_tensor* mask, lt_tensor* source) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_scatter: mask must be a bool tensor");
    }
    return wrap(a->t.masked_scatter(mask->t, source->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_fill_(lt_tensor* a, lt_tensor* mask, double value) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_fill_: mask must be a bool tensor");
    }
    a->t.masked_fill_(mask->t, value);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_fill_tensor_(lt_tensor* a, lt_tensor* mask,
                                  lt_tensor* value) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_fill_: mask must be a bool tensor");
    }
    a->t.masked_fill_(mask->t, value->t);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_masked_scatter_(lt_tensor* a, lt_tensor* mask,
                              lt_tensor* source) {
  try {
    clear_error();
    if (mask->t.scalar_type() != at::kBool) {
      throw std::runtime_error("masked_scatter_: mask must be a bool tensor");
    }
    a->t.masked_scatter_(mask->t, source->t);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_fill(lt_tensor* a, int64_t dim, lt_tensor* index,
                         double value) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_fill");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_fill: index must be int64");
    }
    return wrap(at::index_fill(a->t, d, index->t, at::Scalar(value)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_fill_(lt_tensor* a, int64_t dim, lt_tensor* index,
                          double value) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_fill_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_fill_: index must be int64");
    }
    a->t.index_fill_(d, index->t, at::Scalar(value));
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_select(lt_tensor* a, int64_t dim, lt_tensor* indices) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_select");
    if (indices->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_select: indices must be int64");
    }
    return wrap(a->t.index_select(d, indices->t));
  }
  LT_CATCH_NULL
}

int lt_index_select_batch(lt_tensor* a, int64_t dim,
                          lt_tensor* const* indices, int64_t count,
                          lt_tensor** outputs) {
  try {
    clear_error();
    if (indices == nullptr || outputs == nullptr) {
      throw std::runtime_error("index_select_batch: null array");
    }
    if (count < 0) {
      throw std::runtime_error("index_select_batch: negative count");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "index_select_batch");
    std::vector<at::Tensor> results;
    results.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
      if (indices[i] == nullptr) {
        throw std::runtime_error("index_select_batch: null index tensor");
      }
      if (indices[i]->t.scalar_type() != at::kLong) {
        throw std::runtime_error("index_select_batch: indices must be int64");
      }
      results.push_back(a->t.index_select(d, indices[i]->t));
    }
    for (int64_t i = 0; i < count; ++i) {
      outputs[i] = wrap(std::move(results[static_cast<size_t>(i)]));
    }
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_nonzero(lt_tensor* a) {
  try {
    clear_error();
    return wrap(a->t.nonzero());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_gather(lt_tensor* a, int64_t dim, lt_tensor* index) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "gather");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("gather: index must be int64");
    }
    return wrap(at::gather(a->t, d, index->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter(lt_tensor* a, int64_t dim, lt_tensor* index, lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter: index must be int64");
    }
    return wrap(at::scatter(a->t, d, index->t, src->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter_add(lt_tensor* a, int64_t dim, lt_tensor* index,
                          lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter_add");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter_add: index must be int64");
    }
    return wrap(at::scatter_add(a->t, d, index->t, src->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter_add_(lt_tensor* a, int64_t dim, lt_tensor* index,
                           lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter_add_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter_add_: index must be int64");
    }
    a->t.scatter_add_(d, index->t, src->t);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter_(lt_tensor* a, int64_t dim, lt_tensor* index,
                       lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter_: index must be int64");
    }
    a->t.scatter_(d, index->t, src->t);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter_value_(lt_tensor* a, int64_t dim, lt_tensor* index,
                             double value) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter_: index must be int64");
    }
    a->t.scatter_(d, index->t, scalar_for(a->t, value));
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_add(lt_tensor* a, int64_t dim, lt_tensor* index,
                        lt_tensor* src, double alpha) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_add");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_add: index must be int64");
    }
    return wrap(at::index_add(a->t, d, index->t, src->t, at::Scalar(alpha)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_add_(lt_tensor* a, int64_t dim, lt_tensor* index,
                         lt_tensor* src, double alpha) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_add_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_add_: index must be int64");
    }
    a->t.index_add_(d, index->t, src->t, at::Scalar(alpha));
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_zeta(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::special_zeta(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_gammainc(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::special_gammainc(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_gammaincc(lt_tensor* a, lt_tensor* b) {
  try {
    clear_error();
    return wrap(at::special_gammaincc(a->t, b->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_modified_bessel_i0(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::special_modified_bessel_i0(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_modified_bessel_i1(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::special_modified_bessel_i1(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scaled_modified_bessel_k0(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::special_scaled_modified_bessel_k0(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_airy_ai(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::special_airy_ai(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scaled_modified_bessel_k1(lt_tensor* a) {
  try {
    clear_error();
    return wrap(at::special_scaled_modified_bessel_k1(a->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_multigammaln(lt_tensor* a, int64_t p) {
  try {
    clear_error();
    return wrap(at::special_multigammaln(a->t, p));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_cartesian_prod(lt_tensor* const* tensors, int64_t count) {
  try {
    clear_error();
    if (count <= 0 || tensors == nullptr)
      throw std::runtime_error("cartesian_prod: at least one tensor is required");
    std::vector<at::Tensor> list;
    list.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
      if (tensors[i] == nullptr)
        throw std::runtime_error("cartesian_prod: null tensor");
      list.push_back(tensors[i]->t);
    }
    return wrap(at::cartesian_prod(at::TensorList(list)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_searchsorted(lt_tensor* sorted, lt_tensor* values, int right) {
  try {
    clear_error();
    return wrap(at::searchsorted(sorted->t, values->t, false, right != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_put(lt_tensor* a, lt_tensor* index, lt_tensor* src,
                  int accumulate) {
  try {
    clear_error();
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("put: index must be int64");
    }
    return wrap(at::put(a->t, index->t, src->t, accumulate != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_put_(lt_tensor* a, lt_tensor* index, lt_tensor* src,
                   int accumulate) {
  try {
    clear_error();
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("put_: index must be int64");
    }
    a->t.put_(index->t, src->t, accumulate != 0);
    return a;
  }
  LT_CATCH_NULL
}

static c10::List<std::optional<at::Tensor>> index_put_indices(
    lt_tensor* const* indices, int64_t count) {
  if (count <= 0 || indices == nullptr) {
    throw std::runtime_error(
        "index_put: at least one index tensor is required");
  }
  c10::List<std::optional<at::Tensor>> list;
  list.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    if (indices[i] == nullptr) {
      throw std::runtime_error("index_put: null index tensor");
    }
    list.push_back(indices[i]->t);
  }
  return list;
}

lt_tensor* lt_index_put(lt_tensor* a, lt_tensor* const* indices,
                        int64_t count, lt_tensor* values, int accumulate) {
  try {
    clear_error();
    auto list = index_put_indices(indices, count);
    return wrap(at::index_put(a->t, list, values->t, accumulate != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_put_(lt_tensor* a, lt_tensor* const* indices,
                         int64_t count, lt_tensor* values, int accumulate) {
  try {
    clear_error();
    auto list = index_put_indices(indices, count);
    a->t.index_put_(list, values->t, accumulate != 0);
    return a;
  }
  LT_CATCH_NULL
}

lt_tensor* lt_select_scatter(lt_tensor* a, lt_tensor* src, int64_t dim,
                             int64_t index) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "select_scatter");
    return wrap(at::select_scatter(a->t, src->t, d, index));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_diagonal_scatter(lt_tensor* a, lt_tensor* src, int64_t offset,
                               int64_t dim1, int64_t dim2) {
  try {
    clear_error();
    int64_t d1 = resolve_dim(dim1, a->t.dim(), "diagonal_scatter");
    int64_t d2 = resolve_dim(dim2, a->t.dim(), "diagonal_scatter");
    return wrap(at::diagonal_scatter(a->t, src->t, offset, d1, d2));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_slice_scatter(lt_tensor* a, lt_tensor* src, int64_t dim,
                            int64_t start, int64_t end, int64_t step) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "slice_scatter");
    return wrap(at::slice_scatter(a->t, src->t, d, start, end, step));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_scatter_reduce(lt_tensor* a, int64_t dim, lt_tensor* index,
                             lt_tensor* src, const char* reduce,
                             int include_self) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "scatter_reduce");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("scatter_reduce: index must be int64");
    }
    return wrap(at::scatter_reduce(a->t, d, index->t, src->t, reduce,
                                   include_self != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_reduce(lt_tensor* a, int64_t dim, lt_tensor* index,
                           lt_tensor* src, const char* reduce,
                           int include_self) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_reduce");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_reduce: index must be int64");
    }
    return wrap(at::index_reduce(a->t, d, index->t, src->t, reduce,
                                 include_self != 0));
  }
  LT_CATCH_NULL
}

int lt_histogram(lt_tensor* a, int64_t bins, int has_range, double minimum,
                 double maximum, lt_tensor* weight, lt_tensor** hist,
                 lt_tensor** edges) {
  try {
    clear_error();
    if (hist == nullptr || edges == nullptr) {
      throw std::runtime_error("histogram: null output pointer");
    }
    std::optional<at::ArrayRef<double>> range;
    double bounds[2];
    if (has_range) {
      bounds[0] = minimum;
      bounds[1] = maximum;
      range = at::ArrayRef<double>(bounds, 2);
    }
    std::optional<at::Tensor> optional_weight;
    if (weight != nullptr)
      optional_weight = weight->t;
    auto result = at::histogram(a->t, bins, range, optional_weight, false);
    *hist = wrap(std::get<0>(result));
    *edges = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_tensor_split_sections(lt_tensor* a, int64_t sections, int64_t dim,
                             int64_t max_outputs, lt_tensor** outputs,
                             int64_t* count) {
  try {
    clear_error();
    if (count == nullptr || (max_outputs > 0 && outputs == nullptr)) {
      throw std::runtime_error("tensor_split: null output");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "tensor_split");
    auto parts = at::tensor_split(a->t, sections, d);
    if (static_cast<int64_t>(parts.size()) > max_outputs) {
      throw std::runtime_error("tensor_split: too many sections");
    }
    for (size_t i = 0; i < parts.size(); ++i) {
      outputs[i] = wrap(std::move(parts[i]));
    }
    *count = static_cast<int64_t>(parts.size());
    return 0;
  }
  LT_CATCH_INT
}

int lt_tensor_split_indices(lt_tensor* a, const int64_t* indices,
                            int64_t count, int64_t dim,
                            int64_t max_outputs, lt_tensor** outputs,
                            int64_t* out_count) {
  try {
    clear_error();
    if (out_count == nullptr || (max_outputs > 0 && outputs == nullptr) ||
        (count > 0 && indices == nullptr)) {
      throw std::runtime_error("tensor_split: null output");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "tensor_split");
    auto parts = at::tensor_split(a->t, at::IntArrayRef(indices, count), d);
    if (static_cast<int64_t>(parts.size()) > max_outputs) {
      throw std::runtime_error("tensor_split: too many sections");
    }
    for (size_t i = 0; i < parts.size(); ++i) {
      outputs[i] = wrap(std::move(parts[i]));
    }
    *out_count = static_cast<int64_t>(parts.size());
    return 0;
  }
  LT_CATCH_INT
}

int lt_histogram_edges(lt_tensor* a, lt_tensor* bins, lt_tensor* weight,
                       lt_tensor** hist, lt_tensor** edges) {
  try {
    clear_error();
    if (hist == nullptr || edges == nullptr) {
      throw std::runtime_error("histogram: null output pointer");
    }
    std::optional<at::Tensor> optional_weight;
    if (weight != nullptr)
      optional_weight = weight->t;
    auto result = at::histogram(a->t, bins->t, optional_weight, false);
    *hist = wrap(std::get<0>(result));
    *edges = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_unique_consecutive(lt_tensor* a, int return_inverse,
                          int return_counts, lt_tensor** values,
                          lt_tensor** inverse, lt_tensor** counts) {
  try {
    clear_error();
    if (values == nullptr)
      throw std::runtime_error("unique_consecutive: null output pointer");
    auto result = at::unique_consecutive(a->t, return_inverse != 0,
                                         return_counts != 0, std::nullopt);
    *values = wrap(std::get<0>(result));
    if (inverse != nullptr && return_inverse)
      *inverse = wrap(std::get<1>(result));
    if (counts != nullptr && return_counts)
      *counts = wrap(std::get<2>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_index_copy(lt_tensor* a, int64_t dim, lt_tensor* index,
                         lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_copy");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_copy: index must be int64");
    }
    return wrap(at::index_copy(a->t, d, index->t, src->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_index_copy_(lt_tensor* a, int64_t dim, lt_tensor* index,
                          lt_tensor* src) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "index_copy_");
    if (index->t.scalar_type() != at::kLong) {
      throw std::runtime_error("index_copy_: index must be int64");
    }
    a->t.index_copy_(d, index->t, src->t);
    return a;
  }
  LT_CATCH_NULL
}

int lt_sort(lt_tensor* a, int64_t dim, int descending,
            lt_tensor** values, lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr || indices == nullptr) {
      throw std::runtime_error("sort: null output pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "sort");
    auto result = a->t.sort(d, descending != 0);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_topk(lt_tensor* a, int64_t k, int64_t dim, int largest, int sorted,
            lt_tensor** values, lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr || indices == nullptr) {
      throw std::runtime_error("topk: null output pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "topk");
    auto result = a->t.topk(k, d, largest != 0, sorted != 0);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_unique(lt_tensor* a, int sorted, int return_inverse, int return_counts,
              lt_tensor** values, lt_tensor** inverse, lt_tensor** counts) {
  try {
    clear_error();
    if (values == nullptr) {
      throw std::runtime_error("unique: null output pointer");
    }
    auto result = at::_unique2(
        a->t, sorted != 0, return_inverse != 0, return_counts != 0);
    *values = wrap(std::get<0>(result));
    if (inverse != nullptr && return_inverse) {
      *inverse = wrap(std::get<1>(result));
    } else if (inverse != nullptr) {
      *inverse = nullptr;
    }
    if (counts != nullptr && return_counts) {
      *counts = wrap(std::get<2>(result));
    } else if (counts != nullptr) {
      *counts = nullptr;
    }
    return 0;
  }
  LT_CATCH_INT
}

/* ------------------------------------------------------------------ */
/* reductions                                                         */
/* ------------------------------------------------------------------ */

#define LT_REDUCE(name, method)                                          \
  lt_tensor* lt_##name(lt_tensor* a, int64_t dim, int keepdim) {         \
    try {                                                                \
      clear_error();                                                     \
      int64_t ndim = a->t.dim();                                         \
      bool keep = keepdim != 0;                                          \
      if (dim == LT_ALL_DIMS) {                                          \
        if (keep) {                                                      \
          std::vector<int64_t> dims = all_dims(ndim);                    \
          return wrap(a->t.method(dims, true));                          \
        }                                                                \
        return wrap(a->t.method());                                      \
      }                                                                  \
      int64_t d = resolve_dim(dim, ndim, #name);                         \
      return wrap(a->t.method(at::IntArrayRef(&d, 1), keep));            \
    }                                                                    \
    LT_CATCH_NULL                                                        \
  }

LT_REDUCE(sum, sum)
LT_REDUCE(mean, mean)

#undef LT_REDUCE

lt_tensor* lt_prod(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    bool keep = keepdim != 0;
    if (dim == LT_ALL_DIMS) {
      at::Tensor value = a->t.prod();
      if (keep) {
        std::vector<int64_t> shape(static_cast<size_t>(ndim), 1);
        value = value.reshape(shape);
      }
      return wrap(value);
    }
    int64_t d = resolve_dim(dim, ndim, "prod");
    return wrap(a->t.prod(d, keep));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_max(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    bool keep = keepdim != 0;
    if (dim == LT_ALL_DIMS) {
      if (keep) {
        std::vector<int64_t> dims = all_dims(ndim);
        return wrap(at::amax(a->t, dims, true));
      }
      return wrap(a->t.max());
    }
    int64_t d = resolve_dim(dim, ndim, "max");
    return wrap(std::get<0>(a->t.max(d, keep)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_min(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    int64_t ndim = a->t.dim();
    bool keep = keepdim != 0;
    if (dim == LT_ALL_DIMS) {
      if (keep) {
        std::vector<int64_t> dims = all_dims(ndim);
        return wrap(at::amin(a->t, dims, true));
      }
      return wrap(a->t.min());
    }
    int64_t d = resolve_dim(dim, ndim, "min");
    return wrap(std::get<0>(a->t.min(d, keep)));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_argmax(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    if (dim == LT_ALL_DIMS) {
      return wrap(a->t.argmax());
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "argmax");
    return wrap(a->t.argmax(d, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_argmin(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    if (dim == LT_ALL_DIMS) {
      return wrap(a->t.argmin());
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "argmin");
    return wrap(a->t.argmin(d, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_var(lt_tensor* a, int64_t dim, int keepdim, int unbiased) {
  try {
    clear_error();
    return wrap(variance_impl(a->t, dim, keepdim != 0, unbiased != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_std(lt_tensor* a, int64_t dim, int keepdim, int unbiased) {
  try {
    clear_error();
    return wrap(variance_impl(a->t, dim, keepdim != 0, unbiased != 0).sqrt());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_sum_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                       int keepdim) {
  try {
    clear_error();
    std::vector<int64_t> resolved = resolve_dims(dims, ndim, a->t.dim(), "sum");
    return wrap(a->t.sum(resolved, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_mean_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                        int keepdim) {
  try {
    clear_error();
    std::vector<int64_t> resolved =
        resolve_dims(dims, ndim, a->t.dim(), "mean");
    return wrap(a->t.mean(resolved, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_prod_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                        int keepdim) {
  try {
    clear_error();
    std::vector<int64_t> resolved =
        resolve_dims(dims, ndim, a->t.dim(), "prod");
    return wrap(prod_dims_impl(a->t, resolved, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_max_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                       int keepdim) {
  try {
    clear_error();
    std::vector<int64_t> resolved = resolve_dims(dims, ndim, a->t.dim(), "max");
    return wrap(at::amax(a->t, resolved, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_min_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                       int keepdim) {
  try {
    clear_error();
    std::vector<int64_t> resolved = resolve_dims(dims, ndim, a->t.dim(), "min");
    return wrap(at::amin(a->t, resolved, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_var_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                       int keepdim, int unbiased) {
  try {
    clear_error();
    std::vector<int64_t> resolved = resolve_dims(dims, ndim, a->t.dim(), "var");
    return wrap(variance_dims_impl(a->t, resolved, keepdim != 0, unbiased != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_std_dims(lt_tensor* a, int64_t ndim, const int64_t* dims,
                       int keepdim, int unbiased) {
  try {
    clear_error();
    std::vector<int64_t> resolved = resolve_dims(dims, ndim, a->t.dim(), "std");
    return wrap(
        variance_dims_impl(a->t, resolved, keepdim != 0, unbiased != 0).sqrt());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_norm(lt_tensor* a, double p, int64_t dim, int keepdim) {
  try {
    clear_error();
    return wrap(norm_impl(a->t, p, dim, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_cumsum(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "cumsum");
    return wrap(a->t.cumsum(d));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_cumprod(lt_tensor* a, int64_t dim) {
  try {
    clear_error();
    int64_t d = resolve_dim(dim, a->t.dim(), "cumprod");
    return wrap(a->t.cumprod(d));
  }
  LT_CATCH_NULL
}

int lt_cummax(lt_tensor* a, int64_t dim, lt_tensor** values,
              lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr || indices == nullptr) {
      throw std::runtime_error("cummax: null output pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "cummax");
    auto result = a->t.cummax(d);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_cummin(lt_tensor* a, int64_t dim, lt_tensor** values,
              lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr || indices == nullptr) {
      throw std::runtime_error("cummin: null output pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "cummin");
    auto result = a->t.cummin(d);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_mode(lt_tensor* a, int64_t dim, int keepdim, lt_tensor** values,
            lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr || indices == nullptr) {
      throw std::runtime_error("mode: null output pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "mode");
    auto result = a->t.mode(d, keepdim != 0);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

int lt_nanmedian(lt_tensor* a, int64_t dim, int has_dim, int keepdim,
                 lt_tensor** values, lt_tensor** indices) {
  try {
    clear_error();
    if (values == nullptr) {
      throw std::runtime_error("nanmedian: null output pointer");
    }
    if (!has_dim) {
      *values = wrap(a->t.nanmedian());
      if (indices != nullptr) {
        *indices = nullptr;
      }
      return 0;
    }
    if (indices == nullptr) {
      throw std::runtime_error("nanmedian: null index pointer");
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "nanmedian");
    auto result = a->t.nanmedian(d, keepdim != 0);
    *values = wrap(std::get<0>(result));
    *indices = wrap(std::get<1>(result));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_nanquantile(lt_tensor* a, double q, int64_t dim, int has_dim,
                          int keepdim) {
  try {
    clear_error();
    std::optional<int64_t> axis;
    if (has_dim) {
      axis = resolve_dim(dim, a->t.dim(), "nanquantile");
    }
    return wrap(a->t.nanquantile(q, axis, keepdim != 0, "linear"));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_all(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    if (dim == LT_ALL_DIMS) {
      return wrap(a->t.all());
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "all");
    return wrap(a->t.all(d, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_any(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    if (dim == LT_ALL_DIMS) {
      return wrap(a->t.any());
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "any");
    return wrap(a->t.any(d, keepdim != 0));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_logsumexp(lt_tensor* a, int64_t dim, int keepdim) {
  try {
    clear_error();
    if (dim == LT_ALL_DIMS) {
      std::vector<int64_t> dims = all_dims(a->t.dim());
      return wrap(at::logsumexp(a->t, dims, keepdim != 0));
    }
    int64_t d = resolve_dim(dim, a->t.dim(), "logsumexp");
    return wrap(at::logsumexp(a->t, at::IntArrayRef(&d, 1), keepdim != 0));
  }
  LT_CATCH_NULL
}

int lt_normal_(lt_tensor* a, double mean, double std) {
  try {
    clear_error();
    a->t.normal_(mean, std);
    return 0;
  }
  LT_CATCH_INT
}

int lt_exponential_(lt_tensor* a, double lambd) {
  try {
    clear_error();
    a->t.exponential_(lambd);
    return 0;
  }
  LT_CATCH_INT
}

int lt_bernoulli_(lt_tensor* a, double p) {
  try {
    clear_error();
    a->t.bernoulli_(p);
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_multinomial(lt_tensor* a, int64_t num_samples, int replacement) {
  try {
    clear_error();
    return wrap(at::multinomial(a->t, num_samples, replacement != 0));
  }
  LT_CATCH_NULL
}

void lt_set_num_threads(int num_threads) {
  at::set_num_threads(num_threads);
}

int lt_get_num_threads(void) {
  return at::get_num_threads();
}

lt_tensor* lt_fused_apply(
    lt_tensor* const* inputs, int64_t n_inputs,
    void* forward_kernel, void* backward_kernel,
    const double* scalars, int64_t n_scalars) {
  try {
    clear_error();
    if (inputs == nullptr || n_inputs < 1 || n_inputs > 8) {
      throw std::runtime_error("fused autograd supports 1..8 tensor inputs");
    }
    if (forward_kernel == nullptr || backward_kernel == nullptr) {
      throw std::runtime_error("fused autograd: null kernel pointer");
    }
    if (scalars == nullptr && n_scalars > 0) {
      throw std::runtime_error("fused autograd: null scalar pointer");
    }

    FusedKernelSpec spec;
    spec.forward = reinterpret_cast<FusedKernel>(forward_kernel);
    spec.backward = reinterpret_cast<FusedKernel>(backward_kernel);
    if (n_scalars > 0) {
      spec.scalars.assign(scalars, scalars + n_scalars);
    }
    g_fused_spec = std::move(spec);
    g_fused_pending = true;
    FusedPendingGuard guard;

    torch::autograd::variable_list outputs;
    switch (n_inputs) {
      case 1:
        outputs = FusedAutogradFunction::apply(inputs[0]->t);
        break;
      case 2:
        outputs = FusedAutogradFunction::apply(inputs[0]->t, inputs[1]->t);
        break;
      case 3:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t);
        break;
      case 4:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t);
        break;
      case 5:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t);
        break;
      case 6:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t);
        break;
      case 7:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t, inputs[6]->t);
        break;
      case 8:
        outputs = FusedAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t, inputs[6]->t, inputs[7]->t);
        break;
    }
    if (outputs.empty()) {
      throw std::runtime_error("fused autograd returned no outputs");
    }
    return wrap(outputs[0]);
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  } catch (...) {
    set_error("unknown native error in fused autograd");
    return nullptr;
  }
}

lt_tensor* lt_fused_reduce_apply(
    lt_tensor* const* inputs, int64_t n_inputs,
    void* forward_kernel, void* backward_kernel,
    const double* scalars, int64_t n_scalars) {
  try {
    clear_error();
    if (inputs == nullptr || n_inputs < 1 || n_inputs > 8) {
      throw std::runtime_error("fused reduction supports 1..8 tensor inputs");
    }
    if (forward_kernel == nullptr || backward_kernel == nullptr) {
      throw std::runtime_error("fused reduction: null kernel pointer");
    }
    if (scalars == nullptr && n_scalars > 0) {
      throw std::runtime_error("fused reduction: null scalar pointer");
    }

    FusedKernelSpec spec;
    spec.forward = reinterpret_cast<FusedKernel>(forward_kernel);
    spec.backward = reinterpret_cast<FusedKernel>(backward_kernel);
    if (n_scalars > 0) {
      spec.scalars.assign(scalars, scalars + n_scalars);
    }
    g_fused_spec = std::move(spec);
    g_fused_reduce_pending = true;
    FusedPendingGuard guard;

    torch::autograd::variable_list outputs;
    switch (n_inputs) {
      case 1:
        outputs = FusedReduceAutogradFunction::apply(inputs[0]->t);
        break;
      case 2:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t);
        break;
      case 3:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t);
        break;
      case 4:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t);
        break;
      case 5:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t);
        break;
      case 6:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t);
        break;
      case 7:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t, inputs[6]->t);
        break;
      case 8:
        outputs = FusedReduceAutogradFunction::apply(
            inputs[0]->t, inputs[1]->t, inputs[2]->t, inputs[3]->t,
            inputs[4]->t, inputs[5]->t, inputs[6]->t, inputs[7]->t);
        break;
    }
    if (outputs.empty()) {
      throw std::runtime_error("fused reduction returned no outputs");
    }
    return wrap(outputs[0]);
  } catch (const std::exception& error) {
    set_error(error);
    return nullptr;
  } catch (...) {
    set_error("unknown native error in fused reduction autograd");
    return nullptr;
  }
}

/* ------------------------------------------------------------------ */
/* grad mode                                                          */
/* ------------------------------------------------------------------ */

void lt_set_grad_enabled(int enabled) {
  at::GradMode::set_enabled(enabled != 0);
}

int lt_is_grad_enabled(void) {
  return at::GradMode::is_enabled() ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* serialization                                                      */
/* ------------------------------------------------------------------ */

int lt_save(const lt_tensor* t, const char* path) {
  try {
    clear_error();
    if (path == nullptr) {
      throw std::runtime_error("save: null path");
    }
    torch::save(t->t, std::string(path));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_load(const char* path) {
  try {
    clear_error();
    if (path == nullptr) {
      throw std::runtime_error("load: null path");
    }
    at::Tensor tensor;
    torch::load(tensor, std::string(path));
    return wrap(tensor);
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_rfft(const lt_tensor* t, int64_t n, int has_n,
                       int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    auto out = at::view_as_real(at::fft_rfft(t->t, n_opt, dim, norm_opt));
    return wrap(out.contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_fft(const lt_tensor* t, int64_t n, int has_n,
                      int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    auto out = at::view_as_real(at::fft_fft(t->t, n_opt, dim, norm_opt));
    return wrap(out.contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_ifft(const lt_tensor* t, int64_t n, int has_n,
                       int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    auto complex = at::view_as_complex(t->t.contiguous());
    auto out = at::view_as_real(at::fft_ifft(complex, n_opt, dim, norm_opt));
    return wrap(out.contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_irfft(const lt_tensor* t, int64_t n, int has_n,
                        int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    auto complex = at::view_as_complex(t->t.contiguous());
    auto out = at::fft_irfft(complex, n_opt, dim, norm_opt);
    return wrap(out.contiguous());
  }
  LT_CATCH_NULL
}

int lt_linalg_eig(const lt_tensor* a, lt_tensor** values,
                  lt_tensor** vectors) {
  try {
    clear_error();
    auto result = at::linalg_eig(a->t);
    *values = wrap(at::view_as_real(std::get<0>(result)).contiguous());
    *vectors = wrap(at::view_as_real(std::get<1>(result)).contiguous());
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_linalg_eigvals(const lt_tensor* a) {
  try {
    clear_error();
    auto result = at::linalg_eigvals(a->t);
    return wrap(at::view_as_real(result).contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_complex(const lt_tensor* real, const lt_tensor* imag) {
  try {
    clear_error();
    auto stacked = at::stack({real->t, imag->t}, -1).contiguous();
    return wrap(at::view_as_complex(stacked));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_real(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::real(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_imag(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::imag(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_conj(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::conj(t->t));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_view_as_real(const lt_tensor* t) {
  try {
    clear_error();
    return wrap(at::view_as_real(t->t).contiguous());
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_fft_c(const lt_tensor* t, int64_t n, int has_n,
                        int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    return wrap(at::fft_fft(t->t, n_opt, dim, norm_opt));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_ifft_c(const lt_tensor* t, int64_t n, int has_n,
                         int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    return wrap(at::fft_ifft(t->t, n_opt, dim, norm_opt));
  }
  LT_CATCH_NULL
}

lt_tensor* lt_fft_irfft_c(const lt_tensor* t, int64_t n, int has_n,
                          int64_t dim, const char* norm) {
  try {
    clear_error();
    std::optional<int64_t> n_opt;
    if (has_n) n_opt = n;
    std::optional<std::string> norm_opt;
    if (norm != nullptr && norm[0] != '\0') norm_opt = norm;
    return wrap(at::fft_irfft(t->t, n_opt, dim, norm_opt));
  }
  LT_CATCH_NULL
}


static uint64_t forward_ad_level() {
  static bool ready = false;
  static uint64_t level = 0;
  static std::shared_ptr<torch::autograd::ForwardADLevel> holder;
  if (!ready) {
    level = torch::autograd::ForwardADLevel::get_next_idx();
    holder = torch::autograd::ForwardADLevel::get_by_idx(level);
    ready = true;
  }
  return level;
}

int lt_make_dual(const lt_tensor* primal, const lt_tensor* tangent,
                 lt_tensor** out) {
  try {
    clear_error();
    *out = wrap(at::_make_dual(primal->t, tangent->t,
                                static_cast<int64_t>(forward_ad_level())));
    return 0;
  }
  LT_CATCH_INT
}

int lt_unpack_dual(const lt_tensor* dual, lt_tensor** primal,
                   lt_tensor** tangent) {
  try {
    clear_error();
    auto pair = at::_unpack_dual(dual->t,
                                     static_cast<int64_t>(forward_ad_level()));
    *primal = wrap(std::get<0>(pair));
    *tangent = wrap(std::get<1>(pair));
    return 0;
  }
  LT_CATCH_INT
}

lt_tensor* lt_fold(const lt_tensor* input, int64_t output_h, int64_t output_w,
                   int64_t kernel_h, int64_t kernel_w, int64_t dilation_h,
                   int64_t dilation_w, int64_t pad_h, int64_t pad_w,
                   int64_t stride_h, int64_t stride_w) {
  try {
    clear_error();
    auto out = at::col2im(input->t, {output_h, output_w},
      {kernel_h, kernel_w}, {dilation_h, dilation_w}, {pad_h, pad_w},
      {stride_h, stride_w});
    return wrap(out);
  }
  LT_CATCH_NULL
}

int lt_save_state_dict(const char* path, const char* const* names,
                       lt_tensor* const* tensors, int count) {
  try {
    clear_error();
    torch::serialize::OutputArchive archive;
    for (int i = 0; i < count; i++) {
      archive.write(names[i], tensors[i]->t);
    }
    archive.save_to(path);
    return 0;
  }
  LT_CATCH_INT
}

int lt_load_state_dict(const char* path, const char* const* names,
                       int count, lt_tensor** out) {
  try {
    clear_error();
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    for (int i = 0; i < count; i++) {
      at::Tensor tensor;
      if (!archive.try_read(names[i], tensor)) {
        throw std::runtime_error(std::string("missing state_dict key: ") + names[i]);
      }
      out[i] = wrap(tensor);
    }
    return 0;
  }
  LT_CATCH_INT
}

int lt_set_flush_denormal(int on) {
  try {
    clear_error();
    return at::globalContext().setFlushDenormal(on != 0) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

int lt_set_num_interop_threads(int count) {
  try {
    clear_error();
    at::set_num_interop_threads(count);
    return 0;
  }
  LT_CATCH_INT
}

int lt_get_num_interop_threads(void) {
  try {
    clear_error();
    return at::get_num_interop_threads();
  } catch (...) {
    return -1;
  }
}

const char* lt_parallel_info(void) {
  static std::string info;
  try {
    clear_error();
    info = at::get_parallel_info();
    return info.c_str();
  } catch (...) {
    return "";
  }
}

const char* lt_get_cpu_capability(void) {
  static std::string capability;
  try {
    clear_error();
    capability = at::get_cpu_capability();
    return capability.c_str();
  } catch (...) {
    return "";
  }
}

const char* lt_show_config(void) {
  static std::string config;
  try {
    clear_error();
    config = at::show_config();
    return config.c_str();
  } catch (...) {
    return "";
  }
}

int lt_abi_version(void) { return 1; }

static const char* cache_version_string(std::string& storage,
    std::string (*fn)()) {
  try {
    storage = fn();
    return storage.c_str();
  } catch (...) {
    return "";
  }
}

const char* lt_get_mkl_version(void) {
  static std::string value;
  return cache_version_string(value, &at::get_mkl_version);
}
const char* lt_get_mkldnn_version(void) {
  static std::string value;
  return cache_version_string(value, &at::get_mkldnn_version);
}
const char* lt_get_openmp_version(void) {
  static std::string value;
  return cache_version_string(value, &at::get_openmp_version);
}
const char* lt_get_cxx_flags(void) {
  static std::string value;
  return cache_version_string(value, &at::get_cxx_flags);
}

}  // extern "C"
