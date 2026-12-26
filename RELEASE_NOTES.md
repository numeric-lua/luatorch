# luatorch 0.140.0

- **Distributions, sampling, and constraints.** `Uniform`/`Gumbel`/`LogNormal`/
  `Independent`/`TransformedDistribution:rsample` and `Laplace`/`Cauchy`/
  `HalfNormal`/`MultivariateNormal`/`LowRankMultivariateNormal:rsample`,
  `Exponential`/`HalfCauchy`/`RelaxedBernoulli`/`RelaxedOneHotCategorical`/
  `ExpRelaxedCategorical:rsample`, and `Beta`/`Dirichlet`/`Gamma`/`StudentT`/
  `Weibull`/`FisherSnedecor`/`Kumaraswamy`/`VonMises`/`Pareto`/
  `ContinuousBernoulli:rsample` add reparameterized sampling aliases;
  explicit multi-dimensional sample shapes now work for `Cauchy`/`Exponential`/
  `Geometric`/`Laplace`/`LogNormal`/`HalfNormal`/`HalfCauchy`/`Weibull`/
  `Pareto`/relaxed categoricals, `Normal` preserves dtype, and batched
  `CorrCholeskyTransform` inverse shapes are fixed; `Categorical`/
  `OneHotCategorical` accept explicit sample shapes (including batched probs)
  and sample-shape validation rejects non-integer/negative dims;
  `GeneralizedPareto` and `InverseGamma` distributions plus `constraints`,
  `transform_to`, and `biject_to` add distribution and constraint APIs;
  `register_kl` adds a custom KL registry and constraints gain `dependent`,
  `one_hot`, `multinomial`, integer, `square`, and `symmetric` checks,
  `is_dependent`/`lower_triangular`/`cat`/`stack`/
  `MixtureSameFamilyConstraint` combinators, and stricter
  `lower_cholesky`/`corr_cholesky`/`positive_definite`/
  `positive_semidefinite` validation; `Normal`/`Uniform`/`Bernoulli`/
  `Exponential`/`Laplace`/`Beta`/`Gamma`/`Gumbel`/`Cauchy`/`LogNormal`/
  `HalfNormal`/`HalfCauchy`/`Weibull`/`Pareto`/`StudentT`/`Chi2`/`Geometric`/
  `NegativeBinomial`/`Poisson`/`ContinuousBernoulli`/`Binomial`/
  `FisherSnedecor`/`Kumaraswamy`/`VonMises`/`RelaxedBernoulli:expand` add
  batch-shape expansion methods;
- **In-place arithmetic, unary, logical, and special methods.**
  `Tensor:truediv_`/`matmul_`/`addr_`/`rsub_`/`rdiv_` add in-place arithmetic;
  `Tensor:detach_` and in-place `asinh_`/`acosh_`/`atanh_`/`arcsin_` plus
  `arccos_`/`arctan_`/`arcsinh_`/`arccosh_`/`arctanh_` add in-place unary
  operations; `Tensor:erfcx_`/`expit_`/`negative_`/`logaddexp_`/`logaddexp2_`
  add in-place special-function helpers; `torch.logical_and_`/`logical_or_`/
  `logical_xor_`/`logical_not_` and `torch.radd` add top-level logical and
  reverse-add aliases; `torch.rmul`/`rdiv` extend reverse arithmetic;
- **Aliases and math helpers.** `torch.arcsinh`/`arccosh`/`arctanh` aliases,
  Tensor methods, and `Tensor:hypot_` add inverse-hyperbolic and in-place hypot
  helpers; `torch.eigh`/`householder_product`/`inv`, `Tensor:inv`, and
  `Tensor:is_inference` add eigen/inverse/predicate helpers; `LogisticNormal`,
  `OneHotCategoricalStraightThrough`, and two-argument transform log-det
  propagation extend arithmetic and distributions;
- **Attention.** `F.multi_head_attention_forward` honors `bias_k`/`bias_v`,
  `add_zero_attn`, `static_k`/`static_v`, and pads attention/key-padding masks
  for appended key/value positions;
- **Sorting and reduce-scatter.** `Tensor:searchsorted`/`bucketize`, in-place
  `scatter_reduce_`/`index_reduce_`, `torch.scatter_reduce_`,
  `torch.index_reduce_`, and `unsafe_split`/`unsafe_chunk`/
  `unsafe_split_with_sizes` (top-level and Tensor methods) add sorting,
  reduce-scatter, and split aliases;
- **Optimizer hooks.** `Optimizer:register_step_pre_hook` and
  `register_step_post_hook` add removable hooks around optimizer steps;
  `Optimizer:register_state_dict_pre_hook`/`post_hook` and
  `register_load_state_dict_pre_hook`/`post_hook` add state serialization hooks;
- 29 new test files cover the additions above.

# luatorch 0.139.0

- **Distributions and KL.** `kl_divergence` gains ClosedForms for
  ContinuousBernoulli, Binomial, Multinomial, OneHotCategorical, and Uniform
  families and supports Gumbel; `Binomial`/`Multinomial`/`Wishart`/
  `LKJCholesky` and `Poisson`/`NegativeBinomial`/`Dirichlet`/
  `ContinuousBernoulli`/`MultivariateNormal` accept explicit sample shapes;
  `LowRankMultivariateNormal`/`MultivariateNormal` gain covariance methods;
  `StickBreaking`/`CorrCholesky`/`PositiveDefinite` transforms,
  `Wishart:covariance`, and batched `MixtureSameFamily:sample(shape)` extend
  the distribution API; `nn.utils.skip_init` adds uninitialized module
  construction;
- **Module, state-dict, and data utilities.** `Module:state_dict` accepts
  `destination`, `prefix`, and `keep_vars`; `Module:load_state_dict` gains
  `assign`; `Module:extra_repr` and `Module:set_submodule` add module
  introspection; `F.multi_head_attention_forward` adds attention masks, key
  padding masks, and optional attention-weight returns;
  `torch.utils.data.StackDataset`, `ChainDataset`, and
  `BufferedShuffleDataset` add dataset wrappers; `torch.set_printoptions`/
  `get_printoptions`, `torch.can_cast`, and `torch.is_sparse` add utility
  compatibility; `nn.utils.prune` adds unstructured/random/L1/mask pruning,
  `ln_structured`, `global_unstructured`, `random_structured`, and removal and
  state detection; `torch.autograd.enable_grad`/`no_grad`/`inference_mode` and
  `parametrize.cached` expand grad-mode and parametrization compatibility;
- **Top-level functional aliases.** `torch.linear`, `fold`, `conv1d`,
  `conv3d`, `conv_transpose3d`, `conv_transpose1d`, `embedding_bag`,
  `max_unpool1d/2d/3d`, `avg_pool1d`/`avg_pool3d`/`max_pool1d`,
  `max_pool3d`, `max_pool1d/2d/3d_with_indices`, `adaptive_avg_pool1d/2d/3d`,
  `adaptive_max_pool1d/2d/3d`, `upsample`/`upsample_nearest`/`bilinear`/
  `bicubic`, `batch_norm`/`group_norm`/`instance_norm`, `normalize`,
  `grid_sample`, `affine_grid`, and `local_response_norm` complete the
  functional surface; `F.upsample_linear1d`/`upsample_trilinear3d`,
  `F.constant_pad_nd`, `F.reflection_pad1d/2d/3d`, `F.replication_pad1d/2d/3d`,
  and `F.circular_pad` complete the upsample and padding helpers;
  `torch.ctc_loss`, `multi_head_attention_forward`, `unflatten`, and
  `fractional_max_pool2d`/`fractional_max_pool3d` add remaining top-level
  aliases;
- **Top-level math, activation, and norm aliases.** `torch.softmax2d`,
  `hardshrink`, `softshrink`, `tanhshrink`, `glu`, `leaky_relu`/`prelu`/
  `rrelu`, `rms_norm`, `gumbel_softmax`, `lp_pool1d`/`lp_pool2d`/`lp_pool3d`,
  `scaled_dot_product_attention`, `constant_pad_nd`, and `circular_pad` add
  activation, normalization, and pooling aliases; `torch.multiply`/`subtract`/
  `power`/`cbrt`/`floordiv`, `torch.modf`, `torch.asinh`/`acosh`/`atanh`,
  `torch.rsub`, and `torch.clip`/`fix`/`sgn`/`truediv` add arithmetic and
  math aliases;
- **Bitwise and complex helpers.** `torch.bitwise_and/or/xor`, `bitwise_not`,
  `bitwise_left_shift`, `bitwise_right_shift`, and their `Tensor` methods
  complete the integer bitwise helpers; `torch.conj`/`conj_physical`/
  `resolve_conj`/`resolve_neg` and their Tensor methods add conjugate/resolve
  compatibility; `torch.view_as_complex`, `torch.angle`, and `torch.polar`
  (plus Tensor methods) add complex construction/angle helpers;
- **Tensor methods.** Math and shape helpers: `Tensor:gcd`/`lcm`/`ger`/
  `inner`/`tensordot`, `argwhere`/`bincount`/`histc`/`matrix_rank`/`eig`,
  `diagflat`/`reshape_as`/`negative`/`split_with_sizes`/`renorm`,
  `bilinear`/`unflatten`/`rot90`/`movedim`/`flipud`/`fliplr`, `rsub`/`rdiv`/
  `radd`/`rmul`/`softmin`, `addbmm`/`addmv`/`chain_matmul`/`is_nonzero`/
  `triangular_solve`, `logical_xor`/`addr`/`isin`/`fold`/`nelement`/
  `is_same_size`, `mT`/`mH`/`short`/`byte`/`pin_memory`, `fix`/`char`,
  `is_strided`/`is_distributed`/`is_non_overlapping_and_dense`,
  `new_tensor`/`new_empty_strided`/`layout`, and `vdot` plus in-place matmul
  accumulation (`addmm_`/`addmv_`/`addbmm_`/`baddbmm_`);
- **Tensor special functions.** `betainc`/`betaincinv`/`betaln`/
  `multigammaln`/`zeta`, `expit`/`gammainc`/`gammaincc`/`gammaln`/`psi`,
  `arcsin`/`arccos`/`arctan`/`arctan2`, the Airy/Chebyshev/Legendre/
  Laguerre/Hermite polynomial family, and `modified_bessel_i0/i1`/
  `scaled_modified_bessel_k0/k1` add polynomial and special-function methods;
- **Tensor FFT, distance, signal, and random methods.** `Tensor:fft`/`rfft`/
  `ifft`/`irfft`/`fft2`/`fftn`/`ifftn`/`rfftn`/`irfftn`/`fftshift`/
  `hfft`/`ihfft`/`hfft2`/`ihfft2`/`hfftn`/`ihfftn`/`rfft2`/`irfft2`/`ifft2`/
  `ifftshift` complete the FFT surface; `dist`/`cdist`/`pdist`/
  `pairwise_distance`/`cosine_similarity` add distance methods;
  `spectrogram`/`mel_spectrogram`/`resample`/`griffin_lim`/`stft`/`istft`/
  `isreal`/`logical_not_` add signal and predicate methods;
  `bernoulli`/`cauchy_`/`geometric_`/`log_normal_`/`random_`/`uniform`/
  `normal`/`exponential`/`cauchy`/`geometric`/`log_normal`/`poisson` and
  `is_set_to`/`share_memory_`/`is_shared` add sampling and memory methods;
- **Linear algebra.** `torch.logdet`, `Tensor:logdet`, `Tensor:cond`,
  `eigvals`, `symeig`, `eigvalsh`, `vdot`, `cond`, `multi_dot`, `tensorsolve`,
  `tensorinv`, `im2col`/`col2im`, `getrf`/`getrs`, `matrix_norm`/`vector_norm`,
  `torch.linalg.polar`, `linalg.svd_lowrank`/`pca_lowrank` (top-level and
  Tensor methods), `geqrf`/`orgqr`/`ormqr`, `solve_triangular`/`ldl_solve`,
  `lu_factor`/`ldl_factor`, and the `cholesky_ex`/`inv_ex`/`solve_ex`/
  `lu_factor_ex`/`ldl_factor_ex` `*_ex` aliases add determinant, factor,
  low-rank, and QR/LAPACK helpers;
- **Optimizers, hooks, and RNG.** `optim.SparseAdam` adds the SparseAdam
  optimizer API with dense-gradient updates;
  `nn.register_module_full_backward_hook`/`register_module_full_backward_pre_hook`
  add global backward hooks; `torch.random` exposes the RNG seed/state
  functions as a namespace; `nn.init.normal_` and sparse/pinned/quantized/meta
  tensor predicates add initialization and storage helpers;
- 76 new test files cover the additions above.

# luatorch 0.138.0

- **3-D transposed and lazy convolutions.** `F.conv_transpose3d`/
  `nn.ConvTranspose3d` complete transposed 3-D support; `nn.LazyConv1d/3d` and
  `nn.LazyConvTranspose1d/2d/3d` add lazy variants;
- **Distributions.** `Gamma`/`Chi2`/`Beta` gain `stddev`, `Dirichlet` gains
  `covariance`, and `Wishart` gains `entropy`; `TransformedDistribution` and
  the affine/exp/sigmoid/softplus transforms add transformed-distribution
  support; `Normal:icdf` and the logit/tanh/power/log transforms extend the
  distribution API; `MixtureSameFamily` adds Categorical mixture
  distributions; `RelaxedOneHotCategorical`/`ExpRelaxedCategorical` add
  relaxed simplex distributions and `ContinuousBernoulli` gains
  `cdf`/`icdf`/`entropy`; `LKJCholesky` adds the LKJ correlation-Cholesky
  distribution;
- **Training utilities.** `optim.swa_utils.AveragedModel`, `update_bn`, and the
  SWA/EMA averaging callbacks add stochastic weight averaging;
  `optim.NAdam` adds Nesterov-accelerated Adam; `F.ctc_loss` and `nn.CTCLoss`
  add the CTC forward algorithm;
- **`nn` modules.** `nn.ZeroPad1d`, `nn.ZeroPad3d`, `nn.ReflectionPad3d`, and
  `nn.CircularPad3d` complete the padding set; `nn.SyncBatchNorm`/
  `convert_sync_batchnorm` add sync-batch-norm compatibility;
  `nn.LazyInstanceNorm1d/2d/3d` add lazy instance norm;
  `nn.Hardshrink`/`Softshrink`/`Tanhshrink`, `nn.AdaptiveLogSoftmaxWithLoss`,
  `nn.utils.parametrize` and `nn.UninitializedParameter`/`UninitializedBuffer`
  add parametrizations and placeholders; `nn.utils.orthogonal`/
  `remove_orthogonal` and `nn.utils.parametrizations` add orthogonal weight
  parametrization;
- **Functional surface.** `F.hardshrink`, `F.softshrink`, `F.tanhshrink`,
  `F.unflatten`, the `F.upsample_*` wrappers, and `F.bilinear`;
- **Autograd and hooks.** `nn.Module` gains state-dict pre/post hooks and
  `nn.utils.stateless.functional_call`; global
  `nn.register_module_forward_pre_hook`/`register_module_forward_hook`;
  `torch.is_inference_mode_enabled`, anomaly flags,
  `Module:register_full_backward_pre_hook`, and `Module:share_memory`;
- **Backends and execution controls.** `torch.backends.cudnn`/
  `cuda.matmul` gain TF32, benchmark, deterministic, and fp16-reduction
  flags; `torch.backends.cuda` gains SDP query/enable flags; `torch.backends`
  gains `cudnn.benchmark_limit`, `mkldnn.deterministic`,
  `cuda.cufft_plan_cache`, and preferred linalg/blas library state;
  `torch.set_float32_matmul_precision`/`get_float32_matmul_precision`,
  deterministic-algorithms/debug-mode flags, and
  `torch.set_default_tensor_type`/`get_default_tensor_type`;
- **Legacy linear-algebra and compatibility aliases.** `torch.lu`,
  `lu_solve`, `qr`, `svd`, `block_diag`, `chain_matmul`, `triangular_solve`,
  `lstsq`, `solve`, `cholesky`, `matrix_rank`, `pinverse`, `eig`, `symeig`,
  `potrf`, `gesv`, `getri`, `potri`, `syev`, `syevd`;
  `torch.arcsin`/`arccos`/`arctan`/`arctan2` and `cumulative_trapezoid`;
  `torch.gradient`, `lapack`, `serialization`,
  `torch.testing.assert_close`, and `torch.utils.checkpoint`;
- **Gradient and data.** `torch.gradient` supports N-D inputs, coordinate
  spacing, `edge_order=2`, and per-dimension tables; `torch.utils.data` gains
  `IterableDataset`, `Sampler`, `default_collate`, `default_convert`, and
  `get_worker_info`; `DataLoader` consumes `IterableDataset` streams;
- **Special functions and creation helpers.** `torch.betainc`, `betaincinv`,
  `betaln` and `torch.special` aliases; `torch.asarray`, `scalar_tensor`,
  `range`, `gcd`, and `lcm`;
- **Fractional pooling.** `F.fractional_max_pool2d`/`fractional_max_pool3d`
  and `nn.FractionalMaxPool2d`/`FractionalMaxPool3d`;
- 39 new test files cover the additions above.

# luatorch 0.137.0

- functional parity: `F.max_unpool1d/2d/3d`, `F.pixel_shuffle`,
  `F.pixel_unshuffle`, `F.channel_shuffle`, `F.dropout1d/2d/3d`,
  `F.alpha_dropout`, `F.feature_alpha_dropout`, `F.prelu`, `F.rrelu`,
  `F.glu`, `F.gumbel_softmax`, `F.adaptive_max_pool1d`, `F.softmax2d`,
  `F.normalize`, `F.one_hot`, and `F.embedding`;
- normalization and resampling: `F.layer_norm`, `F.group_norm`,
  `F.instance_norm`, `F.batch_norm`, `F.upsample`, `F.affine_grid`, and
  `F.grid_sample`;
- `nn` modules: `nn.MaxUnpool1d/2d/3d`, `nn.LazyLinear`, `nn.LazyConv2d`,
  `nn.LazyBatchNorm1d/2d/3d`, `nn.Conv1d`, `nn.Conv3d`, `nn.ConvTranspose1d`,
  `nn.ModuleDict`, and `nn.Parameter`;
- `nn.Module` tree and dtype APIs: `add_module`, `get_submodule`,
  `children`, `modules`, `named_children`, `buffers`, `get_parameter`,
  `register_module`, `_apply`, `double`, `half`, `float`, `type`, and `cpu`;
- pooling indices: `F.max_pool1d/2d/3d`, `F.adaptive_max_pool2d/3d` and the
  `nn.MaxPool1d/2d/3d` modules accept `return_indices`;
- special functions: `torch.expit`, `torch.zeta`, `torch.psi`, `torch.gammaln`,
  `torch.gammainc`, `torch.gammaincc`, `torch.airy_ai`, `torch.multigammaln`,
  and the modified Bessel family;
- runtime and layout aliases: `torch.initial_seed`, `torch.empty_strided`,
  `torch.get_flush_denormal`, `torch.linalg.cholesky_solve`, `torch.is_set_to`,
  plus the top-level `torch.dropout` family;
- FFT: `torch.fft.hfft`/`ihfft`, `hfft2`/`ihfft2`, and `hfftn`/`ihfftn`;
- autograd: `torch.autograd.functional.hvp`/`vhp`, `torch.autograd.Variable`,
  grad-mode and multithreading state aliases, and gradient clipping through
  `nn.utils.clip_grad_norm_`, `clip_grad_norm`, and `clip_grad_value_`;
- distributions: `Exponential`, `Poisson`, `Laplace`, `Cauchy`, `Geometric`,
  `LogNormal`, `HalfNormal`, `Weibull`, `Gumbel`, `Pareto`, `Gamma`, `Beta`,
  `Chi2`, `StudentT`, `FisherSnedecor`, `Binomial`, `NegativeBinomial`,
  `Dirichlet`, `Kumaraswamy`, `HalfCauchy`, `Multinomial`, `VonMises`, and
  `MultivariateNormal`, with `cdf`/`icdf` and moments where defined;
  `kl_divergence` covers the new families;
- 38 new test files cover the additions above; CI runs the suite on the
  pinned runner.

# luatorch 0.136.1

- fix the sanitizer CI abort by preloading libstdc++ with libasan;
- 1740 tests, 0 failures locally; ASAN+UBSAN passes locally.

# luatorch 0.136.0

- run the full ASAN+UBSAN suite in the gcc CI job (and therefore on tags);
- 1740 tests, 0 failures locally; sanitizer suite passes locally.

# luatorch 0.135.1

- fix the missing `make asan` rule; `make clean` also removes `build-asan`;
- 1740 tests, 0 failures; ASAN/UBSAN suite passes locally.

# luatorch 0.135.0

- add `scripts/asan.sh` / `make asan` for ASAN+UBSAN coverage; full suite passes
  1740/1740;
- signed assets remain blocked because no secret signing key is available;
- 1740 tests, 0 failures.

# luatorch 0.134.0

- add checksum-asset automation (`SHA256SUMS`) and update the release checklist;
- 1740 tests, 0 failures.

# luatorch 0.133.0

- add migration, release-checklist and maintainer-handoff guides;
- 1740 tests, 0 failures.

# luatorch 0.132.0

- harden the native checkpoint parser (payload/shape/duplicate/truncation/fuzz);
- install the C header and document the installation layout;
- add allocation stress coverage; phase 6 executable scope is closed, with
  prebuilt binary matrices/signing documented as environment-blocked;
- 1739 tests, 0 failures.

# luatorch 0.131.0

- close the CPU scope of phase 5: transfer methods, memory summary/cache,
  synchronize no-op;
- CUDA remains blocked by the CPU-only libtorch and absent hardware; all CUDA
  entry points error explicitly;
- 1735 tests, 0 failures.

# luatorch 0.130.0

- `torch.fuse(model)` accepts callable modules;
- `fuse.train(..., {differentiable=true})` supports second-order gradients via
  the eager graph; default fused training stays first-order;
- phase 4 is closed with documented limits;
- 1733 tests, 0 failures.

# luatorch 0.129.0

- bump the native module checkpoint format to `LUATORCH-NN 2`, keeping v1
  readable and rejecting unknown versions;
- 1731 tests, 0 failures.

# luatorch 0.128.1

- fix the REPL PTY startup race by draining pending output instead of waiting
  for a possibly-consumed prompt;
- 1730 tests, 0 failures (PTY 5/5 local).

# luatorch 0.128.0

- extend `build_info` with MKL/MKLDNN/OpenMP versions and C++ flags;
- 1730 tests, 0 failures.

# luatorch 0.127.0

- add native ABI versioning and `torch.check_abi()` Lua/shim agreement check;
- 1729 tests, 0 failures.

# luatorch 0.126.0

- add the training-loop memory audit; pending GC garbage is distinguished from
  leaks (35.9 MB pre-GC → 0.80 MB post-GC over 100 Adam steps);
- 1728 tests, 0 failures.

# luatorch 0.125.0

- add the model memory benchmark and document live/peak tensor usage;
- 1728 tests, 0 failures.

# luatorch 0.124.0

- add live tensor count and configurable forced-GC threshold;
- 1728 tests, 0 failures.

# luatorch 0.123.0

- expose exact live-tensor bytes/peak and reset (`memory_allocated`,
  `max_memory_allocated`, `memory_stats`, `reset_peak_memory_stats`);
- 1727 tests, 0 failures.

# luatorch 0.122.0

- add the fusion scaling benchmark and document where fused elementwise kernels
  and the linear epilogue actually pay;
- 1726 tests, 0 failures.

# luatorch 0.121.0

- fusion fallback audit and diagnostics reasons for dtype/shape/argument/trace
  failures;
- 1726 tests, 0 failures.

# luatorch 0.120.0

- add `optim.RAdam` (rectified Adam);
- 1724 tests, 0 failures.

# luatorch 0.119.0

- add `torch.distributions.Independent`;
- 1723 tests, 0 failures.

# luatorch 0.118.0

- add Kaiser, Tukey and Nuttall windows to `torch.signal.windows`;
- 1722 tests, 0 failures.

# luatorch 0.117.0

- add `torch.signal.griffin_lim` for approximate phase reconstruction from a
  magnitude spectrogram;
- 1721 tests, 0 failures.

# luatorch 0.116.0

- add numeric version info, ABI version and build metadata (`torch.build_info`);
- 1720 tests, 0 failures.

# luatorch 0.115.0

- add `torch.inference_mode` and `torch.enable_grad` function contexts;
- 1719 tests, 0 failures.

# luatorch 0.114.0

- add `optim.LBFGS` (two-loop recursion + backtracking line search,
  closure-based step);
- 1718 tests, 0 failures.

# luatorch 0.113.0

- add `torch.metrics.roc_auc` and `average_precision` for binary 0/1 labels;
- 1717 tests, 0 failures.

# luatorch 0.112.0

- add `torch.distributions.kl_divergence` for Normal/Bernoulli/Categorical;
- 1715 tests, 0 failures.

# luatorch 0.111.0

- add `torch.metrics.mean_iou`;
- 1714 tests, 0 failures.

# luatorch 0.110.0

- add entropy for Normal/Bernoulli/Uniform/Categorical, Normal cdf and rsample;
- 1713 tests, 0 failures.

# luatorch 0.109.0

- add `torch.distributions` with Normal, Bernoulli, Uniform and Categorical
  `sample`/`log_prob`; original random-distribution tests remain intact;
- 1712 tests, 0 failures.

# luatorch 0.108.0

- add `optim.lr_scheduler.PolynomialLR`;
- 1710 tests, 0 failures.

# luatorch 0.107.0

- add `optim.ASGD` with averaged parameters, eta decay, weight decay and state
  dict support;
- 1709 tests, 0 failures.

# luatorch 0.106.0

- add `torch.signal.resample` for real 1-D/2-D signals via half-spectrum
  resampling, with amplitude-preserving scaling;
- 1707 tests, 0 failures.

# luatorch 0.105.0

- add the model-level benchmark (`scripts/bench_models.lua`) for MLP/CNN/
  Transformer forwards and fused linear+ReLU epilogues; results are diagnostic,
  including the small-size loss (0.73x) where launch overhead dominates;
- 1705 tests, 0 failures.

# luatorch 0.104.0

- add CPU memory diagnostics (`torch.cpu.memory_info`/`memory_usage`) from
  `/proc/self/status`;
- 1705 tests, 0 failures.

# luatorch 0.103.0

- add `optim.lr_scheduler.OneCycleLR` (warmup + cosine/linear anneal,
  configurable div factors);
- 1704 tests, 0 failures.

# luatorch 0.102.0

- add `torch.signal.spectrogram`, mel filter banks, `mel_spectrogram` and
  dB conversion helpers;
- 1703 tests, 0 failures.

# luatorch 0.101.0

- add `torch.stft`/`torch.istft` with windows, centering, reflect/constant
  padding, overlap-add reconstruction and optional output length;
- 1700 tests, 0 failures.

# luatorch 0.100.0

- add `torch.fft.rfftn`/`irfftn` for real N-D inputs, with correct Hermitian
  reconstruction (partial inverse over the other dimensions first) and optional
  output sizes; `irfft2` shares the fixed path;
- 1697 tests, 0 failures.

# luatorch 0.99.0

- add `torch.backends` build flags (MKL/MKLDNN/OpenMP available, CUDA/cuDNN
  absent);
- 1695 tests, 0 failures.

# luatorch 0.98.0

- add `torch.fft.rfft2`/`irfft2` for real 2-D inputs, with Hermitian
  reconstruction and optional output sizes;
- 1694 tests, 0 failures.

# luatorch 0.97.0

- add `torch.fft.fftshift`/`ifftshift` for 1-based dimensions, complex tensors
  and even/odd lengths;
- 1692 tests, 0 failures.

# luatorch 0.96.0

- add `torch.signal.windows` with Hann, Hamming, Blackman, Bartlett, cosine and
  Gaussian windows (periodic by default, symmetric on request);
- 1690 tests, 0 failures.

# luatorch 0.95.0

- add CPU-only device semantics: `torch.device` objects, CPU `Tensor:to` and
  constructor validation, default-device get/set, and a `torch.cuda` surface
  that reports unavailable;
- 1688 tests, 0 failures.

# luatorch 0.94.0

- add `torch.fft.fft2`/`ifft2` and `fftn`/`ifftn` with 1-based dimension tables
  and optional sizes; real inputs produce complex spectra, ifft requires
  complex input;
- 1686 tests, 0 failures.

# luatorch 0.93.0

- add `torch.linalg.matrix_rank` and `cond` (2-norm/Frobenius), extending the
  linear-algebra namespace;
- 1683 tests, 0 failures.

# luatorch 0.92.0

- `torch.autograd.functional.jvp` now computes exact tangents with forward-mode
  dual tensors, falling back to central differences only for unsupported ops;
- 1682 tests, 0 failures.

# luatorch 0.91.0

- add `torch.get_cpu_capability()` and `torch.show_config()` build/CPU
  diagnostics;
- 1681 tests, 0 failures.

# luatorch 0.90.0

- add CPU performance controls: inter-op thread count, `parallel_info()` and
  the FTZ/DAZ `set_flush_denormal` toggle;
- 1680 tests, 0 failures.

# luatorch 0.89.0

- add `torch.fuse.linear` and `torch.fuse.conv2d` epilogues: bias+activation are
  compiled into one fused kernel around the ATen matmul/convolution;
- the BLAS/conv kernel itself is not fused; only the trailing elementwise work
  is eliminated;
- 1678 tests, 0 failures.

# luatorch 0.88.0

- compile multi-output fused kernels on the broadcast/strided path too, with
  one contiguous output block and per-output views; `fused:into` stays
  single-output;
- 1676 tests, 0 failures.

# luatorch 0.87.0

- add fused multi-output: `torch.fuse` functions may return several tensors and
  the generated C/Lua kernel writes all outputs in one pass; the eager fallback
  preserves every return value;
- equal-shaped inputs required for the compiled fast path; `fused:into` stays
  single-output;
- 1675 tests, 0 failures.

# luatorch 0.86.0

- tie AOT fusion cache keys to an ABI/version identity (`fusec.cache_abi`), with
  `LUATORCH_CACHE_TAG` for toolchain/CPU isolation;
- 1672 tests, 0 failures.

# luatorch 0.85.0

- extend `torch.linalg` with inv_ex, tensorinv/tensorsolve, cholesky_inverse/
  cholesky_ex, eigh/eigvalsh, householder_product, solve_triangular/solve_ex,
  LU/LDL factor/solve/unpack and matrix_power (guarded wrappers);
- 1671 tests, 0 failures.

# luatorch 0.84.0

- complete the `torch.linalg` namespace with svd/svdvals, qr, cholesky, solve,
  det, slogdet, norm aliases, lstsq, pinv and inv; only missing entries are
  defined, existing specialised implementations stay in place;
- 1670 tests, 0 failures.

# luatorch 0.83.0

- add `nn.EmbeddingBag` (sum/mean/max) for 2-D bags and 1-D inputs with offsets,
  including `include_last_offset`, padding exclusion and per-sample weights;
- 1668 tests, 0 failures.

# luatorch 0.82.0

- add `data.ConcatDataset` for ordered dataset concatenation, compatible with
  DataLoader, Subset, samplers and transforms;
- 1665 tests, 0 failures.

# luatorch 0.81.0

- add fused `maximum`, `minimum` and `hypot` binary operations;
- 1662 tests, 0 failures.

# luatorch 0.80.0

- fusion diagnostics (`fused:diagnostics()`) for trace/compiler errors and
  eager-fallback reasons, plus in-place `fused:into` coverage;
- `scripts/bench_fusion.lua` diagnostic benchmark: 11x on `mul_add_relu` and
  1.46x on a trig chain at 200k elements (best of five, this CPU);
- 1661 tests, 0 failures.

# luatorch 0.79.0

- extend the fusion compiler with sin/cos/tan, asin/acos/atan, sinh/cosh,
  floor/ceil/round, log1p/expm1/erf, sign, square and rsqrt;
- mixed transcendental fused expressions match eager results;
- 1659 tests, 0 failures.

# luatorch 0.78.0

- add `torch.metrics`: top-k accuracy, confusion matrices and
  precision/recall/F1 (macro, micro, weighted and per-class);
- 1657 tests, 0 failures.

# luatorch 0.77.0

- add `Module:apply(fn)` (children before parent);
- add `nn.utils.parameters_to_vector` and `vector_to_parameters` for flat
  parameter vectors, with identity/dtype preservation and size validation;
- 1653 tests, 0 failures.

# luatorch 0.76.0

- add `optim.Rprop` with sign-based step-size adaptation, per-group etas and
  bounds, and state-dict support;
- 1651 tests, 0 failures.

# luatorch 0.75.0

- add `optim.Adamax` and `optim.Adadelta` with PyTorch-compatible updates,
  per-group options, weight decay and state-dict support;
- 1648 tests, 0 failures.

# luatorch 0.74.0

- add `nn.RNNCell`, `nn.LSTMCell` and `nn.GRUCell` with PyTorch parameter names,
  optional bias/nonlinearity, LSTM state tables and unbatched inputs;
- 1645 tests, 0 failures.

# luatorch 0.73.0

- add `Module:save_pytorch`/`load_pytorch`: state dicts are written into a
  torch serialization archive (`.pt`) whose keys are the state-dict names and
  can be read by PyTorch;
- tensors only; optimizer state and arbitrary Lua values are not included;
- 1641 tests, 0 failures.

# luatorch 0.72.0

- add `data.MapDataset` and `data.Compose` for per-sample dataset transforms,
  including multi-output transforms and DataLoader collation;
- 1639 tests, 0 failures.

# luatorch 0.71.0

- add seeded DataLoader epoch checkpoints: `state_dict()`, `load_state_dict()`
  and `set_epoch()` rebuild the private PRNG from the seed and replay the saved
  shuffle count;
- resuming requires a seeded loader and an epoch boundary; deterministic order
  is covered by tests;
- 1635 tests, 0 failures.

# luatorch 0.70.0

- add `F.fold`/`nn.Fold` (ATen `col2im`), the inverse of `Unfold`;
- non-overlapping stride round-trips exactly, overlapping windows sum;
- input/output validation and tests; 1632 tests, 0 failures.

# luatorch 0.69.0

- add `torch.amp.GradScaler` for low-precision gradient scaling: scaled loss,
  `unscale_`, non-finite detection, step skipping, growth/backoff and
  `get_scale`/`set_scale`;
- CPU autocast is not implemented yet; the scaler works with existing float16
  and float32 paths;
- 1629 tests, 0 failures.

# luatorch 0.68.0

- module serialization supports complex64/complex128 buffers and parameters;
- `torch.save`/`torch.load` round-trip complex tensors through the PyTorch zip
  archive;
- 1625 tests, 0 failures.

# luatorch 0.67.0

- add true forward-mode AD via `torch.autograd.forward_ad.make_dual` and
  `unpack_dual`; ATen dual tensors propagate tangents through ordinary ops;
- covered for elementwise/trigonometric operations and matmul, with input
  validation;
- 1623 tests, 0 failures.

# luatorch 0.66.0

- `torch.fft.fft`/`ifft` now accept complex tensors and return complex tensors;
- `torch.fft.irfft` accepts a complex half-spectrum and returns real values;
- real tensors keep the existing real/imag pair bridge; `rfft` rejects complex
  input;
- complex round-trip tests; 1620 tests, 0 failures.

# luatorch 0.65.0

- complex tensors print their values as `real + imagi` (with empty and
  large-tensor fallbacks);
- autograd through the real/imaginary parts works for real losses such as
  `abs():sum()`; the complex gradient itself is not exposed yet;
- 1619 tests, 0 failures.

# luatorch 0.64.0

- complete the experimental complex basics: `get` returns `{real, imag}`,
  `set` accepts a pair (or real number), and `totable` returns nested pairs;
- dtype promotion handles complex64/complex128, including float64 upgrades and
  integer operands;
- value formatting is still a compact summary and complex autograd is not yet
  supported;
- 1617 tests, 0 failures.

# luatorch 0.63.0

- experimental complex64/complex128 support: `torch.complex(real, imag)`,
  `is_complex`, `real`/`imag`, `conj`, `adjoint`, `view_as_real`, `abs`, and
  ATen-backed complex arithmetic/matmul;
- complex tensors can be created with `torch.zeros`/`empty`/`full` and the new
  dtype ids/names; real-tensor projections keep their old behavior;
- limits: complex scalar `get`/`set`/`totable`, promotion and complex autograd
  are not implemented yet; inspect via `real`/`imag`/`view_as_real`;
- 1615 tests, 0 failures.

# luatorch 0.62.0

- fix empty `var`/`std` reductions: they now return NaN instead of `-0`,
  including `var_mean`/`std_mean`, `nanvar`/`nanstd`, and multi-dim forms;
- add an empty/NaN audit covering reductions, boolean identities, cat/matmul,
  reshape and unique;
- 1612 tests, 0 failures.

# luatorch 0.61.0

- add `torch.linalg.eig(a)` and `torch.linalg.eigvals(a)` for real square
  matrices; results use the real/imag final dimension (no public complex
  dtype yet);
- values/vectors are computed by ATen's complex eigensolver and returned as
  real tensors: values `(..., n, 2)`, vectors `(..., n, n, 2)`;
- diagonal/rotation eigenvalues, reconstruction and validation are tested;
- 1609 tests, 0 failures.

# luatorch 0.60.0

- add a real-bridge FFT: `torch.fft.rfft`, `fft`, `ifft`, `irfft` return/accept
  a real tensor with a final `{real, imag}` dimension, avoiding a public complex
  dtype for now;
- supports `n`, 1-based `dim` and `norm = "backward"|"ortho"|"forward"`, plus
  `torch.fft.fftfreq`/`rfftfreq`;
- known DFT values, round-trips, validation and autograd through the real view
  are covered; 1605 tests, 0 failures.

# luatorch 0.59.0

- add `nn.utils.spectral_norm` (power iteration, `weight_orig` plus
  `weight_u`/`weight_v` buffers), `remove_spectral_norm` and
  `is_spectral_norm`;
- `dim = 0` is supported; forward recomputes `weight_orig / sigma` and state
  dicts round-trip the original and the singular-vector buffers;
- tests cover the normalised singular value, gradients, state-dict round-trip,
  removal and validation;
- 1600 tests, 0 failures.

# luatorch 0.58.0

- add `nn.utils.weight_norm(module, name?, dim?)`: the selected weight is split
  into `weight_g`/`weight_v`, and a forward pre-hook recomputes
  `weight = g * v / ||v||` over every dimension except `dim` (default 0);
- `nn.utils.remove_weight_norm` restores a plain parameter;
  `nn.utils.is_weight_norm` reports the state;
- state dicts contain `weight_g`/`weight_v`; `Linear` and convolution layers are
  covered;
- 1596 tests, 0 failures.

# luatorch 0.57.0

- fix `MultiheadAttention` 3-D `attn_mask` padding when combined with
  `add_bias_kv` or `add_zero_attn`: the padding keeps the per-head leading
  dimension, so float and boolean per-head masks no longer fail in `torch.cat`;
- add `F.multi_margin_loss`, `F.multilabel_margin_loss`,
  `F.gaussian_nll_loss`, `F.triplet_margin_with_distance_loss`, `F.unfold` and
  their `nn.*` module forms, plus `torch.stride`, `torch.storage_offset`,
  `torch.retain_grad`, `torch.register_hook` and `torch.requires_grad_` aliases;
- tests: 1592 passed, 0 failures, including the attention-mask regression.

# luatorch 0.56.1

- fix `MultiheadAttention` when a 3-D `attn_mask` is combined with
  `add_bias_kv` or `add_zero_attn`: the padding tensor now keeps the mask's
  leading `N*H` dimension instead of forcing size 1, avoiding a `torch.cat`
  shape error for per-head float and boolean masks;
- regression test covers both mask dtypes with both extra-key modes;
- 1571 tests, 0 failures.

# luatorch 0.56.0

- performance: the fused SGD/Adam/AdamW/RMSprop/Adagrad update kernels are
  branch-specialized and OpenMP-threaded for large parameters; fused
  reductions gained threading and a `dim`/`keepdim` form; `torch.fuse`
  inference kernels now broadcast tensor inputs; per-call fused allocation is
  ~75% lower; `zero_grad` is one batched native call; `nn.Linear` memoizes its
  weight transpose;
- attention and transformers: `nn.functional.scaled_dot_product_attention`,
  `nn.MultiheadAttention`, and
  `nn.Transformer`/`TransformerEncoder(Layer)`/`TransformerDecoder(Layer)`;
- indexing: boolean-mask assignment `x[mask] = v`, broadcasting `index_put`
  with tensor or number values, tensor-valued `masked_fill`, `masked_scatter_`;
- autograd: `Tensor:register_hook`, `retain_grad`, and module forward /
  forward-pre / full-backward hooks;
- checkpointing: optimizer and lr-scheduler `state_dict`/`load_state_dict`
  resume training bit-exactly;
- nn: `GRU`, `PReLU`, `GLU`, `RMSNorm`, `InstanceNorm1d/3d`,
  `ParameterList`/`ParameterDict`, `Embedding` `padding_idx`, new `nn.init`
  helpers, `F.pad`, `F.interpolate`/`nn.Upsample`, `Tensor:unfold`,
  `as_strided`;
- data: `Subset`, `random_split`, five samplers, `collate_fn`; seeded shuffles
  now vary per epoch;
- parity batch: `repeat`, `one_hot`, `dist`, RNG state save/restore,
  tensor-bound `clamp`, in-place `scatter_`, table-of-dims reductions, and a
  set of in-place/alias spellings;
- fixes: in-place shim functions no longer leak tensor handles; hooked
  backward no longer panics when reached from JIT-compiled code; attention
  mask combination with rectangular masks;
- 1570 tests, 0 failures.

# luatorch 0.55.2

- figure methods such as `fig:plot(...)` return the figure object; the REPL now
  suppresses that self-return instead of dumping `_series`/style internals;
- evaluating `fig` prints `<luaplotlib Figure 640x400>` (compact, no internals);
- PTY coverage exercises both paths; 1236 tests, 0 failures.

# luatorch 0.55.1

- fix the luaplotlib REPL examples: assign `fig = plt.figure(...)` globally
  when the figure is used on the next prompt line; `local fig` is scoped to the
  current input chunk and is not visible afterwards;
- docs/README explain the scoping gotcha.

# luatorch 0.55.0

- `scripts/repl.sh` now loads luaplotlib when available (sibling checkout or
  installed rock) and exposes `plt`/`luaplotlib`, enabling figures and
  `savefig` directly from the prompt; missing luaplotlib only prints a warning;
- luafun helpers are no longer installed globally: no `luafun()` call and no
  global `fun`; use `require("fun")` (the framework still ships the module);
- the prompt namespace is now limited to `torch`, `tensor`, `Tensor`, `plt` and
  `luaplotlib`;
- 1235 tests, 0 failures; PTY startup checks that `fun` is absent and `plt`
  is present.

# luatorch 0.54.2

- Ctrl-L now recalls the previous history entry, matching the up arrow; the
  old screen-clear action was removed.
- PTY coverage presses Ctrl-L after a command and checks the recalled line;
  `?` help/docs updated.

# luatorch 0.54.1

- `who()` now matches Torch7/trepl: it prints `== User Variables ==`, one padded
  `[name] = type/size` row per user global, and the closing `==`; `who(true)`
  includes the `== System Variables ==` section;
- the `%who`/`who_ls`/`%modules` aliases and separate module command were
  removed; there is exactly one listing function;
- `who()` itself is hidden from the user listing, and multiline REPL results
  use CRLF in raw mode;
- 1235 tests, 0 failures.

# luatorch 0.54.0

- `%who` (also `who`, `who()`, `%who_ls`) lists user variables since startup
  with compact type/value summaries and hides the torch/luafun baseline;
- `%modules` (also `modules`, `modules()`) lists loaded non-standard modules;
- the commands are recognized before Lua evaluation in both TTY and piped
  modes; `torch.repl.who`, `modules` and `run_command` are public;
- tests cover both commands and baseline filtering; 1236 tests, 0 failures;
- docs/help/README/roadmap updated.

# luatorch 0.53.1

- the default REPL prompt is now `> ` instead of `luatorch> `; multiline
  continuation remains `... ` and `torch.repl.configure{prompt=...}` is
  unchanged;
- PTY/unit tests were updated for the new default; 1234 tests, 0 failures.

# luatorch 0.53.0

- table formatting now comes from `torch.pretty_print`, a pure-Lua adaptation of
  `luvit/pretty-print` (Apache 2.0; license and NOTICE in
  `third_party/luvit-pretty-print`);
- the adaptation removes libuv/TTY and the global `print` override, makes key
  order deterministic, adds cycle/depth/item limits, preserves tensor
  `__tostring`, and keeps the Luvit 16/256-color themes;
- compact output (`{ a = 1, b = 2 }`) wraps with indentation when it exceeds the
  terminal width; the REPL passes the current width;
- `tests/test_pretty_print.lua` covers plain/colored output, width wrapping,
  cycles and tensors; 1234 tests, 0 failures;
- the 0.53.0 rockspec installs `torch.pretty_print`.

# luatorch 0.52.1

- fix REPL completeness detection: a bare expression (`a`, `a.b`, `a[1]`) is
  now recognized as complete even though it is not a valid statement, so
  `a = {a=1, b=2}` followed by `a` prints the table instead of a `...` prompt;
- invalid expression statements after a semicolon report a syntax error rather
  than waiting for input;
- unit and PTY regressions cover the assignment-then-lookup path; 1233 tests,
  0 failures.

# luatorch 0.52.0

- the REPL prints table results automatically: arrays as `{1, 2, 3}`, maps as
  sorted `key = value` blocks, nested tables with indentation, `<cycle>` for
  self-references, with depth/item limits and native tensor output;
- table output uses the ANSI theme for keys, strings, numbers, booleans,
  punctuation and tensors; piped/non-TTY output stays plain;
- `torch.repl.pretty` is public and covered by unit/PTY tests, so no manual
  `for k, v in pairs(t)` is needed;
- 1232 tests, 0 failures; docs/README/roadmap refreshed.

# luatorch 0.51.0

- `torch.autograd.functional.jacobian(fn, inputs)` returns exact per-input
  Jacobian matrices; `hessian(fn, inputs)` returns the Hessian for one input or
  `i, j` blocks for several inputs, using `create_graph` internally;
- constant outputs and linear first gradients produce zero Jacobian/Hessian
  blocks instead of failing;
- in-place unary aliases `torch.abs_`, `torch.neg_`, `torch.sqrt_`,
  `torch.relu_` and `torch.sigmoid_` are available;
- 1231 tests, 0 failures; docs/API/roadmap updated; remaining autograd work is
  hooks and true forward-mode AD.

# luatorch 0.50.0

- `torch.autograd.gradgradcheck(fn, inputs, opts?)` checks second derivatives:
  it differentiates the first gradient (built with `create_graph`) and compares
  the Hessian entries with central differences of the first-gradient function;
- mixed/off-diagonal Hessian entries and the `raise=false` path are covered;
- the checker is O(n²) graph evaluations, intended for small debug inputs, and
  uses the same `eps`/`atol`/`rtol` defaults as `gradcheck`;
- 1219 tests, 0 failures; README/API/roadmap updated; remaining autograd work is
  hooks and true forward-mode AD.

# luatorch 0.49.0

- `Tensor:backward(gradient?, opts?)` supports `create_graph` and
  `retain_graph` through the new `lt_backward_ex` shim entry point;
- `torch.autograd.grad` uses `torch::autograd::grad` directly: it no longer
  accumulates into `.grad`, supports `create_graph`/`retain_graph`, and returns
  differentiable gradients; a second `autograd.grad` on `x^3` correctly yields
  `6x`;
- `tests/test_autograd_grad.lua` covers the higher-order chain; the
  gradgradcheck stub now reports "not implemented" (not a create_graph
  limitation);
- 1216 tests, 0 failures; the remaining autograd items are `gradgradcheck`,
  hooks and true forward-mode AD.

# luatorch 0.48.0

- `torch.autograd.functional.vjp(fn, inputs, v?, opts?)` returns the output and
  vector-Jacobian products for every input via the public backward pass;
- `torch.autograd.functional.jvp(fn, inputs, tangents, opts?)` returns the base
  output and a central-finite-difference directional derivative; it is a
  numerical product, not forward-mode AD;
- inputs, tangents, sizes and function results are validated;
- 1215 tests, 0 failures; docs/API/roadmap updated; higher-order gradients and
  true forward-mode remain the next autograd items.

# luatorch 0.47.0

- `torch.autograd.grad(outputs, inputs, grad_outputs?, opts?)` returns one
  gradient per input through the public backward pass (`nil` for unused
  inputs); non-scalar outputs require `grad_outputs`, and `create_graph`/
  `retain_graph` fail explicitly until higher-order support exists;
- `torch.autograd.backward(outputs, grad_outputs?)` is the module-level alias;
- the REPL lexer/highlighter, `incomplete` and completion entry points now have
  a deterministic 400-sample fuzz test (ANSI round-trip preserved);
- 1212 tests, 0 failures; docs/API/roadmap updated; higher-order
  `gradgradcheck`, hooks and forward-mode AD remain in phase 2.

# luatorch 0.46.0

- `torch.autograd.gradcheck(fn, inputs, opts)` is available: it clones the
  floating inputs, runs the public backward path for the analytic gradient and
  compares every element with a central finite difference; `raise=false`
  returns `false, message` and `torch.gradcheck` is the module-level alias;
- `torch.autograd.gradgradcheck` fails explicitly because `create_graph` is not
  supported yet;
- `tests/test_gradcheck.lua` covers single- and two-input functions, the
  non-raising path, non-scalar outputs, integer inputs, non-tensor inputs and
  the gradgradcheck limitation; 1208 tests pass;
- the README/API/roadmap document the checker and mark the gradcheck item in
  the tensor/autograd phase as done.

# luatorch 0.45.0

- grapheme-aware REPL width and cursor movement: combining marks, variation
  selectors and ZWJ sequences no longer consume a cell, so soft wrap and
  left/right/delete behave correctly for UTF-8 input;
- `tests/repl_pty.py` is a golden pseudo-terminal test (highlighted input,
  expression result, bracketed paste and Ctrl-D); `scripts/test.sh` runs it on
  Linux after the Lua suite;
- `scripts/repl-startup.sh` enforces a 1 s best-of-three startup budget
  (~0.7 s on the reference host, dominated by loading libtorch); `make
  test-repl` runs it;
- 1205 tests, 0 failures; docs/roadmap updated; fuzzed REPL input remains the
  next 0.48 item.

# luatorch 0.44.0

- the REPL now soft-wraps long input across terminal rows: it reads the terminal
  width through `ioctl(TIOCGWINSZ)` (80-column fallback), redraws from the prompt
  row, clears the previous wrapped block and positions the cursor on the correct
  visual line;
- multiline pending input, bracketed paste, completion and history keep working
  with wrapped lines;
- tests: 1204 passed, 0 failures (`scripts/test.sh`); PTY smoke covers a
  120-character line and cursor restoration;
- remaining: PTY/golden harness, grapheme-aware cursor movement, startup
  latency budget.

# luatorch 0.43.0

- the REPL now handles terminal **bracketed paste**: a single-line paste is
  inserted at the cursor, and a multi-line paste is evaluated as a block;
- Tab completion adds filesystem paths (`./`, `../`, absolute and `~/`) to the
  existing globals, `torch.*` fields and `Tensor` method completion;
- `scripts/repl.sh --eval CODE` (or `-e CODE`) runs one chunk and exits with a
  non-zero status on error; `--no-banner` suppresses the startup banner;
- tests: 1204 passed, 0 failures (`scripts/test.sh`);
- still open: soft wrapping for long lines, golden PTY tests, startup-latency
  budget and grapheme-aware cursor movement (tracked in docs/repl.md).

# luatorch 0.42.0

- REPL completion now understands `Tensor` methods after `:` in addition to
  globals and `torch.*` fields;
- `_` binds the last evaluated result, so `tensor({1,2,3}):sum()` followed by
  `_ + 1` works as expected;
- `~/.luatorchrc` (or `LUATORCH_REPL_RC`) is executed in the REPL environment
  before the banner; `require("torch.repl").configure{...}` changes the prompt,
  continuation prompt, history file/limit and ANSI theme;
- `?` help documents editing, completion, startup and configuration;
- `tests/test_repl.lua` now covers method completion, `_`, the rc loader and
  configuration; `scripts/test.sh`: 1203 tests, 0 failures;
- remaining REPL polish is path completion, soft wrapping, bracketed paste,
  golden PTY tests and the startup-latency budget (tracked in docs/repl.md and
  ROADMAP.md).

# luatorch 0.41.0

- the ergonomics cycle: a dependency-free, th/trepl-style interactive REPL with
  the Torch7 import style, line editing and the syntax highlighting trepl never
  had;
- `require("torch")()` installs `torch`, `tensor` and `Tensor` globally and
  returns the module; `torch.install_globals()` is the explicit form, and
  `require("fun")()` installs the luafun helpers;
- `scripts/repl.sh` / `make repl` preload `torch`, `tensor`, `Tensor`, `fun` and
  the luafun globals, then start the new prompt;
- the REPL editor handles raw-mode keys, Home/End/Delete, Ctrl-A/E/K/U/W/L/C/D,
  history with `~/.luatorch_history`, Tab completion of globals and `torch.`
  fields, multiline blocks, colorized errors and a plain non-TTY fallback;
- syntax highlighting is an incremental Lua lexer with ANSI styles for
  keywords, strings/long strings, comments, numbers, operators, globals and
  `:methods`; `NO_COLOR`/non-TTY paths render plain text;
- `lua/torch/repl.lua` is part of the 0.41.0 rockspec, and
  `tests/test_repl.lua`/`tests/test_import_globals.lua` cover the editor
  primitives, import flow and `tensor(...):cumsum()`;
- `docs/repl.md` documents the current prompt and the remaining 0.42–0.49
  polish (method completion, soft wrapping, `~/.luatorchrc`, `_`/`?`);
  `ROADMAP.md` now maps every phase to 0.500.0.

The prompt is intentionally dependency-free: termios is reached through LuaJIT
FFI and non-interactive execution never loads the editor.  TTY behavior was
verified through a pseudo-terminal (highlighting, multiline, Ctrl-D and termios
restoration).  `scripts/test.sh`: 1201 tests, 0 failures.

# luatorch 0.40.0

- a structural-assignment cycle: `select_scatter`, `diagonal_scatter`, and
  `slice_scatter` fill the remaining gap in the indexing roadmap, with ATen
  as the only backend and no new kernels;
- `Tensor:select_scatter(src, dim, index)` writes `src` into one index;
  negative indices count from the end and the original tensor is unchanged;
- `Tensor:diagonal_scatter(src, offset?, dim1?, dim2?)` writes `src` into the
  main diagonal (`offset = 0`) or an offset diagonal, with 1-based dimensions;
- `Tensor:slice_scatter(src, dim?, start?, stop?, step?)` writes `src` into a
  1-based inclusive range, supporting negative bounds, positive steps,
  defaults for the whole dimension, and an empty range (returns a clone);
- `src` must match the selected shape, which ATen validates; gradients flow
  to both inputs, and `torch.select_scatter`, `torch.diagonal_scatter`, and
  `torch.slice_scatter` expose the module-level spelling;
- `tests/test_scatter_structural.lua` covers values, offsets, steps, negative
  bounds, gradients, shape mismatches, and validation; `docs/api.md`
  documents the helpers and aliases;
- version bumped to 0.40.0 (torch.VERSION, docs heading, README status,
  profiler test and the versioned rockspec).

# luatorch 0.39.0

- an advanced-indexing cycle: `index_put` fills the roadmap gap for
  coordinate-based assignment on top of ATen, with no new kernels;
- `Tensor:index_put(indices, values, accumulate?)` returns a new tensor and
  `Tensor:index_put_(...)` mutates in place; `indices` is a non-empty table of
  1-based integer tensors, one per leading dimension, all the same length;
- negative indices count from the end, index tensors are normalized to int64,
  `values` broadcasts over trailing dimensions, and `accumulate = true` sums
  duplicate coordinates; out-of-range, zero, non-integer, rank, and argument
  errors are reported before the ATen call;
- module wrappers: `torch.index_put` and `torch.index_put_`, plus the missing
  in-place aliases `torch.index_copy_`, `torch.index_fill_`,
  `torch.masked_fill_`, and `torch.scatter_add_`;
- `tests/test_index_put.lua` covers values, trailing-dimension broadcasting,
  negative and int32 indices, accumulation, integer dtypes, gradients, and
  every validation path; `docs/api.md` documents the semantics and aliases;
- version bumped to 0.39.0 (torch.VERSION, docs heading, README status,
  profiler test and the versioned rockspec).

# luatorch 0.38.0

- an alias-completion and 3-D pooling cycle: every addition forwards to the
  existing `Tensor:` methods and ATen shims, with no new kernels and no
  autograd changes;
- metadata aliases: `torch.ndimension`, `device`, `dtype`, `element_size` and
  `nbytes` report rank, backend, dtype and storage size;
- arithmetic and comparison aliases: `torch.add`, `sub`, `mul`, `pow`, `mod`,
  `gt`, `lt`, `ge`, `le` and `ne`, including scalar `alpha` and broadcasting;
- logical aliases: `torch.eq`, `logical_and`, `logical_or`, `logical_not` and
  `logical_xor`, with numeric truthiness and NaN semantics;
- reduction aliases: `torch.all`, `any`, `argmax`, `argmin`, `nanmax` and
  `nanmin`, preserving `keepdim`, 1-based indices and bool/integer paths;
- in-place aliases: `torch.add_`, `sub_`, `mul_`, `div_`, `pow_`, `fill_`,
  `zero_`, `normal_`, `uniform_` and `bernoulli_`, returning the same tensor;
- 3-D pooling: `F.lp_pool1d`, `F.adaptive_avg_pool3d`,
  `F.adaptive_max_pool3d`, `F.max_pool3d`, `F.avg_pool3d`, `F.lp_pool3d` and
  the matching `nn.AdaptiveAvgPool3d`, `nn.AdaptiveMaxPool3d`,
  `nn.MaxPool3d`, `nn.AvgPool3d` and `nn.LPPool3d` modules, with padding,
  dilation, `count_include_pad` and gradients;
- nine new test files cover values, broadcasting, dtype and gradient paths,
  padding/ceil-mode edges, mutation, and validation; `docs/api.md` and
  `docs/nn.md` document every addition;
- version bumped to 0.38.0 (torch.VERSION, docs heading, README status,
  profiler test and the versioned rockspec).

# luatorch 0.37.0

- an alias-completion cycle: the remaining PyTorch module-level spellings now
  forward to the existing `Tensor:` methods and ATen shims, with no new
  kernels and no autograd changes;
- elementwise aliases: `torch.cos`, `sin`, `tan`, `acos`, `asin`, `atan`,
  `sinh`, `cosh`, `floor`, `ceil`, `round`, `trunc`, `rsqrt`, `neg` and
  `clamp`; each validates the input tensor and forwards with error level 2;
- activation aliases: `torch.softmin`, `logsigmoid`, `threshold`, `celu`,
  `hardtanh`, `relu6` and `mish`;
- stacking/splitting: `torch.row_stack`, `hsplit`, `vsplit` and `dsplit`,
  with the usual uneven-split and invalid-dimension checks;
- losses: `torch.mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`,
  `hinge_embedding_loss`, `margin_ranking_loss`, `cosine_embedding_loss`,
  `triplet_margin_loss`, `binary_cross_entropy`, `kl_div`,
  `poisson_nll_loss`, `soft_margin_loss` and `multilabel_soft_margin_loss`,
  preserving reduction, weight and dtype/gradient behavior;
- comparisons: `torch.greater`, `less`, `greater_equal`, `less_equal` and
  `not_equal`, with broadcasting and NaN semantics;
- tensor metadata: `torch.clone`, `contiguous`, `detach`, `is_contiguous`,
  `is_cuda` and `dim`;
- ten new test files cover values, broadcasting, domain NaNs, uneven splits,
  reductions, dtypes, gradients and validation; `docs/api.md` lists every
  alias and the CHANGELOG has the 0.37.0 section;
- version bumped to 0.37.0 (torch.VERSION, docs heading, README status,
  profiler test and the versioned rockspec).

# luatorch 0.36.0

- a parity cycle focused on the last commonly used PyTorch entry points and
  on measurable kernel dispatch: everything new runs through the existing
  ATen shim and autograd engine, with eager fallbacks preserved;
- `torch.histogram` / `Tensor:histogram` return counts and bin edges from
  ATen, with an optional explicit range, weights, or a 1-D tensor of bin
  edges;
- `torch.special` completes its ATen-backed surface: `airy_ai`,
  `modified_bessel_i0/i1`, `scaled_modified_bessel_k0/k1`, `zeta`,
  `gammainc`, `gammaincc`, `multigammaln`, plus the `gammaln`, `logsumexp`,
  `sinc`, `softmax` and `log_softmax` aliases;
- `torch.isin` sorts the test set once and binary-searches each element
  (O(n log m)); `searchsorted`/`bucketize` and `unique_consecutive` call the
  ATen kernels, and `torch.tensor_split` matches PyTorch's section semantics
  (empty chunks for duplicate points and trailing empty sections);
- `torch.cartesian_prod` uses ATen; a single 1-D input is returned as-is;
- functional wrappers fill the PyTorch spelling: the missing unary methods
  (`sin`, `cos`, `floor`, `round`, `sign`, ...), comparisons and logical ops,
  `maximum`/`minimum`, `clone`/`detach`, `cumsum`/`cumprod`, `all`/`any`/
  `std`/`var`, and the linalg aliases `inverse`, `det`, `slogdet`,
  `matrix_exp`, `svdvals`, `pinv`, `matrix_power`, `norm`, `vecdot`,
  `select`;
- `torch.exp2`, `torch.is_same_size`, `torch.is_floating_point`, `torch.pi`,
  `nan_to_num_`, and the `scatter_reduce`/`index_reduce`/`narrow_copy` and
  in-place indexing family complete the remaining gaps from the parity scan;
- fusion dispatch is faster: already-contiguous inputs skip the per-call
  `contiguous()` wrapper, taking the 16-element fused chain from ~0.90 ms to
  ~0.0095 ms and the 1M-element chain from ~2.79 ms to ~0.97 ms
  (`bench/luatorch_bench.lua`, best-of-N);
- `scripts/compare.sh` works again against current PyTorch (the logsumexp
  benchmark passes `dim`), and the docs test now audits all documented
  `torch.*`/`t:*` entries instead of a hardcoded list;
- `./scripts/test.sh` is green with **1044 tests**, up from 907 at 0.35.0.

# luatorch 0.35.0

- the largest parity cycle so far: eight days of work add the `torch.special`
  namespace, the remaining activation functions and their `nn` modules, the
  missing 1-D pooling, padding, normalization, and dropout layers, more losses
  and learning-rate schedulers, NaN-aware reductions and statistics, and a
  broad batch of constructors, shape helpers, and comparison/indexing
  utilities. `CHANGELOG.md` lists every addition;
- `torch.special` mirrors PyTorch's special-function namespace: `erf`,
  `erfc`, `erfinv`, `i0`, `i1`, `log_ndtr`, `ndtri`, `polygamma`,
  `mvlgamma`, `igamma`, `igammac`, the Bessel functions
  `j0`/`j1`/`y0`/`y1`/`i0`/`i1`/`k0`/`k1`, and the Chebyshev,
  Laguerre, and Legendre polynomial families, with the top-level aliases
  PyTorch also provides;
- activations reach parity: `softplus`, `elu`, `selu`, `silu`, `gelu`,
  `softsign`, `hardsigmoid`, `hardswish`, `relu6`, `mish`, `hardtanh`,
  `celu`, `softmin`, `logsigmoid`, and `threshold` are available as
  functions, as `torch.nn.functional` forms, and as modules;
- `torch.nn` gains the missing 1-D and adaptive pooling layers
  (`MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d`, `AdaptiveMaxPool1d`,
  `LPPool1d`, `Softmax2d`), the constant/reflection/replication/circular
  padding layers, `Unflatten`, `PixelShuffle`/`PixelUnshuffle`,
  `Bilinear`, channel-wise `Dropout1d`/`Dropout2d`/`Dropout3d` plus alpha
  dropout, and `BatchNorm1d`/`BatchNorm3d`/`InstanceNorm2d`;
- losses and optimizers fill their gaps: `SmoothL1Loss`, `HuberLoss`,
  `MarginRankingLoss`, `PoissonNLLLoss`, `KLDivLoss`, and
  `HingeEmbeddingLoss` join the loss module, and `ConstantLR`, `LinearLR`,
  and `MultiplicativeLR` join the schedulers; `nn.init` gains the Xavier and
  Kaiming uniform/normal initializers;
- NaN-aware reductions are complete: `nansum`, `nanprod`, `nanargmax`,
  `nanargmin`, `nancumsum`, `nancumprod`, `nanmean`, `nanvar`, `nanstd`, and
  `nanmedian`, each passing gradients only through the non-NaN entries and
  documenting its all-NaN and integer behavior;
- statistics and reductions gain `var_mean`, `std_mean`, `cov`, `corrcoef`,
  `mode`, `amin`/`amax`, `fmax`/`fmin`, `cummax`/`cummin`, and the
  infinity-splitting `isposinf`/`isneginf` predicates;
- creation and random coverage grows: `empty_like`, `logspace`, `randint`,
  `randint_like`, `bernoulli_like`, `normal`, `uniform`, `poisson`,
  `bernoulli`, `exponential`, `geometric`, and `cauchy`, plus the
  `hann`/`hamming`/`bartlett`/`blackman` windows, 2-D `eye`, and
  `meshgrid(indexing=)`;
- shape and indexing helpers: `argsort`, `diff`, `roll`, `tile`,
  `repeat_interleave`, `split`, `chunk`, `unbind`, `swapaxes`,
  `atleast_1d`/`2d`/`3d`, `kron`, `cartesian_prod`,
  `hstack`/`vstack`/`dstack`/`column_stack`, `searchsorted`, `take`,
  `broadcast_shapes`, `numel`, and `is_nonzero`;
- dtype introspection and combination: `promote_types`, `result_type`,
  `is_signed`, `is_complex`, `is_conj`, and `is_neg`;
- math fill-ins: `logaddexp`/`logaddexp2`, `hypot`, `frac`, `sinc`,
  `signbit`, `ldexp`, `frexp`, `log1p`, `square`, `reciprocal`, `negative`,
  `log2`/`log10`, `expm1`, `deg2rad`/`rad2deg`, `clamp_min`/`clamp_max`,
  `logit`, `entr`, `xlogy`, `addcmul`/`addcdiv`, `lerp`, and the
  `inner`/`addmv`/`addbmm`/`addr`/`bilinear` family;
- the native shim is unchanged: every addition in this cycle is pure Lua over
  the existing ATen bindings and autograd engine, and every fused path keeps
  its eager fallback;
- `./scripts/test.sh` is green with **907 tests**, up from 557 at 0.34.0;
- docs (`docs/api.md`, `docs/nn.md`), the docs guards, README status/build
  count, roadmap, CHANGELOG, and the `0.35.0` rockspec are updated.

# luatorch 0.34.0

- five real-valued linalg/API gaps are covered: `diag_embed`, `diagflat`,
  `tril_indices`/`triu_indices`, `tensordot`, and the `rtol` options form of
  `torch.linalg.matrix_rank`;
- `torch.diag_embed` / `Tensor:diag_embed(diagonal?)` embeds the last
  dimension of an input of shape `(*, n)` on a diagonal of two new trailing
  dimensions, returning `(*, size, size)` with `size = n + |offset|`. The
  0-based offset defaults to 0, leading dimensions are batch dimensions,
  empty/1-D/2-D/integer/bool inputs are supported, and gradients flow to the
  embedded vector;
- `torch.diagflat(input, diagonal?)` flattens its input and builds a 2-D
  diagonal matrix, with autograd and the same offset convention as `diag`;
- `torch.tril_indices(row, col, diagonal?, opts?)` and
  `torch.triu_indices(row, col, diagonal?, opts?)` return the selected
  triangle's coordinates as a `2 x N` integer tensor in row-major order.
  Coordinates are 1-based to match the Lua surface; `opts.dtype` selects the
  output dtype (default int64) and `opts.device` must be `"cpu"`;
- `torch.tensordot(a, b, dims?)` contracts the last `dims` dimensions of `a`
  with the first `dims` of `b`, or arbitrary dimensions via a
  `{a_dims, b_dims}` pair. Paired dimensions must match, both operands must
  share one dtype, free dimensions keep their order, and autograd flows
  through the permute/reshape/matmul implementation;
- `torch.linalg.matrix_rank` accepts an options table
  `{ tol = t, rtol = r, hermitian = h }`; `rtol` uses `rtol * largest` while
  `tol` is absolute, and supplying both is an error. The historical numeric
  tolerance and boolean hermitian arguments keep working, and batches still
  return int64 tensors;
- 15 tests in `tests/test_linalg_build.lua` cover embedded diagonals, batches,
  bool/empty inputs, triangle coordinates and offsets, tensordot shapes and
  explicit/negative dimensions, autograd for construction and contraction, and
  `matrix_rank` tolerance options; the suite is now **557 tests** and
  `./scripts/test.sh` is green;
- docs, docs guards, README status/feature table/build count, roadmap,
  CHANGELOG, and the `0.34.0` rockspec are updated. Every change is pure Lua:
  no C++ shim or FFI declaration changed.

# luatorch 0.33.0

- five real-valued linalg/API gaps are covered: `tril`, `triu`, `trace`,
  `diag`, and the `left=false` (right-side) option on `torch.linalg.solve`;
- `torch.tril` / `Tensor:tril(diagonal?)` and `torch.triu` /
  `Tensor:triu(diagonal?)` zero the opposite triangle of a matrix or batch of
  matrices. The 0-based offset defaults to 0, is positive above the main
  diagonal and negative below, broadcasts over batches, accepts every dtype,
  and carries autograd with zero gradient in the zeroed half;
- `torch.trace` / `Tensor:trace()` sums the main diagonal of a 2-D matrix into a
  0-dim tensor, accepts integer and floating dtypes, and is differentiable;
- `torch.diag` / `Tensor:diag(diagonal?)` extracts a diagonal from a 2-D
  matrix or builds a square matrix from a 1-D vector, padding with zeros.
  Offsets use the same 0-based convention as `tril`/`triu`, empty vectors are
  supported, 1-D construction accepts every dtype including bool, 2-D
  extraction follows `diagonal` (integer and floating), and both directions
  differentiate;
- `torch.linalg.solve(a, b, opts?)` / `Tensor:solve(b, opts?)` accept
  `{ left = false }` for `X A = B`. The right-hand side has shape `(*, k, n)`
  and the result keeps that shape; the implementation solves the transposed
  left system, so gradients flow to the matrix and the right-hand side.
  Vector right-hand sides remain left-solve only, and unknown options,
  non-boolean `left`, and 1-D right-hand sides are rejected;
- 13 tests in `tests/test_linalg_triangular.lua` cover triangle values and
  offsets, batches, integer/bool dtypes, empty shapes, autograd, validation,
  `diag` construction/extraction, and batched/right-side solves; the suite is
  now **542 tests** and `./scripts/test.sh` is green;
- docs, docs guards, README status/feature table/build count, roadmap,
  CHANGELOG, and the `0.33.0` rockspec are updated. Every change is pure Lua:
  no C++ shim or FFI declaration changed.

# luatorch 0.32.0

- five PyTorch API-parity tasks are implemented: `aminmax`, `count_nonzero`,
  `isclose`/`allclose(equal_nan)`, `nan_to_num`, and the
  `torch.linalg.matmul`/`mm`/`mv`/`outer` aliases;
- `torch.aminmax` / `Tensor:aminmax(dim?, keepdim?)` returns the minimum and
  maximum values without materializing indices. A full reduction returns two
  0-dim tensors, an integer dimension returns both reduced shapes, `keepdim`
  keeps them, and NaN propagates through both values;
- `torch.count_nonzero` / `Tensor:count_nonzero(dim?)` returns a 0-dim int64
  count, or counts over an integer or table of distinct dimensions with those
  dimensions removed. NaN counts as non-zero, bool and integer tensors are
  accepted, and an empty/duplicate/out-of-range dimension table raises;
- `torch.isclose` / `Tensor:isclose(other, rtol?, atol?, equal_nan?)` compares
  with broadcasting and defaults `rtol = 1e-5`/`atol = 1e-8`. Finite values
  use `|a - b| <= atol + rtol * |b|`, matching infinities compare close,
  `+inf`/`-inf` do not, and matching NaNs are close only with
  `equal_nan = true`. `allclose` accepts the same flag and now delegates to
  `isclose`, preserving its historical defaults and whole-tensor bool result;
- `torch.nan_to_num` / `Tensor:nan_to_num(nan?, posinf?, neginf?)` replaces
  `NaN`, `+Inf`, and `-Inf`. Floating defaults are zero and the dtype's
  largest/smallest finite value (float16 65504, float32 3.4028e38, float64
  1.7977e308); explicit numbers override individual replacements; the input is
  not modified; integer/bool tensors are cloned unchanged; and gradients pass
  through finite entries with zero at replaced entries;
- `torch.linalg.matmul`, `torch.linalg.mm`, `torch.linalg.mv`, and
  `torch.linalg.outer` mirror `torch.matmul`/`Tensor:matmul`, `mm`, `mv`, and
  `outer`, including broadcasting, dtype promotion, autograd, and clear
  non-tensor validation;
- a NaN read fix: reductions can produce a NaN payload that collides with
  LuaJIT's NaN boxing, causing `get`, `totable`, or `iter` to return `nil` or a
  NULL cdata. Those reads now canonicalize every NaN payload to a Lua NaN, so
  printing and table conversion work for `min`/`max`/`aminmax` results;
- 14 tests in `tests/test_api_compat.lua` cover values, dimensions, keepdim,
  dtype behavior, NaN propagation, `nan_to_num` autograd, tolerance and
  `equal_nan` semantics, infinities, aliases, gradients, and validation
  errors; the suite is now **529 tests** and `./scripts/test.sh` is green;
- docs, docs guards, README status/feature table/build count, roadmap,
  CHANGELOG, and the `0.32.0` rockspec are updated. Every change is pure Lua:
  no C++ shim or FFI declaration changed.

# luatorch 0.31.0

- five real-valued linalg/API gaps are covered: `cholesky_inverse`,
  `cholesky_solve`, the `torch.linalg.lu_unpack` alias, batch-aware
  `matrix_rank` with `hermitian`, and batch-aware `cond` with all real
  orders;
- `torch.linalg.cholesky_inverse` / `Tensor:cholesky_inverse(upper?)` /
  `torch.cholesky_inverse` recovers `A^{-1}` from the lower or upper Cholesky
  factor. Square, batched, and float32/float64 factors are supported, and
  the inverse differentiates through the factor;
- `torch.cholesky_solve` / `Tensor:cholesky_solve(factor, upper?)` solves
  `A X = B` from a Cholesky factor. `B` has shape `(*, n, k)`, its batch
  dimensions may broadcast over the factor, both operands must share
  float32/float64 dtype, and the solution is differentiable. This is the
  top-level PyTorch spelling rather than a new `torch.linalg` name;
- `torch.linalg.lu_unpack(lu, pivots, opts?)` now mirrors
  `torch.lu_unpack`, including the same packed-factor validation and
  `unpack_data`/`unpack_pivots` options;
- `torch.linalg.matrix_rank(a, tol?, hermitian?)` accepts a matrix or batch,
  uses an absolute `tol` when supplied, and switches to absolute symmetric
  eigenvalues with `hermitian=true`. The default tolerance is
  `max(m, n) * eps(dtype) * largest value`; 2-D calls keep returning a Lua
  number while batches return an int64 tensor with the batch shape;
- `torch.linalg.cond(a, p?)` now accepts batches and all real-valued orders:
  `2`, `-2`, `1`, `-1`, `inf`, `-inf`, `"fro"`, and `"nuc"`. The spectral
  orders accept rectangular inputs, `-2` is the reciprocal
  (smallest/largest), and the other orders require square matrices. Plain
  2-D calls keep returning a Lua number;
- 515 tests cover known values, lower/upper factors, batched and empty
  inputs, central-difference gradients, rank tolerances and hermitian paths,
  every condition order, and validation errors; `./scripts/test.sh` is green;
- docs, docs guards, README status/examples/feature table, roadmap, CHANGELOG,
  and the `0.31.0` rockspec are updated. C++ changes are limited to two
  Cholesky shim entry points plus their header and FFI declarations;
  `matrix_rank` and `cond` are implemented in Lua over the existing
  `svdvals`, `eigvalsh`, `matrix_norm`, and `inverse` paths; no timing gate
  was added.

# luatorch 0.30.0

- five real-valued `torch.linalg` gaps are covered:
  `lu_factor_ex`, `solve_ex`, `ldl_factor`, `ldl_factor_ex`, and
  `ldl_solve`;
- `lu_factor_ex` returns the compact packed LU, int32 1-based pivots, and an
  int32 `info` tensor. `check_errors` defaults to false, so singular batches
  are reported instead of raising; `{ check_errors = true }` raises, and the
  unpivoted CPU path is rejected explicitly. Square, rectangular, batched,
  and empty float32/float64 inputs are supported and the factor is
  differentiable;
- `solve_ex` returns the solution and an int32 `info` tensor. `left`
  defaults to true and `check_errors` to false; vector and matrix right-hand
  sides, batch broadcasting, and autograd match the ordinary solve;
- `ldl_factor` exposes compact LDL^T factors through ATen's sytrf path. `LD`
  has the input shape and int32 1-based block pivots have shape `(*, n)`;
  real symmetric square, batched, and empty float32/float64 inputs are
  supported, `hermitian` is accepted, and singular matrices raise;
- `ldl_factor_ex` returns `(LD, pivots, info)` and reports singular batches
  through `info` by default. libtorch 2.5 turns the sytrf positive-info code
  into an internal assertion, so the shim checks `info` itself and raises a
  stable message only when `check_errors=true`;
- `ldl_solve` solves `A X = B` from a compact LDL^T factor. `B` has shape
  `(*, n, k)` with broadcast batch dimensions, pivots are validated as int32
  1-based block indices, and dtype/shape errors are reported in Lua. The LDL
  factorization and solve are value-only because ATen does not implement
  their derivatives;
- 504 tests cover known values, reconstruction identities, rectangular,
  batched, and empty factors, singular `info` diagnostics, autograd for the
  error-reporting LU factor/solve pair, and validation errors;
  `./scripts/test.sh` is green;
- docs, docs guards, README status/examples/feature table, roadmap, CHANGELOG,
  and the `0.30.0` rockspec are updated. C++ changes are limited to five shim
  entry points plus their header and FFI declarations; no timing gate was
  added.

# luatorch 0.29.0

- five real-valued `torch.linalg` gaps are covered: `eigh`/`eigvalsh`,
  `cholesky_ex`, `inv_ex`, the `norm` dispatcher, and a batched
  `matrix_norm` that accepts dimension pairs, `keepdim`, and `"nuc"`;
- `eigh` returns ascending eigenvalues and orthonormal eigenvectors for real
  symmetric square or batched matrices, reads `"L"` by default, accepts
  `"U"`, and exposes `eigvalsh` without materializing eigenvectors. Both
  reject non-square, float16/integer/bool, and invalid `UPLO` inputs;
- `cholesky_ex` and `inv_ex` return an int32 `info` tensor alongside the
  factor or inverse. Successful entries are zero, failures are positive, and
  the result is still returned by default; `check_errors=true` raises the
  LAPACK message instead. Both support batches and empty matrices;
- `torch.linalg.norm` dispatches flattened, vector, and matrix norms like
  PyTorch: no `dim` plus no `ord` gives the flattened 2-norm, explicit `ord`
  without `dim` requires 1-D/2-D input, an integer dimension is a vector norm,
  and a two-element dimension table is a matrix norm. `vector_norm` now
  supports zero, negative finite, and `-inf` orders;
- `matrix_norm` supports every real matrix order (`"fro"`, `"nuc"`, `1`,
  `-1`, `2`, `-2`, `inf`, `-inf`), arbitrary dimension pairs, batches, empty
  batches, and `keepdim`. Plain 2-D calls still return a Lua number;
- 493 tests cover known values, reconstruction identities, lower/upper
  triangles, batch and empty inputs, `info` diagnostics, central-difference
  gradients, all vector/matrix norm orders, dimension pairs, keepdim shapes,
  and validation errors; `./scripts/test.sh` is green;
- docs, docs guards, README status/examples/feature table, roadmap, CHANGELOG,
  and the `0.29.0` rockspec are updated. C++ changes are limited to four shim
  entry points and their header/FFI declarations; no timing gate was added.

# luatorch 0.28.0

- five more real-valued `torch.linalg` APIs are available:
  `torch.linalg.svdvals`, `torch.linalg.vecdot`, `torch.linalg.tensorinv`,
  `torch.linalg.tensorsolve`, and `torch.linalg.householder_product`, each with
  its `Tensor` method and docs/API guards;
- `svdvals` returns descending singular values with shape `(*, min(m, n))`
  through `svd(full_matrices=false)` and differentiates through the values;
- `vecdot` reduces an elementwise product along a dimension with NumPy-style
  broadcasting; the reduction dimension is resolved against the broadcast
  rank, so lower-rank operands work, and float16/float32/float64 are accepted;
- `tensorinv` groups the first `ind` dimensions into a square matrix, inverts
  it, and returns trailing dimensions first; `tensorsolve` solves
  `tensordot(A, X, X:dim()) = B`, optionally moving `dims` of `A` to the end
  first. Both support empty/grouped shapes, matching float32/float64 dtypes,
  and autograd;
- `householder_product` reconstructs `Q` from compact Householder reflectors
  through a minimal native `at::linalg_householder_product` entry point; it
  validates `m >= n`, `k <= n`, batch shapes, and dtype parity, and supports
  batches, empty shapes, and gradients for `A` and `tau`;
- seventeen new tests in `tests/test_linalg_api.lua` cover known values,
  reconstruction identities, grouped and batched shapes, empty inputs,
  central-difference gradients, dtype behavior, and validation errors; the
  suite is now **474 tests** and `./scripts/test.sh` is green;
- docs, README status/examples/feature table, roadmap, CHANGELOG, and the
  `0.28.0` rockspec are updated. C++ changes are limited to one shim entry
  point plus its header and FFI declaration; no timing gate was added.

# luatorch 0.27.0

- five real-valued linear-algebra helpers are now available, implemented in
  Lua over the existing tensor/autograd surface with no native shim changes:
  `torch.lu_unpack` / `Tensor:lu_unpack`, `torch.diagonal` /
  `torch.linalg.diagonal` / `Tensor:diagonal`, `torch.vander` /
  `torch.linalg.vander` / `Tensor:vander`, `torch.cross` /
  `torch.linalg.cross` / `Tensor:cross`, and `torch.linalg.multi_dot`;
- `lu_unpack` rebuilds `P`, `L`, and `U` from `lu_factor`'s packed factor,
  supports square/rectangular/batched/empty matrices, validates int32 1-based
  pivots, exposes `unpack_data`/`unpack_pivots`, and differentiates through
  `L`/`U` while keeping `P` detached;
- `diagonal` supports offsets, arbitrary dimension pairs, batches, and empty
  shapes; `torch.diagonal`/`Tensor:diagonal` default to dimensions 1 and 2,
  while `torch.linalg.diagonal` defaults to the last two dimensions;
- `vander` mirrors both PyTorch forms: `torch.vander` is 1-D and decreasing by
  default, while `torch.linalg.vander` accepts any rank and is increasing by
  default; powers are ordinary differentiable tensor operations;
- `cross` computes real 3-vector products along any dimension, requires matching
  rank/dtype and length 3, broadcasts other dimensions, and carries gradients
  to both inputs; integer and floating dtypes are accepted, bool is rejected;
- `multi_dot` uses a dynamic-programming parenthesization for two or more
  matrices, supports 1-D first/last vector endpoints, requires float16/float32/
  float64 operands, and differentiates through the chain;
- sixteen new tests cover reconstruction, offsets, batches, broadcast shapes,
  vector endpoints, central-difference gradients, option/shape/dtype errors,
  and empty inputs; the suite is now **457 tests**;
- docs, README examples/status/table, API alias guards, CHANGELOG, and ROADMAP
  describe or guard all five helpers. No timing gate was added.

# luatorch 0.26.0

- `torch.linalg.matrix_exp` / `Tensor:matrix_exp()` wraps
  `at::linalg_matrix_exp` and computes the matrix exponential with scaling and
  squaring for square, batched, and empty matrices; the result keeps the input
  shape and dtype;
- only real float32/float64 inputs are accepted. Sub-2-D, non-square, float16,
  integer, and bool inputs are rejected by the Lua layer with clear messages;
  ATen dispatches a CPU half kernel, but it is not numerically reliable (small
  inputs returned NaN or large negative values in a local probe), so half is
  deliberately not exposed;
- five tests cover nilpotent, diagonal, scalar, and rotation generators,
  `exp(A) exp(-A) = I`, `det(exp(A)) = exp(tr A)`, non-contiguous inputs,
  batches and empty matrices, central-difference gradients, the exact
  gradient at zero, and shape/dtype errors; 441 tests total;
- docs, README, design notes, roadmap, CHANGELOG, and the docs test describe
  or guard the new API;
- benchmark entries for 128x128 and 8x32x32 forward passes and a 64x64
  forward+backward pass (no timing gate). The official-bench medians on this
  host were 4.3 ms, 0.45 ms, and 7.9 ms; that suite uses `os.clock` and the
  default thread count, so multi-threaded entries report CPU time rather than
  wall-clock. In a focused one-thread best-of-N check against eager PyTorch
  2.15, matrix_exp was 1.86 vs 1.60 ms for 128x128, 0.46 vs 0.43 ms for
  8x32x32, and 2.44 vs 2.17 ms for the 64x64 forward+backward pass; the
  forward and gradient paths are close to eager, and the cross-version
  comparison is indicative only.

## luatorch 0.25.0

- `torch.linalg.pinv` / `Tensor:pinv(opts?)` wraps `at::linalg_pinv` and
  computes the Moore-Penrose pseudoinverse through the CPU SVD path; it
  accepts square, rectangular, rank-deficient, batched, and empty matrices,
  unlike `inverse`, which requires a square full-rank matrix;
- the pseudoinverse keeps the input dtype (float32/float64) and is
  differentiable with respect to the input; float16, integer, bool, complex,
  and sub-2-D inputs are rejected by the Lua layer with clear messages;
- `opts.atol` and `opts.rtol` are non-negative scalars that set the cutoff
  `max(atol, sigma_1 * rtol)`. With no options ATen uses
  `rtol = max(m, n) * eps`; a positive `atol` without `rtol` sets `rtol` to
  zero, matching PyTorch. Tensor-valued tolerances and the `hermitian` flag
  are not exposed;
- four tests cover full-rank square/tall/wide pseudoinverses, all four
  Moore-Penrose identities for a rank-one matrix, zero/empty/batched inputs,
  relative and absolute cutoffs, central-difference gradients, and
  shape/dtype/option errors;
- docs, README, design notes, roadmap, and CHANGELOG describe the
  pseudoinverse semantics, cutoff defaults, real-dtype limits, and the
  repeated-singular-value autograd caveat; the docs test guards the new
  alias;
- benchmark entries for 128x128 and 256x128 forward and a 64x64
  forward+backward pass (no timing gate). The official-bench medians on this
  host were 8.3-9.0 ms for the 128x128 float32 forward, 12.2-15.4 ms for
  256x128, and 4.0-13.0 ms for the 64x64 forward+backward pass; the suite
  uses `os.clock` with the default thread count and varied by more than 3x
  between runs. In a focused one-thread best-of-N check against eager
  PyTorch 2.15, pinv was 3.07 vs 2.23 ms for 128x128, 3.51 vs 3.32 ms for
  256x128, and 0.84 vs 1.02 ms for the 64x64 forward+backward pass; the
  forward gap tracks `svd` (2.15 vs 1.94 ms), so this workload is close to
  eager PyTorch and the cross-version comparison is indicative only;
- 436 tests.

## luatorch 0.24.0

- `torch.linalg.lu_factor` / `Tensor:lu_factor()` wraps
  `at::linalg_lu_factor_ex` with factorization error checking enabled and
  returns the packed `LU` factor plus int32, 1-based pivots; it supports
  square, rectangular, batched, and empty matrices;
- `torch.linalg.lu_solve` / `Tensor:lu_solve(pivots, b, opts?)` wraps
  `at::linalg_lu_solve` and reuses a factor to solve `A X = B`, `X A = B`
  with `left = false`, or `A^T X = B` with `adjoint = true`;
- only float32/float64 factors and right-hand sides are accepted; singular
  matrices raise at factorization time instead of producing a factor that
  divides by zero later; the Lua layer validates pivot dtype/batch shape,
  square factor shape, right-hand-side layout, and matching dtypes, while
  ATen broadcasts only the right-hand side;
- gradients flow through the packed `LU` and the right-hand side; the
  integer pivots stay detached;
- five tests cover packed square/rectangular factors, batched and empty
  inputs, multiple/right-side/adjoint/broadcast solves, gradients through
  the factor and solve, and validation errors;
- docs, README, design notes, roadmap, and CHANGELOG describe the packed
  representation, 1-based pivots, solve layouts, dtype limits, and autograd
  behavior; the docs test guards both new aliases;
- benchmark entries for factor, reusable solve, and factor+solve
  forward+backward (no timing gate). The official-bench medians on this host
  were 0.15-0.19 ms for a 128x128 float32 factor, 0.08 ms for a 128x128
  factor with 32 right-hand sides, and 3.5 ms for a 64x64 factor+solve
  forward+backward pass; the forward+backward entry is dominated by
  thread/GC variance, and the existing `lu` forward+backward entry moved
  from 0.28 ms to 2.64 ms between two runs of the same suite. In a focused
  one-thread check against eager PyTorch 2.15, the factor was 0.25 vs
  0.13 ms, the reusable solve was 0.19 vs 0.12 ms, and the 64x64
  factor+solve forward+backward pass was 1.25 vs 0.73 ms, so this workload
  is currently slower than eager PyTorch at one thread; the cross-version
  comparison is indicative only;
- 432 tests.

## luatorch 0.23.0

- `torch.linalg.lu` / `Tensor:lu()` wraps `at::linalg_lu` and returns `P`,
  `L`, and `U` with `A = P L U` under partial pivoting;
- square, rectangular, and batched matrices are supported; for an input of
  shape `(*, m, n)` the factors have shapes `(*, m, m)`, `(*, m, k)`, and
  `(*, k, n)` with `k = min(m, n)`;
- float32 and float64 only, matching the CPU LAPACK implementation; other
  dtypes are rejected with clear Lua errors and the unpivoted variant is not
  exposed;
- `P` is a permutation matrix and stays detached from autograd; `L` and `U`
  are differentiable;
- four tests cover known square/rectangular factors, row interchanges,
  rectangular/batched/empty inputs, central-difference gradients through `L`
  and `U`, and dimension/dtype errors;
- docs, README, design notes, and the roadmap describe the factorization, its
  output shapes, and dtype/autograd behavior; the docs test guards the new
  alias;
- benchmark entries for forward and forward+backward (no timing gate); the
  best official-bench medians were 0.196 ms for a 128x128 float32
  factorization and 0.270 ms for a 64x64 forward+backward pass. Medians varied
  by up to ~4x across runs while another checkout was compiling on the same
  host. A separate wall-clock check measured 0.28-0.33 ms forward and
  0.31-0.37 ms forward+backward against eager PyTorch 2.15 at 0.17-0.20 ms and
  0.26-0.39 ms, so forward is currently slower and backward is roughly at
  parity; the cross-version comparison is indicative only;
- 427 tests.

## luatorch 0.22.0

- `torch.linalg.solve_triangular` / `Tensor:solve_triangular(b, opts)` wraps
  `at::linalg_solve_triangular` for lower and upper triangular systems,
  including unitriangular solves and right-side (`left = false`) solves;
- `opts.upper` is required so a lower/upper mix-up fails loudly instead of
  silently returning a wrong answer; `left` defaults to true and
  `unitriangular` defaults to false;
- accepts 1-D vector right-hand sides for left solves, matrix right-hand sides
  in `(*, n, k)` / `(*, k, n)` layouts for left/right solves, and broadcast
  batch dimensions; float32 and float64 only, matching CPU LAPACK;
- differentiable with respect to both the triangular matrix and the
  right-hand side; gradients with respect to the unused triangle are zero;
- six tests cover forward semantics, batching, right-side solves, analytic
  gradients, agreement with a full solve, and option/shape/dtype errors;
- docs and README describe the required option, layouts, dtype limits, and
  autograd behavior; the docs test guards the new alias;
- benchmark entries for forward and forward+backward; on this CPU the median
  lower-triangular 128x128 float32 solve is 0.08 ms and the 64x64
  forward+backward pass is 0.18 ms (one thread, no timing gate), roughly at
  parity with eager PyTorch on the same workloads;
- 423 tests.

## luatorch 0.21.0

- `torch.linalg.matrix_power` / `Tensor:matrix_power(n)` is a pure-Lua integer
  matrix power using binary exponentiation over `matmul`; it supports square
  and batched square matrices, integer dtypes for non-negative exponents, and
  negative exponents through `inverse` for floating-point inputs;
- `torch.trapezoid` / `Tensor:trapezoid(x?, opts?)` is a pure-Lua trapezoidal
  integration along one 1-based dimension, with uniform `dx`, 1-D or same-shape
  sample positions, and a default dimension of the last one;
- both operations are differentiable (matrix powers through `matmul` and
  `inverse`, trapezoid through its composite arithmetic, including gradients
  with respect to floating-point sample positions);
- ten tests cover matrix powers, trapezoid spacing and shape variants, short
  dimensions, gradients, aliases, and error paths;
- docs and README describe dtype restrictions, option shapes, and autograd
  behavior, and the docs test guards the new alias and function;
- benchmark entries for `matrix_power` and `trapezoid` forward and
  forward+backward (no timing gate); on this CPU `matrix_power` 128x128 p=8 is
  0.17 ms and `trapezoid` 4096 is 0.03 ms in the median run;
- 417 tests.

## luatorch 0.20.0

- `torch.linalg.lstsq` / `Tensor:lstsq(b, opts?)` returns `solution`,
  `residuals`, `rank`, and `singular_values` from `at::linalg_lstsq`;
- supports the `gels`, `gelsy`, `gelsd`, and `gelss` drivers, `rcond` rank
  truncation, batched and multiple right-hand sides, and autograd through the
  solution;
- six linalg tests cover the normal equations, driver outputs, batched and
  underdetermined systems, `rcond` truncation, gradients, and error paths;
- docs describe option, shape, residual, dtype, and driver behavior, with a
  README example and an API alias guard;
- benchmark entries for `lstsq` forward and forward+backward (no timing gate);
- 407 tests.

## luatorch 0.19.0

- `torch.linalg.slogdet` / `Tensor:slogdet()` returns `sign` and `logabsdet`,
  supports batched square matrices, and differentiates through `logabsdet`;
- autograd coverage for einsum traces, batched ellipses, implicit outputs,
  scalar operands, and explicit gradients;
- float16 autograd coverage for elementwise graphs, casts, an `nn.Linear`
  layer, and manual parameter updates;
- predicate masks (`isnan`/`isinf`/`isfinite`) are documented as detached and
  tested with `where` and boolean indexing;
- documentation corrections and checks for linalg aliases and integer/bool
  predicate semantics;
- benchmark entries for einsum, float16 matmul/add, `isfinite`, and `slogdet`;
- 401 tests.
