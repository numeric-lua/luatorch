# Changelog

All notable changes to luatorch are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/).

## Unreleased

### Added

- `GeneralizedPareto`/`InverseGamma`/`Multinomial`/`RelaxedOneHotCategorical`/
  `LogisticNormal:expand` add batch expansion preserving event dimensions;
- `Categorical`/`OneHotCategorical`/`OneHotCategoricalStraightThrough`/
  `Dirichlet`/`ExpRelaxedCategorical:expand` add event-preserving expansion;
  Dirichlet gains batched concentration support for sample/log_prob/mean/
  variance/entropy;
- `Normal`/`Uniform`/`Bernoulli`/`Exponential`/`Gamma` expose support,
  batch_shape, and event_shape;
- `Beta`/`Cauchy`/`Laplace`/`LogNormal`/`Gumbel` also expose support,
  batch_shape, and event_shape;
- `HalfNormal`/`HalfCauchy`/`Weibull`/`Pareto`/`StudentT` also expose support,
  batch_shape, and event_shape;
- `Chi2`/`Geometric`/`Poisson`/`NegativeBinomial`/`ContinuousBernoulli` expose
  support, batch_shape, and event_shape;
- `Categorical`/`OneHotCategorical`/`Dirichlet`/`Multinomial`/`Binomial` expose
  support, batch_shape, and event_shape;
- `InverseGamma`/`RelaxedBernoulli`/`LKJCholesky`/`Wishart`/`LogisticNormal`
  expose support, batch_shape, and event_shape;
- `FisherSnedecor`/`Kumaraswamy`/`VonMises`/`RelaxedOneHotCategorical`/
  `MultivariateNormal` expose support, batch_shape, and event_shape;
- `GeneralizedPareto`/`LowRankMultivariateNormal`/`ExpRelaxedCategorical`/
  `Independent`/`MixtureSameFamily` expose support and shape metadata;
- `batch_shape` now uses full parameter broadcasting for Normal, Uniform,
  Cauchy, Laplace, LogNormal, Gumbel, Beta, Gamma, Weibull, and Pareto;
- transforms expose codomain metadata and TransformedDistribution adds
  support/batch_shape/event_shape/expand;
- Bernoulli/Binomial/Categorical/OneHotCategorical expose enumerate_support and
  OneHotCategoricalStraightThrough gains rsample;
- Normal/Exponential/Uniform/Cauchy/Laplace expose survival_function and
  log_survival_function;
- Gamma/Beta/Chi2/LogNormal/Weibull expose survival/log-survival functions, and
  scalar_map handles 0-D tensors;
- Pareto/FisherSnedecor/Kumaraswamy/Gumbel/HalfNormal expose survival and
  log-survival functions;
- HalfCauchy/StudentT/ContinuousBernoulli/GeneralizedPareto/InverseGamma expose
  survival and log-survival functions;
- Binomial/Poisson/Geometric/NegativeBinomial expose survival/log-survival, and
  Bernoulli gains cdf/icdf plus survival functions;
- StudentT/VonMises expose entropy and Uniform/Dirichlet/GeneralizedPareto
  expose stddev;
- Bernoulli exposes variance/stddev, Multinomial/MixtureSameFamily expose
  stddev, and Independent exposes variance;
- OneHotCategorical/ContinuousBernoulli/Wishart expose stddev and
  Geometric/OneHotCategorical expose entropy;
- FisherSnedecor/Kumaraswamy/LogNormal/Pareto/Weibull expose stddev;
- Gumbel/HalfNormal/HalfCauchy/StudentT/InverseGamma expose stddev;
- Cauchy exposes stddev; Independent/MixtureSameFamily/LKJCholesky expose
  expand, and Multinomial exposes entropy;
- `Tensor:transpose_`, `t_`, `flatten_`, `resize_`, and `resize_as_` add
  in-place shape metadata methods;
- Categorical exposes mean/variance/stddev, VonMises exposes stddev, and
  Rademacher supports expand;
- Categorical exposes cdf/icdf, Rademacher exposes batch_shape/event_shape/
  stddev, and Wishart exposes rsample;
- Tensor:data_ptr/to_dense/record_stream and is_sparse_csr/is_nested add storage
  and dense compatibility helpers;
- Tensor:untyped_storage/storage/storage_type/coalesce/has_names add storage
  inspection and dense compatibility methods;
- Categorical cdf/icdf support batched probs, Categorical gains survival/log-
  survival functions, and LKJCholesky gains rsample;
- `torch.distributions.utils` adds clamp_probs/probs_to_logits/logits_to_probs/
  broadcast_all/tril_indices;
- `torch.distributions.utils` adds tril_matrix_to_vec/vec_to_tril_matrix,
  Tensor gains len/set_, and MixtureSameFamily exposes rsample;
- F.adaptive_max_pool1d/2d/3d_with_indices, F.assert_int_or_pair, and
  F.linear_cross_entropy add functional helpers;
- transforms add ComposeTransform, IndependentTransform, ReshapeTransform,
  CatTransform, and StackTransform;
- transforms add CumulativeDistributionTransform, utils adds _sum_rightmost/
  _standard_normal, and transform_to supports positive_definite/less_than;
- Normal/Exponential/Categorical/Geometric/Poisson expose mode;
- Gumbel/Laplace/Cauchy/LogNormal/Pareto expose mode;
- Binomial/Gamma/Beta/Weibull/HalfNormal expose mode;
- Bernoulli/Chi2/HalfCauchy/StudentT/Dirichlet expose mode;
- GeneralizedPareto/VonMises/NegativeBinomial expose mode and
  F.fractional_max_pool2d/3d_with_indices add functional wrappers;
- OneHotCategorical/Independent expose mode, MixtureSameFamily exposes cdf,
  transforms expose _InverseTransform, and Tensor:is_coalesced reports false;
- Wishart/MultivariateNormal/LowRankMultivariateNormal/Kumaraswamy expose mode;
  Independent accepts ndims=0 and exposes enumerate_support;
- FisherSnedecor exposes mode/icdf, InverseGamma exposes icdf, and Bernoulli/
  Categorical expose logits;
- Binomial/Geometric/NegativeBinomial/RelaxedBernoulli/OneHotCategorical expose
  logits;
- ContinuousBernoulli exposes logits, Uniform exposes mode, LogisticNormal
  exposes rsample, Binomial exposes entropy, and Module exposes
  register_backward_hook;
- transform_to supports independent/cat/stack constraints, Compose/Independent/
  Reshape transforms expose codomain metadata, and Module exposes compile;
- F adds in-place activation and dropout variants (relu_, leaky_relu_, elu_,
  selu_, celu_, silu_, hardswish_, mish_, hardsigmoid_, relu6_, hardtanh_,
  softplus_, softsign_, tanhshrink_, hardshrink_, softshrink_, threshold_,
  logsigmoid_, dropout_, dropout1d_/2d_/3d_, alpha_dropout_).

### Tests

- `tests/test_distribution_expand_methods6.lua` covers GeneralizedPareto/
  InverseGamma/Multinomial/RelaxedOneHotCategorical/LogisticNormal expand;
- `tests/test_distribution_expand_methods7.lua` covers Categorical/OneHot/
  StraightThrough/Dirichlet/ExpRelaxedCategorical expand and batched Dirichlet;
- `tests/test_distribution_support_batch_shape.lua` covers support checks,
  batch_shape, event_shape, and expand reflection;
- `tests/test_distribution_support_batch_shape2.lua` covers Beta/Cauchy/Laplace/
  LogNormal/Gumbel support, batch_shape, event_shape, and expand reflection;
- `tests/test_distribution_support_batch_shape3.lua` covers HalfNormal/
  HalfCauchy/Weibull/Pareto/StudentT support and shape metadata;
- `tests/test_distribution_support_batch_shape4.lua` covers Chi2/Geometric/
  Poisson/NegativeBinomial/ContinuousBernoulli metadata;
- `tests/test_distribution_support_batch_shape5.lua` covers Categorical/OneHot/
  Dirichlet/Multinomial/Binomial metadata and event shapes;
- `tests/test_distribution_support_batch_shape6.lua` covers InverseGamma/
  RelaxedBernoulli/LKJCholesky/Wishart/LogisticNormal metadata;
- `tests/test_distribution_support_batch_shape7.lua` covers FisherSnedecor/
  Kumaraswamy/VonMises/RelaxedOneHotCategorical/MultivariateNormal metadata;
- `tests/test_distribution_support_batch_shape8.lua` covers GeneralizedPareto/
  LowRankMultivariateNormal/ExpRelaxedCategorical/Independent/MixtureSameFamily
  metadata;
- `tests/test_distribution_batch_shape_broadcast.lua` covers full-broadcast
  batch_shape for ten parameterized distributions;
- `tests/test_transformed_distribution_metadata.lua` covers transform codomain
  metadata and TransformedDistribution support/shapes/expand;
- `tests/test_distribution_enumerate_support.lua` covers enumerate_support and
  straight-through rsample, shapes, dtypes, and validation;
- `tests/test_distribution_survival_functions.lua` covers survival/log-survival
  for Normal/Exponential/Uniform/Cauchy/Laplace;
- `tests/test_distribution_survival_functions2.lua` covers Gamma/Beta/Chi2/
  LogNormal/Weibull survival functions, shapes, dtypes, and validation;
- `tests/test_distribution_survival_functions3.lua` covers Pareto/FisherSnedecor/
  Kumaraswamy/Gumbel/HalfNormal survival functions, shapes, and validation;
- `tests/test_distribution_survival_functions4.lua` covers HalfCauchy/StudentT/
  ContinuousBernoulli/GeneralizedPareto/InverseGamma survival functions;
- `tests/test_distribution_survival_functions5.lua` covers discrete survival
  functions and Bernoulli cdf/icdf;
- `tests/test_distribution_entropy_stddev_more.lua` covers StudentT/VonMises
  entropy and Uniform/Dirichlet/GPD stddev;
- `tests/test_distribution_variance_stddev_more.lua` covers Bernoulli variance/
  stddev, Multinomial/Mixture stddev, and Independent variance;
- `tests/test_distribution_more_moments_entropy.lua` covers OneHot/
  ContinuousBernoulli/Wishart stddev and Geometric/OneHot entropy;
- `tests/test_distribution_stddev_more.lua` covers FisherSnedecor/Kumaraswamy/
  LogNormal/Pareto/Weibull stddev;
- `tests/test_distribution_stddev_more2.lua` covers Gumbel/HalfNormal/
  HalfCauchy/StudentT/InverseGamma stddev;
- `tests/test_distribution_expand_entropy_more.lua` covers Cauchy stddev,
  Independent/Mixture/LKJ expand, and Multinomial entropy;
- `tests/test_tensor_inplace_shape_methods.lua` covers transpose_/t_/flatten_/
  resize_/resize_as_, values, and validation;
- `tests/test_distribution_categorical_moments_rademacher.lua` covers
  Categorical moments, VonMises stddev, and Rademacher expand;
- `tests/test_distribution_categorical_cdf_rademacher_wishart.lua` covers
  Categorical cdf/icdf, Rademacher metadata/stddev, and Wishart rsample;
- `tests/test_tensor_storage_and_dense_methods.lua` covers data_ptr, to_dense,
  record_stream, sparse_csr/nested predicates, and pointer stability;
- `tests/test_tensor_storage_wrapper.lua` covers storage wrappers, storage_type
  mappings, coalesce, has_names, and views;
- `tests/test_distribution_categorical_batched_cdf_lkj.lua` covers batched
  Categorical cdf/icdf/survival and LKJCholesky rsample;
- `tests/test_distribution_utils.lua` covers probability/logit conversion,
  broadcast_all, and tril_indices helpers;
- `tests/test_tensor_len_tril_utils.lua` covers len/set_, triangle conversion
  helpers, validation, and MixtureSameFamily rsample;
- `tests/test_functional_adaptive_indices_linear_ce.lua` covers adaptive pooling
  indices, assert_int_or_pair, and linear_cross_entropy;
- `tests/test_transforms_composed_extra.lua` covers composed/independent/
  reshape/cat/stack transforms, Jacobians, and validation;
- `tests/test_cdf_transform_utils_more.lua` covers CumulativeDistributionTransform,
  _sum_rightmost/_standard_normal, and transform_to cases;
- `tests/test_distribution_modes.lua` covers Normal/Exponential/Categorical/
  Geometric/Poisson mode values, shapes, and dtypes;
- `tests/test_distribution_modes2.lua` covers Gumbel/Laplace/Cauchy/LogNormal/
  Pareto mode values and shapes;
- `tests/test_distribution_modes3.lua` covers Binomial/Gamma/Beta/Weibull/
  HalfNormal mode values, clamping, and shapes;
- `tests/test_distribution_modes4.lua` covers Bernoulli/Chi2/HalfCauchy/StudentT/
  Dirichlet mode values, batching, and dtypes;
- `tests/test_distribution_modes5_functional_fractional.lua` covers GPD/VonMises/
  NegativeBinomial mode and fractional pooling index wrappers;
- `tests/test_distribution_mode_mixture_cdf_inverse.lua` covers OneHot/
  Independent mode, mixture cdf, _InverseTransform, and is_coalesced;
- `tests/test_distribution_modes6_enumerate.lua` covers Wishart/MVN/LowRank/
  Kumaraswamy mode and Independent enumerate_support;
- `tests/test_distribution_icdf_mode_logits.lua` covers Fisher/InverseGamma icdf,
  Fisher mode, and Bernoulli/Categorical logits;
- `tests/test_distribution_logits_more.lua` covers logits for five more
  distributions, clamping, shapes, and dtypes;
- `tests/test_distribution_logits_uniform_entropy_hook.lua` covers CB logits,
  Uniform mode, LogisticNormal rsample, Binomial entropy, and module hook;
- `tests/test_transform_to_combinators_module_compile.lua` covers transform_to
  combinators, codomain metadata, and Module compile;
- `tests/test_functional_inplace_activations.lua` covers in-place functional
  activation and dropout wrappers plus validation.

## [0.140.0] — 2026-12-26

### Added

- `Tensor:truediv_`, `matmul_`, `addr_`, `rsub_`, and `rdiv_` add more in-place
  arithmetic methods;
- `torch.arcsinh`/`arccosh`/`arctanh` aliases, Tensor methods, and
  `Tensor:hypot_` add inverse-hyperbolic and in-place hypot helpers;
- `torch.eigh`/`householder_product`/`inv`, `Tensor:inv`, and
  `Tensor:is_inference` add eigen/inverse/predicate helpers;
- `Tensor:detach_` and in-place `asinh_`/`acosh_`/`atanh_`/`arcsin_` methods
  add in-place unary operations;
- `Tensor:arccos_`/`arctan_`/`arcsinh_`/`arccosh_`/`arctanh_` add more in-place
  unary methods;
- `Tensor:erfcx_`/`expit_`/`negative_` and `logaddexp_`/`logaddexp2_` add
  in-place special-function helpers;
- `torch.logical_and_/or_/xor_/not_` and `torch.radd` add top-level logical and
  reverse-add aliases;
- `torch.rmul`/`rdiv`, `LogisticNormal`, `OneHotCategoricalStraightThrough`, and
  two-argument transform log-det propagation extend arithmetic and
  distributions;
- `F.multi_head_attention_forward` honors `bias_k`/`bias_v`, `add_zero_attn`,
  `static_k`/`static_v`, and pads attention/key-padding masks for appended
  key/value positions;
- `Tensor:searchsorted`/`bucketize`, in-place `scatter_reduce_`/`index_reduce_`,
  and `torch.scatter_reduce_` add sorting and reduce-scatter helpers;
- `Optimizer:register_step_pre_hook` and `register_step_post_hook` add
  removable hooks around optimizer steps;
- `Optimizer:register_state_dict_pre_hook`/`post_hook` and
  `register_load_state_dict_pre_hook`/`post_hook` add state serialization hooks;
- `Uniform`/`Gumbel`/`LogNormal`/`Independent`/`TransformedDistribution:rsample`
  add reparameterized sampling aliases;
- `Laplace`/`Cauchy`/`HalfNormal`/`MultivariateNormal`/
  `LowRankMultivariateNormal:rsample` add more sampling aliases;
- `Exponential`/`HalfCauchy`/`RelaxedBernoulli`/`RelaxedOneHotCategorical`/
  `ExpRelaxedCategorical:rsample` add relaxed/exponential sampling aliases;
- explicit multi-dimensional sample shapes now work for Cauchy/Exponential/
  Geometric/Laplace/LogNormal/HalfNormal/HalfCauchy/Weibull/Pareto/relaxed
  categoricals, Normal preserves dtype, and batched CorrCholeskyTransform
  inverse shapes are fixed;
- `Beta`/`Dirichlet`/`Gamma`/`StudentT`/`Weibull:rsample` add sampling aliases;
- `Categorical`/`OneHotCategorical` support explicit sample shapes (including
  batched probs), and sample shape validation rejects non-integer/negative dims;
- `torch.index_reduce_` and `unsafe_split`/`unsafe_chunk`/`unsafe_split_with_sizes`
  (top-level and Tensor methods) add reduce-scatter and split aliases;
- `FisherSnedecor`/`Kumaraswamy`/`VonMises`/`Pareto`/`ContinuousBernoulli:rsample`
  add reparameterized sampling aliases;
- `GeneralizedPareto` and `InverseGamma` distributions plus `constraints`,
  `transform_to`, and `biject_to` add distribution and constraint APIs;
- `register_kl` adds a custom KL registry, and constraints gain `dependent`,
  `one_hot`, `multinomial`, integer, `square`, and `symmetric` checks;
- constraints add `is_dependent`, `lower_triangular`, `cat`, `stack`, and
  `MixtureSameFamilyConstraint` combinators;
- `lower_cholesky`/`corr_cholesky`/`positive_definite`/`positive_semidefinite`
  checks now validate triangularity, diagonal/norm positivity, symmetry, and
  eigenvalues;
- `Normal`/`Uniform`/`Bernoulli`/`Exponential`/`Laplace:expand(batch_shape)`
  add batch-shape expansion methods;
- `Beta`/`Gamma`/`Gumbel`/`Cauchy`/`LogNormal:expand(batch_shape)` add more
  batch-shape expansion methods;
- `HalfNormal`/`HalfCauchy`/`Weibull`/`Pareto`/`StudentT:expand(batch_shape)`
  add more batch-shape expansion methods;
- `Chi2`/`Geometric`/`NegativeBinomial`/`Poisson`/`ContinuousBernoulli:expand`
  add batch-shape expansion methods;
- `Binomial`/`FisherSnedecor`/`Kumaraswamy`/`VonMises`/`RelaxedBernoulli:expand`
  add batch-shape expansion methods.

### Tests

- `tests/test_tensor_more_inplace_ops.lua` covers in-place truediv/matmul/addr/
  rsub/rdiv, dtypes, and validation;
- `tests/test_arc_hyperbolic_hypot_inplace.lua` covers arcsinh/arccosh/arctanh
  aliases, Tensor methods, hypot_, dtypes, and validation;
- `tests/test_eigh_householder_inv_helpers.lua` covers eigh/householder_product/
  inv, Tensor:inv, is_inference, dtypes, and validation;
- `tests/test_tensor_more_inplace_unary.lua` covers detach_ and in-place
  asinh_/acosh_/atanh_/arcsin_, dtypes, and validation;
- `tests/test_tensor_more_inplace_unary2.lua` covers arccos_/arctan_/arcsinh_/
  arccosh_/arctanh_, dtypes, and validation;
- `tests/test_tensor_special_inplace_more.lua` covers erfcx_/expit_/negative_/
  logaddexp_/logaddexp2_, dtypes, and validation;
- `tests/test_toplevel_logical_inplace.lua` covers top-level logical in-place
  aliases, radd, dtypes, and validation;
- `tests/test_logistic_straight_rmul.lua` covers rmul/rdiv, LogisticNormal,
  StraightThrough, transform log-prob propagation, shapes, and validation;
- `tests/test_mha_functional_options.lua` covers multi-head bias/zero/static
  options and mask padding, dtypes, and validation;
- `tests/test_searchsorted_scatter_reduce.lua` covers searchsorted/bucketize,
  in-place reduce scatter, dtypes, and validation;
- `tests/test_optimizer_step_hooks.lua` covers optimizer step pre/post hooks,
  argument replacement, removal, ordering, and validation;
- `tests/test_optimizer_state_hooks.lua` covers state_dict/load pre/post hooks,
  replacements, removal, prepend ordering, and validation;
- `tests/test_rsample_methods.lua` covers rsample on reparameterizable
  distributions, shapes, dtypes, and validation;
- `tests/test_rsample_methods_more.lua` covers Laplace/Cauchy/HalfNormal/
  MultivariateNormal/LowRankMultivariateNormal rsample, shapes, dtypes, and
  validation;
- `tests/test_rsample_methods_more2.lua` covers Exponential/HalfCauchy/relaxed
  categorical rsample, shapes, dtypes, and validation;
- `tests/test_distribution_shape_fixes.lua` covers multi-dimensional sample
  shapes, dtype preservation, and relaxed categorical shapes;
- `tests/test_rsample_methods_more3.lua` covers Beta/Dirichlet/Gamma/StudentT/
  Weibull rsample, shapes, dtypes, and validation;
- `tests/test_categorical_shape_sampling.lua` covers Categorical/OneHot
  explicit/batched sample shapes, defaults, dtypes, and validation;
- `tests/test_unsafe_split_index_reduce.lua` covers index_reduce_ and unsafe
  split/chunk aliases, dtypes, and validation;
- `tests/test_rsample_methods_more4.lua` covers FisherSnedecor/Kumaraswamy/
  VonMises/Pareto/ContinuousBernoulli rsample, shapes, and dtypes;
- `tests/test_gpd_invgamma_constraints.lua` covers GeneralizedPareto,
  InverseGamma, constraint checks, transform_to/biject_to, and validation;
- `tests/test_register_kl_constraints_extra.lua` covers register_kl custom
  families, built-in KL preservation, extra constraints, and validation;
- `tests/test_constraints_combinators.lua` covers is_dependent,
  lower_triangular, cat, stack, MixtureSameFamilyConstraint, and validation;
- `tests/test_constraints_matrix_checks.lua` covers lower_cholesky,
  corr_cholesky, positive_definite/semidefinite checks, and dtypes;
- `tests/test_distribution_expand_methods.lua` covers Normal/Uniform/Bernoulli/
  Exponential/Laplace expand, shapes, dtypes, and validation;
- `tests/test_distribution_expand_methods2.lua` covers Beta/Gamma/Gumbel/
  Cauchy/LogNormal expand, shapes, dtypes, and validation;
- `tests/test_distribution_expand_methods3.lua` covers HalfNormal/HalfCauchy/
  Weibull/Pareto/StudentT expand, shapes, dtypes, and validation;
- `tests/test_distribution_expand_methods4.lua` covers Chi2/Geometric/
  NegativeBinomial/Poisson/ContinuousBernoulli expand, shapes, and validation;
- `tests/test_distribution_expand_methods5.lua` covers Binomial/FisherSnedecor/
  Kumaraswamy/VonMises/RelaxedBernoulli expand, shapes, and validation.

## [0.139.0] — 2026-12-23

### Added

- `kl_divergence` gains ClosedForms for ContinuousBernoulli, Binomial,
  Multinomial, OneHotCategorical, and Uniform families;
- `Module:state_dict` accepts `destination`, `prefix`, and `keep_vars`
  options;
- `F.multi_head_attention_forward` adds attention masks, key padding masks, and
  optional attention-weight returns;
- `torch.utils.data.StackDataset`, `ChainDataset`, and
  `BufferedShuffleDataset` add dataset wrappers;
- `kl_divergence` supports Gumbel; `torch.set_printoptions`/`get_printoptions`,
  `torch.can_cast`, and `torch.is_sparse` add utility compatibility;
- `Module:load_state_dict` gains `assign` to replace parameter/buffer tensors;
- `Tensor:gcd`, `Tensor:lcm`, `Tensor:ger`, `Tensor:inner`, and
  `Tensor:tensordot` add method forms of the math helpers;
- `Tensor:argwhere`, `Tensor:bincount`, `Tensor:histc`,
  `Tensor:matrix_rank`, and `Tensor:eig` add more method forms;
- `torch.logdet`, `Tensor:logdet`, `Tensor:cond`, `Tensor:eigvals`, and
  `Tensor:symeig` add determinant/condition/eigenvalue helpers;
- `torch.linear`, `torch.fold`, `torch.conv1d`, `torch.conv3d`, and
  `torch.conv_transpose3d` add top-level functional aliases;
- `torch.conv_transpose1d`, `torch.embedding_bag`, and
  `torch.max_unpool1d/2d/3d` add more top-level functional aliases;
- `F.upsample_linear1d`/`upsample_trilinear3d` and their top-level aliases,
  plus `torch.avg_pool1d`/`avg_pool3d`/`max_pool1d`, complete pooling/upsample
  wrappers;
- `torch.upsample_nearest`/`bilinear`/`bicubic` and
  `torch.adaptive_avg_pool2d`/`adaptive_max_pool2d` add more top-level aliases;
- `torch.adaptive_avg_pool1d/3d`, `torch.adaptive_max_pool1d/3d`, and
  `torch.max_pool3d` complete the pooling aliases;
- `torch.batch_norm`/`group_norm`/`instance_norm`, `torch.normalize`, and
  `torch.grid_sample` add top-level normalization and sampling aliases;
- `torch.max_pool1d/2d/3d_with_indices`, `torch.affine_grid`, and
  `torch.local_response_norm` complete the functional aliases;
- `Tensor:diagflat`, `Tensor:reshape_as`, `Tensor:negative`,
  `split_with_sizes`, and `renorm` add shape/value utilities;
- `optim.SparseAdam` adds the SparseAdam optimizer API with dense-gradient
  updates;
- `nn.utils.prune` adds unstructured/random/L1/mask pruning, removal, and
  state detection;
- `nn.utils.prune.ln_structured`/`global_unstructured` and
  `torch.autograd.enable_grad`/`no_grad`/`inference_mode` expand pruning and
  grad-mode compatibility;
- `Tensor:betainc`, `Tensor:betaincinv`, `Tensor:betaln`,
  `Tensor:multigammaln`, and `Tensor:zeta` add special-function methods;
- `Tensor:dist`, `Tensor:cdist`, `Tensor:pdist`,
  `Tensor:pairwise_distance`, and `Tensor:cosine_similarity` add distance
  methods;
- `Tensor:bilinear`, `Tensor:unflatten`, `Tensor:rot90`, `Tensor:movedim`,
  `Tensor:flipud`, and `Tensor:fliplr` add layout/value methods;
- `Binomial`/`Multinomial`/`Wishart`/`LKJCholesky` accept explicit sample
  shapes and `nn.utils.skip_init` adds uninitialized module construction;
- `Poisson`/`NegativeBinomial`/`Dirichlet`/`ContinuousBernoulli`/
  `MultivariateNormal` sample methods also accept explicit sample shapes;
- `LowRankMultivariateNormal`/`MultivariateNormal` covariance methods and
  remaining explicit sample shapes (including batched LKJCholesky and mixtures)
  complete the distribution API;
- `Tensor:rsub`/`rdiv`/`radd`/`rmul` and `Tensor:softmin` add reverse arithmetic
  and softmin methods;
- `Tensor:fft`/`rfft`/`ifft`/`irfft`/`fft2` add FFT methods;
- `Tensor:fftn`/`ifftn`/`rfftn`/`irfftn`/`fftshift` add N-D FFT and shift
  methods;
- `Tensor:hfft`/`ihfft`/`hfft2`/`ihfft2`/`hfftn` add Hermitian FFT methods;
- `Tensor:ihfftn`, `Tensor:rfft2`, `Tensor:irfft2`, `Tensor:ifft2`, and
  `Tensor:ifftshift` complete the FFT method surface;
- `torch.view_as_complex`, `torch.angle`, `torch.polar`, and their Tensor
  methods add complex construction/angle helpers;
- `Tensor:logical_xor`, `Tensor:addr`, `Tensor:isin`, `Tensor:fold`,
  `Tensor:nelement`, and `Tensor:is_same_size` add miscellaneous methods;
- `torch.random` exposes the RNG seed/state functions as a namespace;
- `torch.ctc_loss`, `torch.multi_head_attention_forward`, `torch.unflatten`,
  and `torch.fractional_max_pool2d`/`fractional_max_pool3d` add top-level
  aliases;
- `Tensor:addbmm`, `Tensor:addmv`, `Tensor:chain_matmul`, `Tensor:is_nonzero`,
  and `Tensor:triangular_solve` add matmul/predicate methods;
- `torch.conj`/`conj_physical`/`resolve_conj`/`resolve_neg` and Tensor methods
  add conjugate/resolve compatibility;
- `torch.softmax2d`, `torch.hardshrink`, `torch.softshrink`,
  `torch.tanhshrink`, and `torch.glu` add top-level activation aliases;
- `torch.constant_pad_nd` and the 1-D/2-D reflection/replication pad aliases
  add top-level padding helpers;
- `F.reflection_pad3d`/`replication_pad3d`/`circular_pad` and the 3-D top-level
  reflection/replication aliases complete padding support;
- `torch.leaky_relu`/`prelu`/`rrelu`, `torch.circular_pad`, and
  `Tensor:renorm_` add activation/padding/in-place helpers;
- `nn.init.normal_` and sparse/pinned/quantized/meta tensor predicates add
  initialization and storage helpers;
- `torch.matrix_norm`/`vector_norm`, their Tensor methods, and
  `torch.linalg.polar` add norm and polar decomposition helpers;
- `torch.isreal`, `Tensor:isreal`, `Tensor:logical_not_`, `Tensor:stft`, and
  `Tensor:istft` add predicate and spectral methods;
- `Tensor:airy_ai`, `Tensor:chebyshev_polynomial_t`,
  `Tensor:legendre_polynomial_p`, `Tensor:laguerre_polynomial_l`, and
  `Tensor:hermite_polynomial_h` add special-polynomial methods;
- `Tensor:chebyshev_polynomial_u/v/w` and
  `Tensor:shifted_chebyshev_polynomial_t/u` complete the Chebyshev methods;
- `Tensor:modified_bessel_i0/i1`, `Tensor:scaled_modified_bessel_k0/k1`, and
  `Tensor:shifted_chebyshev_polynomial_v` add Bessel/Chebyshev methods;
- `Tensor:expit`, `Tensor:gammainc`, `Tensor:gammaincc`,
  `Tensor:gammaln`, and `Tensor:psi` add special-function methods;
- `Tensor:arcsin`/`arccos`/`arctan`/`arctan2` and
  `Tensor:shifted_chebyshev_polynomial_w` add inverse-trig/polynomial methods;
- `Tensor:multiply`, `Tensor:subtract`, `Tensor:power`, `Tensor:cbrt`, and
  `Tensor:floordiv` add arithmetic alias methods;
- `Tensor:cov`/`corrcoef`/`cumulative_trapezoid`/`gradient` and
  `torch.trapz` add statistics/calculus method aliases;
- `torch.multiply`/`subtract`/`power`/`cbrt`/`floordiv` add top-level
  arithmetic aliases;
- `torch.modf`/`Tensor:modf` and `torch.bitwise_and/or/xor` (plus Tensor
  methods) add fractional-part and integer bitwise helpers;
- `torch.bitwise_not`, `torch.bitwise_left_shift`, and
  `torch.bitwise_right_shift` (plus Tensor methods) complete the bitwise
  helpers;
- `Tensor:bitwise_and_`/`or_`/`xor_`/`not_`/`left_shift_`/`right_shift_` add
  in-place bitwise methods;
- `torch.im2col`/`col2im`, `torch.getrf`/`getrs`, and `torch.eigvals` add
  top-level convolution/LAPACK aliases;
- `torch.eigvalsh`, `torch.vdot`, `torch.cond`, `torch.multi_dot`, and
  `torch.tensorsolve` add top-level linalg helpers;
- `torch.tensorinv` and `Tensor:spectrogram`/`mel_spectrogram`/`resample`/
  `griffin_lim` add tensor and signal methods;
- `Tensor:bernoulli`, `Tensor:cauchy_`, `Tensor:geometric_`,
  `Tensor:log_normal_`, and `Tensor:random_` add random methods;
- `Tensor:uniform`, `Tensor:normal`, `Tensor:exponential`, `Tensor:cauchy`,
  and `Tensor:geometric` add out-of-place sampling methods;
- `F.constant_pad_nd`, `F.reflection_pad1d/2d`, and
  `F.replication_pad1d/2d` complete the functional padding helpers;
- `Tensor:log_normal`, `Tensor:poisson`, `Tensor:is_set_to`,
  `Tensor:share_memory_`, and `Tensor:is_shared` add sampling and memory
  helpers;
- `nn.register_module_full_backward_hook` and
  `register_module_full_backward_pre_hook` add global backward hooks;
- `Tensor:new_tensor`/`new_empty_strided`/`layout`, `Module:extra_repr`,
  and `Module:set_submodule` add tensor creation and module introspection
  helpers;
- `Tensor:is_strided`/`is_distributed`/`is_non_overlapping_and_dense`,
  `Tensor:fix`, and `Tensor:char` add predicate and conversion aliases;
- `F.rms_norm`/`torch.rms_norm`, `torch.gumbel_softmax`, and
  `torch.lp_pool1d`/`lp_pool2d` add normalization and pooling aliases;
- `torch.lp_pool3d`, `torch.scaled_dot_product_attention`, `torch.upsample`,
  `nn.utils.prune.random_structured`, and `parametrize.cached` add remaining
  aliases and pruning helpers;
- StickBreaking/CorrCholesky/PositiveDefinite transforms, `Wishart:covariance`,
  and batched `MixtureSameFamily:sample(shape)` extend distributions;
- `torch.linalg.svd_lowrank`/`pca_lowrank`, their top-level aliases, and Tensor
  methods add low-rank SVD/PCA helpers;
- `torch.geqrf`/`orgqr`/`ormqr` implement Householder QR factor APIs, and
  `torch.solve_triangular`/`ldl_solve` add top-level LAPACK aliases;
- `Tensor:geqrf`/`orgqr`/`ormqr` methods and `torch.lu_factor`/`ldl_factor`
  top-level aliases expose factor helpers;
- `torch.cholesky_ex`/`inv_ex`/`solve_ex`/`lu_factor_ex`/`ldl_factor_ex` add
  top-level `*_ex` linalg aliases;
- `Tensor:mT`/`mH`, `Tensor:short`/`byte`, and `Tensor:pin_memory` add matrix
  transpose, cast, and memory compatibility methods;
- `torch.asinh`/`acosh`/`atanh`, their Tensor methods, and `torch.rsub` add
  inverse-hyperbolic and reverse-subtraction helpers;
- `torch.clip`/`fix`/`sgn`/`truediv` and Tensor `sgn`/`truediv` add math
  aliases;
- `Tensor:vdot` and `addmm_`/`addmv_`/`addbmm_`/`baddbmm_` add dot and in-place
  matmul accumulation methods.

### Tests

- `tests/test_kl_more.lua` covers new KL families, equal-count constraints,
  uniform support containment, and mixed-family errors;
- `tests/test_state_dict_args.lua` covers destination merging, prefixes,
  keep_vars, recursive keys, hooks, and validation;
- `tests/test_multihead_attention_functional.lua` covers projections, manual
  attention parity, attn/key-padding masks, weight options, dropout eval, and
  validation;
- `tests/test_dataset_wrappers.lua` covers stacked/concatenated/shuffled
  datasets, seeded determinism, DataLoader integration, and validation;
- `tests/test_gumbel_kl_printoptions.lua` covers Gumbel KL, can_cast, print
  options, sparse predicate, and validation;
- `tests/test_load_state_dict_assign.lua` covers copy vs assign, parameters,
  buffers, child modules, strictness, and validation;
- `tests/test_tensor_math_methods.lua` covers gcd/lcm/ger/inner/tensordot
  methods, dtypes, and validation;
- `tests/test_tensor_methods_more.lua` covers argwhere, bincount, histc,
  matrix_rank, and eig methods;
- `tests/test_logdet_cond_methods.lua` covers logdet, condition numbers,
  eigvals, symeig, dtypes, and validation;
- `tests/test_toplevel_nn_aliases.lua` covers linear/fold/conv aliases,
  shapes, dtypes, and validation;
- `tests/test_toplevel_nn_aliases2.lua` covers conv_transpose1d,
  embedding_bag, max_unpool aliases, dtypes, and validation;
- `tests/test_toplevel_nn_aliases3.lua` covers linear1d/trilinear3d upsample,
  avg/max pooling aliases, dtypes, and validation;
- `tests/test_toplevel_nn_aliases4.lua` covers nearest/bilinear/bicubic
  upsample, adaptive pooling, dtypes, and validation;
- `tests/test_toplevel_nn_aliases5.lua` covers adaptive pooling 1d/3d,
  max_pool3d, indices, dtypes, and validation;
- `tests/test_toplevel_nn_aliases6.lua` covers batch/group/instance norm,
  normalize, grid_sample, dtypes, and validation;
- `tests/test_toplevel_nn_aliases7.lua` covers max-pool-with-indices,
  affine_grid, local_response_norm, dtypes, and validation;
- `tests/test_tensor_utils_more.lua` covers diagflat/reshape_as/negative,
  split_with_sizes, renorm, shapes, and validation;
- `tests/test_sparse_adam.lua` covers convergence, lazy state, gradient
  skipping, weight decay, parameter groups, and serialization;
- `tests/test_prune.lua` covers mask/random/L1 pruning, fractions, restore,
  state detection, and validation;
- `tests/test_autograd_prune_more.lua` covers grad-mode aliases, structured and
  global pruning, and validation;
- `tests/test_tensor_special_methods.lua` covers beta/gamma/zeta methods,
  broadcasting, dtypes, and validation;
- `tests/test_tensor_distances.lua` covers dist/cdist/pdist/pairwise/cosine
  methods, dtypes, and validation;
- `tests/test_tensor_layout_methods.lua` covers bilinear/unflatten/rot90/
  movedim/flip methods, dtypes, and validation;
- `tests/test_sample_shapes_skip_init.lua` covers explicit distribution sample
  shapes, skip_init parameters/buffers, and validation;
- `tests/test_distribution_sample_shapes2.lua` covers sample shapes for
  Poisson/NegativeBinomial/Dirichlet/ContinuousBernoulli/MVN and validation;
- `tests/test_covariance_sample_shapes.lua` covers covariance methods,
  LowRank/Mixture/LKJ sample shapes, and validation;
- `tests/test_tensor_reverse_ops.lua` covers reverse arithmetic, softmin,
  broadcasting, dtypes, and validation;
- `tests/test_tensor_fft_methods.lua` covers fft/ifft/rfft/irfft/fft2
  round-trips, norm/options, dtypes, and validation;
- `tests/test_tensor_fft_methods2.lua` covers fftn/ifftn/rfftn/irfftn/fftshift,
  dimensions, dtypes, and validation;
- `tests/test_tensor_hermitian_fft_methods.lua` covers hfft/ihfft/hfft2/
  ihfft2/hfftn, dtypes, and validation;
- `tests/test_tensor_fft_methods3.lua` covers ihfftn/rfft2/irfft2/ifft2/
  ifftshift, inverses, dtypes, and validation;
- `tests/test_complex_helpers.lua` covers view_as_complex/angle/polar,
  methods, dtypes, and validation;
- `tests/test_tensor_misc_methods.lua` covers logical_xor/addr/isin/fold and
  metadata helpers, dtypes, and validation;
- `tests/test_tensor_matmul_methods.lua` covers addbmm/addmv/chain_matmul/
  is_nonzero/triangular_solve, dtypes, and validation;
- `tests/test_complex_conj_helpers.lua` covers conj/conj_physical/resolve
  helpers, Tensor methods, dtypes, and validation;
- `tests/test_toplevel_activation_aliases.lua` covers softmax2d, shrink
  functions, glu, dtypes, and validation;
- `tests/test_toplevel_pad_aliases.lua` covers constant/reflection/replication
  padding aliases, dtypes, and validation;
- `tests/test_pad_functional_aliases.lua` covers 3-D/circular functional and
  top-level padding helpers, dtypes, and validation;
- `tests/test_toplevel_activation_pad_more.lua` covers leaky_relu/prelu/rrelu,
  circular_pad, renorm_, dtypes, and validation;
- `tests/test_init_normal_predicates.lua` covers normal_ initialization,
  storage predicates, and validation;
- `tests/test_norm_polar_helpers.lua` covers matrix/vector norms, polar
  decomposition, dtypes, and validation;
- `tests/test_tensor_real_stft_methods.lua` covers isreal/logical_not_/stft/
  istft, dtypes, and validation;
- `tests/test_tensor_special_polynomials.lua` covers Airy/Chebyshev/Legendre/
  Laguerre/Hermite methods, shapes, dtypes, and validation;
- `tests/test_tensor_chebyshev_polynomials.lua` covers Chebyshev U/V/W and
  shifted variants, shapes, dtypes, and validation;
- `tests/test_tensor_bessel_methods.lua` covers Bessel methods and shifted
  Chebyshev V, shapes, dtypes, and validation;
- `tests/test_tensor_special_methods2.lua` covers expit/gammainc/gammaln/psi,
  shapes, dtypes, and validation;
- `tests/test_tensor_arc_methods.lua` covers arcsin/arccos/arctan/arctan2 and
  shifted Chebyshev W, shapes, dtypes, and validation;
- `tests/test_tensor_arithmetic_aliases.lua` covers multiply/subtract/power/
  cbrt/floordiv, broadcasting, dtypes, and validation;
- `tests/test_tensor_stats_calculus_methods.lua` covers cov/corrcoef/
  cumulative_trapezoid/gradient, trapz, dtypes, and validation;
- `tests/test_toplevel_arithmetic_aliases.lua` covers multiply/subtract/power/
  cbrt/floordiv aliases, dtypes, and validation;
- `tests/test_modf_bitwise.lua` covers modf and bitwise and/or/xor, methods,
  dtypes, and validation;
- `tests/test_bitwise_more.lua` covers bitwise_not/shift helpers, methods,
  broadcasting, dtypes, and validation;
- `tests/test_bitwise_inplace.lua` covers in-place bitwise methods, dtypes,
  and shape validation;
- `tests/test_toplevel_linalg_col2im.lua` covers im2col/col2im, getrf/getrs,
  eigvals, dtypes, and validation;
- `tests/test_toplevel_linalg_more.lua` covers eigvalsh/vdot/cond/multi_dot/
  tensorsolve, dtypes, and validation;
- `tests/test_tensor_signal_methods.lua` covers spectrogram/mel/resample/
  griffin_lim, tensorinv, dtypes, and validation;
- `tests/test_tensor_random_methods.lua` covers bernoulli/cauchy_/geometric_/
  log_normal_/random_, dtypes, and validation;
- `tests/test_tensor_distribution_methods.lua` covers uniform/normal/
  exponential/cauchy/geometric methods, immutability, dtypes, and validation;
- `tests/test_pad_functional_more.lua` covers constant/reflection/replication
  functional pad helpers, dtypes, and validation;
- `tests/test_tensor_random_memory_more.lua` covers log_normal/poisson,
  is_set_to/share_memory/is_shared, dtypes, and validation;
- `tests/test_global_backward_hooks.lua` covers global backward/pre hooks,
  removal, nested modules, local/global composition, no-grad, and validation;
- `tests/test_tensor_module_helpers.lua` covers new_tensor/new_empty_strided/
  layout and Module extra_repr/set_submodule;
- `tests/test_tensor_predicate_alias_methods.lua` covers is_strided/
  is_distributed/non-overlap/fix/char, dtypes, and immutability;
- `tests/test_rms_pool_aliases.lua` covers rms_norm, gumbel_softmax, lp_pool,
  dtypes, and validation;
- `tests/test_aliases_pool_attention_prune.lua` covers lp_pool3d, scaled
  attention, upsample, random_structured, cached, and validation;
- `tests/test_transforms_wishart_mixture.lua` covers StickBreaking/CorrCholesky/
  PositiveDefinite, Wishart covariance, batched Mixture sampling, and validation;
- `tests/test_lowrank_svd_pca.lua` covers svd_lowrank/pca_lowrank, top-level and
  Tensor methods, reconstruction, dtypes, and validation;
- `tests/test_qr_lapack_aliases.lua` covers geqrf/orgqr/ormqr, solve_triangular,
  ldl_solve, dtypes, and validation;
- `tests/test_tensor_qr_lu_factor_methods.lua` covers Tensor QR methods,
  lu_factor/ldl_factor aliases, dtypes, and validation;
- `tests/test_linalg_ex_aliases.lua` covers cholesky/inv/solve/lu/ldl *_ex
  aliases, info flags, dtypes, and validation;
- `tests/test_tensor_matrix_transpose_casts.lua` covers mT/mH, short/byte,
  pin_memory, dtypes, and validation;
- `tests/test_hyperbolic_inverse_methods.lua` covers asinh/acosh/atanh, Tensor
  methods, rsub, and validation;
- `tests/test_clip_fix_sgn_truediv.lua` covers clip/fix/sgn/truediv, complex
  sgn, dtypes, and validation;
- `tests/test_tensor_matmul_inplace_methods.lua` covers vdot and in-place
  matmul accumulation methods, dtypes, and validation;
- `tests/test_random_namespace.lua` covers seed determinism, state save/restore,
  initial seed, and validation;
- `tests/test_toplevel_nn_aliases8.lua` covers ctc_loss, multi-head attention,
  unflatten, fractional pooling aliases, dtypes, and validation;

## [0.138.0] — 2026-12-15

### Added

- `F.conv_transpose3d`/`nn.ConvTranspose3d` complete transposed 3-D support;
  `nn.LazyConv1d/3d` and `nn.LazyConvTranspose1d/2d/3d` add lazy variants;
- `Gamma`/`Chi2`/`Beta` gain `stddev`, `Dirichlet` gains `covariance`, and
  `Wishart` gains `entropy`;
- `torch.backends.cudnn`/`cuda.matmul` gain the standard TF32, benchmark,
  deterministic, and fp16-reduction configuration flags;
- `optim.swa_utils.AveragedModel`, `update_bn`, and the SWA/EMA averaging
  callbacks add stochastic weight averaging;
- `torch.backends.cuda` gains the flash/memory-efficient/math SDP query and
  enable flags;
- `F.ctc_loss` and `nn.CTCLoss` add the CTC forward algorithm with
  configurable blank, reduction, and `zero_infinity`;
- `nn.Module` gains state-dict pre/post hooks, and
  `nn.utils.stateless.functional_call` evaluates modules with temporary
  parameters/buffers;
- `torch.set_float32_matmul_precision`/`get_float32_matmul_precision` and the
  deterministic-algorithms/debug-mode flags add global execution controls;
- `torch.backends` gains `cudnn.benchmark_limit`, `mkldnn.deterministic`,
  `cuda.cufft_plan_cache`, and preferred linalg/blas library state;
- `optim.NAdam` adds Nesterov-accelerated Adam; `nn.utils.parametrize` and
  `nn.UninitializedParameter`/`UninitializedBuffer` add parametrizations and
  uninitialized placeholders;
- `nn.ZeroPad1d`, `nn.ZeroPad3d`, `nn.ReflectionPad3d`, and
  `nn.CircularPad3d` complete the padding module set;
- `nn.SyncBatchNorm`/`convert_sync_batchnorm` add single-process sync-batch-norm
  compatibility, and `nn.LazyInstanceNorm1d/2d/3d` add lazy instance norm;
- `F.hardshrink`, `F.softshrink`, `F.tanhshrink`, `F.unflatten`, and the
  `F.upsample_*` wrappers complete the functional surface;
- `F.bilinear`, `nn.Hardshrink`/`Softshrink`/`Tanhshrink`, and
  `parametrize.reparametrize` add the corresponding functional/module hooks;
- `RelaxedOneHotCategorical`/`ExpRelaxedCategorical` add relaxed simplex
  distributions, and `ContinuousBernoulli` gains `cdf`/`icdf`/`entropy`;
- `torch.lu`, `torch.lu_solve`, `torch.qr`, `torch.svd`, and
  `torch.block_diag` add the legacy top-level linear-algebra aliases;
- `torch.chain_matmul`, `torch.triangular_solve`, `torch.lstsq`,
  `torch.solve`, and `torch.cholesky` complete the legacy aliases;
- `torch.matrix_rank`, `torch.pinverse`, `torch.eig`, `torch.symeig`, and
  `torch.potrf` add the remaining legacy decomposition aliases;
- `torch.gesv`, `torch.getri`, `torch.potri`, `torch.syev`, and `torch.syevd`
  add the LAPACK-style solve/inverse/eigensolver aliases;
- `torch.set_default_tensor_type`/`get_default_tensor_type` and extra
  matmul/mkl backend flags add legacy configuration compatibility;
- `torch.arcsin`/`arccos`/`arctan`/`arctan2` and
  `torch.cumulative_trapezoid` add inverse-trig aliases and cumulative
  integration;
- `torch.gradient`, `torch.lapack`, `torch.serialization`,
  `torch.testing.assert_close`, and `torch.utils.checkpoint` add the remaining
  compatibility namespaces;
- `torch.gradient` now supports N-D inputs, coordinate spacing, `edge_order=2`,
  and per-dimension tables;
- `torch.utils.data` gains `IterableDataset`, `Sampler`, `default_collate`,
  `default_convert`, and `get_worker_info`; `DataLoader` now consumes
  `IterableDataset` streams with batching and `drop_last`;
- `torch.betainc`, `torch.betaincinv`, `torch.betaln`, and their
  `torch.special` aliases add regularized incomplete-beta helpers;
- `TransformedDistribution` and the affine/exp/sigmoid/softplus transforms add
  transformed-distribution support; `Normal:icdf` and the
  logit/tanh/power/log transforms extend the distribution API;
- `MixtureSameFamily` adds Categorical mixture distributions and
  `Normal:variance` completes the normal moments;
- `nn.register_module_forward_pre_hook`/`register_module_forward_hook` add
  global module hooks with removable handles;
- `AbsTransform`, `SoftmaxTransform`, `IdentityTransform`,
  `LowerCholeskyTransform`, and `MixtureSameFamily:cdf` extend transforms and
  mixtures;
- `torch.asarray`, `torch.scalar_tensor`, `torch.range`, `torch.gcd`, and
  `torch.lcm` add creation and integer helpers;
- `nn.AdaptiveLogSoftmaxWithLoss` adds clustered adaptive softmax output
  layers;
- `distributions.LKJCholesky` adds the LKJ correlation-Cholesky distribution
  with Onion sampling and log density;
- `nn.utils.orthogonal`/`remove_orthogonal` and the
  `nn.utils.parametrizations` wrappers add orthogonal weight parametrization;
- `torch.is_inference_mode_enabled`, anomaly flags,
  `Module:register_full_backward_pre_hook`, and `Module:share_memory` add
  runtime mode and hook compatibility;
- `F.fractional_max_pool2d`/`fractional_max_pool3d` and
  `nn.FractionalMaxPool2d`/`FractionalMaxPool3d` add fractional max pooling.

### Tests

- `tests/test_conv_transpose3d_lazy.lua` covers transposed 3-D values,
  lazy convolutions/transposes, parameter registration, and validation;
- `tests/test_distributions_moments2.lua` covers gamma/beta stddev,
  Dirichlet covariance, Wishart entropy, shapes, and validation;
- `tests/test_backends_flags.lua` covers backend defaults, toggling, and flag
  independence;
- `tests/test_swa_utils.lua` covers SWA/EMA averaging, AveragedModel forward
  swaps, update_bn iteration, and helper callables;
- `tests/test_backends_sdp.lua` covers SDP defaults, toggling, independence,
  and truthiness coercion;
- `tests/test_ctc_loss.lua` covers forced alignments, repeated labels,
  reductions, empty targets, zero_infinity, and validation;
- `tests/test_state_hooks_stateless.lua` covers state-dict hooks, handle
  removal, temporary parameter swaps, dotted paths, and validation;
- `tests/test_global_flags.lua` covers matmul precision, determinism flags,
  debug-mode mapping, and validation;
- `tests/test_backends_extra.lua` covers benchmark limits, mkldnn determinism,
  cuFFT cache state, and preferred library selection;
- `tests/test_nadam_parametrize.lua` covers NAdam convergence/weight decay,
  parametrization replacement/removal, and uninitialized materialization;
- `tests/test_padding_extra3d.lua` covers 1-D/3-D zero, reflection, and
  circular padding, asymmetric padding, and validation;
- `tests/test_sync_lazy_instance.lua` covers SyncBatchNorm behavior,
  conversion, lazy instance norm channels/options/dtypes, and validation;
- `tests/test_functional_extra4.lua` covers shrink functions, unflatten
  inference, upsample wrappers, dtypes, gradients, and validation;
- `tests/test_bilinear_shrink.lua` covers bilinear evaluation, shrink modules,
  reparametrization, dtypes, and validation;
- `tests/test_relaxed_distributions.lua` covers relaxed simplex sampling,
  log-probabilities, continuous-Bernoulli CDF/quantiles, and validation;
- `tests/test_linalg_aliases_blockdiag.lua` covers legacy LU/QR/SVD aliases,
  LU solve, block_diag assembly, and validation;
- `tests/test_legacy_linalg2.lua` covers chain_matmul, triangular solve,
  least-squares, solve, Cholesky, and validation;
- `tests/test_legacy_linalg3.lua` covers matrix rank, pseudoinverse,
  eig/symeig, Cholesky aliasing, dtypes, and validation;
- `tests/test_lapack_aliases.lua` covers gesv/getri/potri/syev/syevd,
  dtypes, upper flags, and validation;
- `tests/test_default_type_flags.lua` covers default tensor types/dtypes and
  matmul/mkl backend flags;
- `tests/test_arc_trapezoid.lua` covers inverse-trig aliases, cumulative
  trapezoid with x/initial, batch shapes, and validation;
- `tests/test_gradient_namespaces.lua` covers gradient differences, compatibility
  namespaces, assert_close, checkpoint pass-through, and validation;
- `tests/test_gradient_nd.lua` covers N-D gradients, coordinate spacing,
  edge-order boundaries, per-dimension tables, and validation;
- `tests/test_data_helpers.lua` covers dataset/sampler bases, collation,
  recursive conversion, worker info, and validation;
- `tests/test_iterable_dataloader.lua` covers iterable batching, drop_last,
  custom collation, exhaustion, option validation, tostring, and errors;
- `tests/test_beta_functions.lua` covers regularized beta CDF/inverse,
  log-beta, special aliases, shapes, and validation;
- `tests/test_transformed_distribution.lua` covers transform round-trips,
  samples, Jacobian-adjusted log-probabilities, composition, CDF/inverse, and
  validation;
- `tests/test_transforms_more.lua` covers Normal inverse CDF, logit/tanh/power/log
  transforms, Jacobians, and shapes;
- `tests/test_mixture_same_family.lua` covers mixture constructor validation,
  sampling, log-probabilities, mean/variance, batched mixtures, and shape
  restrictions;
- `tests/test_global_module_hooks.lua` covers global pre/post hooks, removal,
  nested modules, local/global composition, argument replacement, and
  validation;
- `tests/test_transforms_extra.lua` covers abs/softmax/identity/LowerCholesky
  transforms, mixture CDFs, and domain validation;
- `tests/test_creation_integer_helpers.lua` covers asarray, scalar_tensor,
  range with steps, gcd/lcm, and validation;
- `tests/test_adaptive_log_softmax.lua` covers head/tail construction,
  normalized log-probabilities, cluster combinations, bias options, gradients,
  and validation;
- `tests/test_lkj_cholesky.lua` covers validation, Cholesky/correlation samples,
  log densities, batched concentrations, and malformed inputs;
- `tests/test_parametrizations_utils.lua` covers weight/spectral norm wrappers,
  orthogonal square/rectangular weights, removal, and validation;
- `tests/test_grad_modes_hooks.lua` covers inference-mode tracking, anomaly
  flags, backward pre hooks, share_memory, and validation;
- `tests/test_fractional_pooling.lua` covers 2-D/3-D fractional pooling,
  modules, return_indices, dtypes, index bounds, and validation;
- `tests/test_transformed_distribution.lua` covers transform round-trips,
  samples, Jacobian-adjusted log-probabilities, composition, CDF/inverse, and
  validation;
- `tests/test_relaxed_distributions.lua` covers relaxed simplex sampling,
  log-probabilities, continuous-Bernoulli CDF/quantiles, and validation;

## [0.137.0] — 2026-12-11

### Added

- `F.max_unpool1d`, `F.max_unpool2d`, `F.max_unpool3d`,
  `nn.MaxUnpool1d`, `nn.MaxUnpool2d`, and `nn.MaxUnpool3d` scatter pooled
  values back into their spatial positions using integer indices;
- `torch.initial_seed`, `torch.empty_strided`, `torch.get_flush_denormal`,
  `torch.linalg.cholesky_solve`, and `torch.is_set_to` add runtime and
  layout aliases;
- `F.pixel_shuffle`, `F.pixel_unshuffle`, `F.channel_shuffle`,
  `torch.pixel_shuffle`, `torch.pixel_unshuffle`, and
  `torch.channel_shuffle` expose the channel-layout transforms functionally;
- `F.dropout1d`, `F.dropout2d`, `F.dropout3d`, `F.alpha_dropout`, and
  `F.feature_alpha_dropout` add the functional dropout variants;
- `torch.dropout`, `torch.dropout1d/2d/3d`, `torch.alpha_dropout`, and
  `torch.feature_alpha_dropout` expose those variants at the top level;
- `F.prelu`, `F.rrelu`, `F.glu`, `F.gumbel_softmax`, and
  `F.adaptive_max_pool1d` add the remaining functional activations and 1-D
  adaptive max pooling;
- `torch.expit`, `torch.zeta`, `torch.psi`, `torch.gammaln`,
  `torch.gammainc`, and `torch.gammaincc` expose the remaining special
  functions at the top level;
- `torch.airy_ai`, `torch.multigammaln`, `torch.modified_bessel_i0`,
  `torch.modified_bessel_i1`, `torch.scaled_modified_bessel_k0`, and
  `torch.scaled_modified_bessel_k1` complete that top-level surface;
- `nn.utils.clip_grad_norm_`, `nn.utils.clip_grad_norm`, and
  `nn.utils.clip_grad_value_` add gradient clipping; `nn.ModuleDict` and
  `nn.Parameter` add the missing container and parameter constructors;
- `torch.distributions.Exponential`, `Poisson`, `Laplace`, `Cauchy`, and
  `Geometric` add sampling, log-probability, moments, and CDFs where defined;
- `torch.distributions.LogNormal`, `HalfNormal`, `Weibull`, `Gumbel`, and
  `Pareto` add the corresponding positive/heavy-tail families;
- `torch.distributions.Gamma`, `Beta`, `Chi2`, `StudentT`, and
  `FisherSnedecor` add gamma-based continuous families with sampling,
  log-probability, CDFs where defined, and moments;
- `torch.distributions.Binomial`, `NegativeBinomial`, `Dirichlet`,
  `OneHotCategorical`, and `ContinuousBernoulli` add the remaining discrete
  and simplex families;
- `torch.distributions.Kumaraswamy`, `HalfCauchy`, `Multinomial`,
  `RelaxedBernoulli`, and `Rademacher` complete the distribution set;
- `torch.autograd.functional.hvp`/`vhp`, `torch.autograd.Variable`,
  `optim.lr_scheduler.SequentialLR`, and `optim.lr_scheduler.ChainedScheduler`
  add Hessian products and scheduler composition;
- `torch.distributions.kl_divergence` now covers Exponential, Laplace,
  Poisson, Gamma, and Beta pairs;
- `torch.distributions.VonMises`, `MultivariateNormal`,
  `LowRankMultivariateNormal`, and `Wishart` add circular and multivariate
  families; `kl_divergence` also covers MultivariateNormal pairs;
- `kl_divergence` adds LogNormal, HalfNormal, Chi2, Geometric, and
  LowRankMultivariateNormal closed forms;
- `kl_divergence` also covers Dirichlet, Wishart, Weibull, Pareto, and
  Rademacher pairs;
- `nn.Module` gains `add_module`, `get_submodule`, `children`, `modules`, and
  `named_modules` tree traversal helpers;
- `nn.Module` also gains `named_children`, `buffers`, `get_parameter`, and
  `get_buffer`; `nn.utils.get_total_norm` and `clip_grads_with_norm_` expose
  gradient-norm scaling;
- `F.max_pool1d/2d/3d` accept `return_indices`, and the corresponding
  `_with_indices` helpers return flat 1-based spatial indices;
- `F.adaptive_max_pool2d/3d` accept `return_indices`, and `nn.MaxPool1d/2d/3d`
  expose the same option;
- `nn.Module` gains `double`, `half`, `float`, `type`, and CPU `cpu()`
  conversion helpers;
- `nn.Module` also gains `register_module`, `_apply`, extra-state accessors,
  and a CPU `to_empty` no-op;
- `torch.autograd` gains grad-mode and multithreading state aliases, and
  `forward_ad` gains enter/exit/query dual-level helpers;
- `Beta`/`StudentT` gain `cdf` and `icdf`, and `FisherSnedecor` gains `cdf`,
  backed by a regularized incomplete-beta implementation;
- `Uniform` gains `cdf`, `icdf`, mean, and variance; `Exponential`, `Laplace`,
  `Gamma`, and `Chi2` gain quantile functions;
- `Cauchy`, `LogNormal`, `Weibull`, `Gumbel`, and `Pareto` gain closed-form
  quantile functions;
- `Poisson` gains `cdf`/`icdf`; `Geometric`, `HalfNormal`, `HalfCauchy`, and
  `Kumaraswamy` gain quantile functions;
- `Binomial`/`NegativeBinomial` gain `cdf`/`icdf`, and `Multinomial` gains
  `covariance`;
- `F.layer_norm`, `F.group_norm`, `F.instance_norm`, `F.batch_norm`, and
  `F.local_response_norm` add the functional normalization surface;
- `F.softmax2d`, `F.normalize`, `F.one_hot`, `F.embedding`, and
  `F.embedding_bag` add the remaining lookup/channel helpers;
- `F.upsample`, `F.affine_grid`, and `F.grid_sample` add upsampling and
  spatial sampling with zeros/border/reflection padding;
- `torch.fft.hfft`/`ihfft`, `hfft2`/`ihfft2`, and `hfftn`/`ihfftn` add the
  Hermitian real-spectrum transforms;
- `Cauchy`/`Rademacher` gain `entropy`, and `Binomial`/`NegativeBinomial`/
  `Geometric` gain `stddev`;
- `nn.LazyLinear`, `nn.LazyConv2d`, and `nn.LazyBatchNorm1d/2d/3d` infer
  feature/channel counts on first use;
- `F.conv1d`, `F.conv3d`, `F.conv_transpose1d`, `nn.Conv1d`, `nn.Conv3d`, and
  `nn.ConvTranspose1d` add 1-D and 3-D convolution support.

### Tests

- `tests/test_max_unpool.lua` covers 1-D/2-D/3-D unpooling, rectangular
  output sizes, modules, gradients, dtypes, and validation;
- `tests/test_runtime_aliases.lua` covers seed tracking, strided allocation,
  flush-denormal state, Cholesky solve, and storage identity;
- `tests/test_pixel_shuffle_ops.lua` covers pixel/channel shuffles, inverse
  round-trips, dtypes, gradients, and validation;
- `tests/test_dropout_functional.lua` covers channel/alpha dropout variants,
  inplace/eval behavior, dtypes, and validation;
- `tests/test_dropout_aliases.lua` covers the top-level aliases, channel
  consistency, inplace/eval behavior, dtypes, and validation;
- `tests/test_functional_extra2.lua` covers PReLU/RReLU/GLU/Gumbel softmax,
  adaptive max pooling with indices, dtypes, and validation;
- `tests/test_special_more_aliases.lua` covers expit/zeta/psi/gammaln and the
  incomplete gamma pair, scalar arguments, dtypes, and validation;
- `tests/test_special_bessel.lua` covers Airy, multigamma, and modified
  Bessel values, dtypes, and validation;
- `tests/test_nn_utils_containers.lua` covers gradient clipping,
  ModuleDict registration, Parameter cloning, and validation;
- `tests/test_distributions_extra.lua` covers the new distributions,
  log-probabilities, moments, sampling, shapes, and validation;
- `tests/test_distributions_more.lua` covers LogNormal/HalfNormal/Weibull/
  Gumbel/Pareto values, CDFs, moments, shapes, and validation;
- `tests/test_distributions_continuous.lua` covers Gamma/Beta/Chi2/StudentT/
  FisherSnedecor values, moments, sampling, shapes, and validation;
- `tests/test_distributions_discrete.lua` covers Binomial/NegativeBinomial/
  Dirichlet/OneHotCategorical/ContinuousBernoulli values, moments, and
  validation;
- `tests/test_distributions_extra2.lua` covers Kumaraswamy/HalfCauchy/
  Multinomial/RelaxedBernoulli/Rademacher values, sampling, and validation;
- `tests/test_autograd_schedulers.lua` covers HVP/VHP, Variable conversion,
  scheduler switching/chaining, and validation;
- `tests/test_kl_divergence_more.lua` covers the new closed-form KL pairs,
  non-negativity, dtypes, and family validation;
- `tests/test_distributions_multivariate.lua` covers VonMises, multivariate
  normal variants, Wishart, MVN KL, dtypes, and validation;
- `tests/test_kl_divergence_extra.lua` covers the additional KL families,
  non-negativity, dtypes, and mixed-family rejection;
- `tests/test_kl_divergence_extra2.lua` covers Dirichlet/Wishart/Weibull/
  Pareto/Rademacher KL values and validation;
- `tests/test_module_tree.lua` covers module registration, dotted lookup,
  child/module enumeration, parameter order, and validation;
- `tests/test_module_accessors.lua` covers named children, parameter/buffer
  lookup, buffer collection, gradient norms, and validation;
- `tests/test_max_pool_indices.lua` covers 1-D/2-D/3-D max-pool indices,
  stride/dilation, return_indices, and validation;
- `tests/test_maxpool_modules_indices.lua` covers module/adaptive index
  returns, options tables, and default value-only behavior;
- `tests/test_module_dtypes.lua` covers recursive dtype conversion, buffer
  conversion, CPU no-op, and dtype validation;
- `tests/test_module_extra.lua` covers registration aliasing, `_apply` order,
  extra-state storage, `to_empty`, and validation;
- `tests/test_autograd_state.lua` covers grad mode, multithreading state, dual
  levels, forward AD, and validation;
- `tests/test_distributions_cdf.lua` covers Beta/StudentT/Fisher CDFs,
  quantiles, tails, shapes, and dtypes;
- `tests/test_distributions_icdf.lua` covers Uniform/Exponential/Laplace/
  Gamma/Chi2 quantiles, round-trips, shapes, and validation;
- `tests/test_distributions_icdf2.lua` covers Cauchy/LogNormal/Weibull/Gumbel/
  Pareto quantiles, round-trips, shapes, and validation;
- `tests/test_distributions_icdf3.lua` covers Poisson/Geometric/HalfNormal/
  HalfCauchy/Kumaraswamy quantiles, round-trips, shapes, and validation;
- `tests/test_distributions_discrete_cdf.lua` covers Binomial/
  NegativeBinomial CDFs/quantiles, Multinomial covariance, and validation;
- `tests/test_functional_norm.lua` covers layer/group/instance/batch/LRN
  normalization, running statistics, and validation;
- `tests/test_functional_extra3.lua` covers softmax2d, normalize, one_hot,
  embedding, embedding_bag, and validation;
- `tests/test_functional_grid.lua` covers upsampling, affine grids, grid
  sampling modes/padding, and validation;
- `tests/test_fft_hermitian.lua` covers hfft/ihfft, 2-D/N-D variants,
  conjugation, dtypes, norms, and validation;
- `tests/test_distributions_moments.lua` covers entropy/stddev values,
  variance consistency, shapes, and dtypes;
- `tests/test_lazy_modules.lua` covers lazy initialization, parameter
  registration, dtype conversion, and validation;
- `tests/test_conv_nd.lua` covers 1-D/3-D convolution, transposed 1-D,
  gradients, dtypes, and validation;

## [0.136.1] — 2026-12-07

### Fixed

- preload libstdc++ alongside libasan so the ASAN `__cxa_throw` interceptor
  works in the gcc CI job (fixes the 0.136.0 sanitizer job abort).

## [0.136.0] — 2026-12-07

### Added

- ASAN+UBSAN suite now runs in the gcc GitHub Actions matrix job; release
  workflow runs it on tags.  Signed assets, macOS binaries and CUDA remain
  environment-blocked.

## [0.135.1] — 2026-12-07

### Fixed

- add the missing `make asan` rule (the script existed but the target did not)
  and include `build-asan` in `make clean`.

## [0.135.0] — 2026-12-07

### Added

- `scripts/asan.sh`/`make asan`: ASAN+UBSAN build of the shim and full-suite run;
- local sanitizer coverage passes 1740/1740 (leak detection disabled because
  LuaJIT owns the Lua heap); signing remains blocked by the absence of a secret
  key.

## [0.134.0] — 2026-12-07

### Added

- `scripts/checksums.sh` generates and optionally uploads `SHA256SUMS` for a
  release; the checklist now requires the checksum asset.

## [0.133.0] — 2026-12-07

### Added

- `docs/migration.md` (Torch7/PyTorch), `docs/release_checklist.md` executable
  by a non-author, and `docs/handoff.md`; docs tests cover their presence and
  key contents (1740 total).

## [0.132.0] — 2026-12-07

### Added

- checkpoint parser hardening: expected payload bytes, shape/count/ceiling and
  duplicate-key validation, truncation checks and garbage-fuzz tests;
- allocation stress test;
- C header installed by `cmake --install` under `include/luatorch`;
- phase 6 executable scope documented; prebuilt binaries/sanitizer matrix and
  signing remain blocked by the environment;
- 1739 tests, 0 failures.

## [0.131.0] — 2026-12-07

### Added

- CPU phase-5 closure: `Tensor:cpu()`/`cuda()`/`is_cpu()`,
  `torch.cpu.memory_summary()` (RSS vs tensor bytes/overhead),
  `empty_cache()` and `synchronize()`; CUDA remains explicitly unavailable and
  documented as blocked by the CPU-only build/hardware;
- 1735 tests, 0 failures.

## [0.130.0] — 2026-12-07

### Added

- fusion accepts callable modules (`torch.fuse(model)`);
- `fuse.train(fn, {differentiable=true})` opts into the eager graph for
  higher-order gradients, while the default remains a fused first-order bridge;
- phase 4 closure documented with explicit limits (BLAS/conv kernels not fused,
  no explicit SIMD intrinsics/parallel compilation/arbitrary-code tracing);
- second-order and callable-module tests (1733 total).

## [0.129.0] — 2026-12-07

### Changed

- native checkpoint format is version 2; the loader accepts v1 files and
  rejects unknown future versions, with compatibility tests (1731 total).

## [0.128.1] — 2026-12-07

### Fixed

- PTY test no longer waits for a prompt that may already have been consumed;
  it drains pending REPL output before typing (fixes the clang CI startup race).

## [0.128.0] — 2026-12-07

### Added

- `build_info` now includes MKL, MKLDNN, OpenMP versions and C++ flags, with
  tests (1730 total).

## [0.127.0] — 2026-12-07

### Added

- native ABI version (`lt_abi_version`) and `torch.check_abi()` Lua/shim
  mismatch check, with a negative test (1729 total).

## [0.126.0] — 2026-12-07

### Added

- `scripts/bench_memory_training.lua`: 100-step Adam/MLP memory audit showing
  ~35.9 MB pending wrapper garbage pre-GC versus ~0.80 MB / 23 tensors after
  collection (no leak).

## [0.125.0] — 2026-12-07

### Added

- `scripts/bench_memory.lua` with documented live/peak/tensor-count results for
  MLP/CNN/Transformer forwards and a 64 MB allocation/free cycle.

## [0.124.0] — 2026-12-07

### Added

- live tensor count in `memory_stats`, plus `set_gc_threshold_mb` /
  `get_gc_threshold_mb` controls and tests (1728 total).

## [0.123.0] — 2026-12-07

### Added

- exact live-tensor memory accounting: `torch.memory_allocated`,
  `max_memory_allocated`, `memory_stats` and `reset_peak_memory_stats`, with
  free/peak tests (1727 total).

## [0.122.0] — 2026-12-07

### Added

- `scripts/bench_fusion_scaling.lua` and documented scaling results: elementwise
  fusion 1.4–4.3x, linear epilogue 0.71–0.97x below batch 512 and 1.33x at 2048.

## [0.121.0] — 2026-12-07

### Added

- fusion fallback audit: diagnostics now record unsupported argument types,
  non-broadcastable shapes, dtype mismatches and trace/generator failures, with
  regression tests (1726 total).

## [0.120.0] — 2026-12-07

### Added

- `optim.RAdam` (rectified Adam) with per-group options/state and tests
  (1724 total).

## [0.119.0] — 2026-12-07

### Added

- `torch.distributions.Independent` for summing trailing batch dimensions in
  log_prob/entropy, with tests (1723 total).

## [0.118.0] — 2026-12-07

### Added

- Kaiser, Tukey and Nuttall signal windows, with symmetric/periodic tests
  (1722 total).

## [0.117.0] — 2026-12-07

### Added

- `torch.signal.griffin_lim` iterative magnitude-to-waveform reconstruction
  with configurable iterations/momentum; shape/energy/validation tests
  (1721 total).

## [0.116.0] — 2026-12-07

### Added

- `torch.version_info`, `torch.abi_version`/`get_abi_version` and
  `torch.build_info` version/ABI metadata with tests (1720 total).

## [0.115.0] — 2026-12-07

### Added

- `torch.inference_mode(fn)` and `torch.enable_grad(fn)` contexts with state
  restoration; nested-context tests (1719 total).

## [0.114.0] — 2026-12-07

### Added

- `optim.LBFGS` with two-loop recursion, backtracking line search, configurable
  history/tolerances and a closure-based `step`; quadratic convergence test
  (1718 total).

## [0.113.0] — 2026-12-07

### Added

- `torch.metrics.roc_auc` and `average_precision` for binary scores, including
  tied-score handling and validation (1717 total).

## [0.112.0] — 2026-12-07

### Added

- `torch.distributions.kl_divergence` for Normal/Bernoulli/Categorical with
  tests (1715 total).

## [0.111.0] — 2026-12-07

### Added

- `torch.metrics.mean_iou` over the confusion matrix, with perfect/bad tests
  (1714 total).

## [0.110.0] — 2026-12-07

### Added

- distribution `entropy` for Normal/Bernoulli/Uniform/Categorical, `Normal:cdf`
  and `Normal:rsample`; entropy/cdf tests (1713 total).

## [0.109.0] — 2026-12-07

### Added

- `torch.distributions` with Normal, Bernoulli, Uniform and Categorical
  `sample`/`log_prob` over tensors; tests preserve the original random-distribution
  suite and add normal/Bernoulli/Uniform/Categorical coverage (1712 total).

## [0.108.0] — 2026-12-07

### Added

- `optim.lr_scheduler.PolynomialLR` with configurable total iterations/power
  and tests (1710 total).

## [0.107.0] — 2026-12-07

### Added

- `optim.ASGD` (averaged SGD with lambda/alpha/t0 decay, weight decay, state
  dict) and tests (1709 total).

## [0.106.0] — 2026-12-07

### Added

- `torch.signal.resample` via half-spectrum truncation/zero-padding with
  amplitude preservation, for 1-D/2-D real signals (1707 total).

## [0.105.0] — 2026-12-07

### Added

- `scripts/bench_models.lua`: MLP/CNN/Transformer-layer forwards and eager vs
  fused linear+ReLU epilogue, with documented results (diagnostic, no CI gate).

## [0.104.0] — 2026-12-07

### Added

- `torch.cpu.memory_info()` and `memory_usage()` (Linux `/proc` RSS/virtual/data
  diagnostics) with test (1705 total).

## [0.103.0] — 2026-12-07

### Added

- `optim.lr_scheduler.OneCycleLR` with warmup/anneal phases, cosine/linear
  strategies and configurable div/final-div factors;
- OneCycleLR tests (1704 total).

## [0.102.0] — 2026-12-07

### Added

- `torch.signal.spectrogram` (power/magnitude/complex), mel filter banks,
  `mel_spectrogram` and `amplitude_to_db`/`power_to_db`;
- spectrogram/mel/DB tests (1703 total).

## [0.101.0] — 2026-12-07

### Added

- `torch.stft`/`torch.istft` for 1-D and batched real signals, with windows,
  centering, reflect/constant padding, overlap-add reconstruction and optional
  output length;
- round-trip sine and batched tests (1700 total).

## [0.100.0] — 2026-12-07

### Added

- `torch.fft.rfftn`/`irfftn` half-spectrum transforms for real N-D inputs,
  with correct Hermitian reconstruction (partial inverse over the other
  dimensions first) and optional output sizes;
- `irfft2` now uses the same reconstruction path; round-trip tests cover 2-D/3-D
  and odd sizes (1697 total).

## [0.99.0] — 2026-12-07

### Added

- `torch.backends` build flags: MKL/MKLDNN/OpenMP availability and CUDA/cuDNN
  absent, with device tests (1695 total).

## [0.98.0] — 2026-12-07

### Added

- `torch.fft.rfft2`/`irfft2` half-spectrum transforms for real 2-D inputs,
  including Hermitian reconstruction and optional output sizes;
- round-trip and validation tests (1694 total).

## [0.97.0] — 2026-12-07

### Added

- `torch.fft.fftshift`/`ifftshift` for 1-based dimensions, complex tensors and
  even/odd lengths, with round-trip tests (1692 total).

## [0.96.0] — 2026-12-07

### Added

- `torch.signal.windows`: hann, hamming, blackman, bartlett, cosine and
  gaussian windows (periodic or symmetric) with tests (1690 total).

## [0.95.0] — 2026-12-07

### Added

- CPU-only device semantics: structural `torch.device` objects (`cpu`,
  `cpu:0`, `cuda`), `Tensor:to(device)`/constructor validation,
  `set_default_device`/`get_default_device`;
- `torch.cuda` availability/count diagnostics with clear errors;
- device tests (1688 total).

## [0.94.0] — 2026-12-07

### Added

- multidimensional FFT: `fft2`/`ifft2` (last two dimensions or a 1-based dim
  table) and `fftn`/`ifftn` (all or selected dimensions), with optional sizes;
- real-to-complex `fft2`/`fftn` and complex round-trip tests (1686 total).

## [0.93.0] — 2026-12-07

### Added

- `torch.linalg.matrix_rank` (SVD/hermitian tolerance) and `cond` for the
  2-norm/Frobenius entry points, with rank/condition tests (1683 total).

## [0.92.0] — 2026-12-07

### Changed

- `torch.autograd.functional.jvp` now uses exact forward-mode dual tensors and
  only falls back to central differences when an operation lacks dual support;
- exact sin/product jvp test (1682 total).

## [0.91.0] — 2026-12-07

### Added

- `torch.get_cpu_capability()` and `torch.show_config()` diagnostics;
- test coverage for capability/build strings (1681 total).

## [0.90.0] — 2026-12-07

### Added

- CPU performance controls: `set_num_interop_threads`/`get_num_interop_threads`,
  `parallel_info()` and `set_flush_denormal`;
- tests for thread counts, diagnostics and the denormal toggle (1680 total).

## [0.89.0] — 2026-12-07

### Added

- `torch.fuse.linear(activation, opts?)` and `torch.fuse.conv2d(activation,
  opts?)` compile bias+activation epilogues into one fused kernel while the
  matrix multiply/convolution stays on ATen;
- eager-parity tests for linear (with/without bias) and conv2d epilogues
  (1678 total).

## [0.88.0] — 2026-12-07

### Added

- multi-output fusion now also compiles the broadcast/strided path: the slow
  kernel allocates one contiguous block per output and returns views; eager
  fallback remains for unsupported expressions;
- broadcast multi-output test (1676 total).

## [0.87.0] — 2026-12-07

### Added

- fused multi-output: functions returning several tensor expressions compile to
  one kernel writing all outputs in a single pass (C and Lua backends); eager
  fallback preserves every return value;
- tests for cached multi-output kernels, Lua backend and fallback (1675 total).

## [0.86.0] — 2026-12-07

### Added

- AOT fusion cache keys now include an ABI identity (schema, LuaJIT version,
  OS/arch/word size/endianness) exposed as `fusec.cache_abi`;
  `LUATORCH_CACHE_TAG` adds a caller tag;
- cache-identity test (1672 total).

## [0.85.0] — 2026-12-07

### Added

- extended `torch.linalg` namespace: `inv_ex`, `tensorinv`, `tensorsolve`,
  `cholesky_inverse`, `cholesky_ex`, `eigh`, `eigvalsh`,
  `householder_product`, `solve_triangular`, `solve_ex`, LU factor/solve/unpack,
  `matrix_power`, LDL factor/solve (guarded wrappers);
- tests for eigh, LU solve, matrix_power and tensorinv (1671 total).

## [0.84.0] — 2026-12-07

### Added

- `torch.linalg` namespace coverage: svd/svdvals, qr, cholesky, solve, det,
  slogdet, norm aliases, lstsq, pinv and inv as guarded wrappers over the
  existing Tensor methods (specialised implementations are not overwritten);
- namespace tests for decompositions, solves, determinants and pseudo-inverse
  (1670 total).

## [0.83.0] — 2026-12-07

### Added

- `nn.EmbeddingBag` with sum/mean/max modes, 2-D bags, 1-D inputs with 1-based
  offsets, `include_last_offset`, padding exclusion and per-sample weights;
- tests for reductions, padding/offsets and validation (1668 total).

## [0.82.0] — 2026-12-07

### Added

- `data.ConcatDataset` concatenates datasets in order and composes with
  DataLoader/Subset/samplers/transforms;
- tests for index mapping, DataLoader batches and validation (1665 total).

## [0.81.0] — 2026-12-07

### Added

- fused `maximum`, `minimum` and `hypot` binary operations, with eager parity
  tests (1662 total).

## [0.80.0] — 2026-12-07

### Added

- `fused:diagnostics()` exposes the last trace/compiler error, the latest eager
  fallback reason and the trace cache; `fused:into` is covered by a test;
- `scripts/bench_fusion.lua` compares eager/fused chains (best of five,
  diagnostic only) — measured 11x on `mul_add_relu` and 1.46x on a trig chain
  at 200k elements on this CPU;
- 1661 tests, 0 failures.

## [0.79.0] — 2026-12-07

### Added

- fusion compiler breadth: unary `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
  `sinh`, `cosh`, `floor`, `ceil`, `round`, `log1p`, `expm1`, `erf`, `sign`,
  `square` and `rsqrt` are traced and emitted in fused kernels;
- mixed transcendental expressions are covered against eager results
  (1659 total).

## [0.78.0] — 2026-12-07

### Added

- `torch.metrics`: top-k accuracy, confusion matrices and
  precision/recall/F1 with macro/micro/weighted/none averages;
- tests for top-k, confusion layout, averages and validation (1657 total).

## [0.77.0] — 2026-12-07

### Added

- `Module:apply(fn)` with child-before-parent traversal;
- `nn.utils.parameters_to_vector` and `vector_to_parameters` for flat-vector
  optimization, preserving parameter identity/dtype and validating sizes;
- tests for traversal order and round-trip (1653 total).

## [0.76.0] — 2026-12-07

### Added

- `optim.Rprop` with sign-based step-size adaptation, per-group etas and
  step-size bounds, state-dict reload and tests (1651 total).

## [0.75.0] — 2026-12-07

### Added

- `optim.Adamax` and `optim.Adadelta` with the PyTorch update formulas,
  per-group options, weight decay and state-dict support;
- `tests/test_adamax_adadelta.lua` covers updates, accumulators, groups and
  state reload (1648 tests total).

## [0.74.0] — 2026-12-07

### Added

- `nn.RNNCell`, `nn.LSTMCell` and `nn.GRUCell` single-step recurrent cells
  with PyTorch parameter names, optional bias/nonlinearity, state tables and
  unbatched inputs;
- tests for shapes, state evolution, bias=false, gradients and validation
  (1645 total).

## [0.73.0] — 2026-12-07

### Added

- `Module:save_pytorch(path)` / `Module:load_pytorch(path)` write and read a
  state dict as a torch serialization archive (PyTorch-loadable `.pt` keys),
  distinct from the native `nn.save` format;
- tests cover round-trip, zip magic and missing keys (1641 total).

## [0.72.0] — 2026-12-07

### Added

- `data.MapDataset` applies a callable transform per sample, including
  multiple return values;
- `data.Compose` chains transforms left-to-right;
- DataLoader collates transformed samples, with tests for per-sample mapping,
  composition and multi-output transforms (1639 total).

## [0.71.0] — 2026-12-07

### Added

- seeded `DataLoader` epoch checkpoints: `state_dict`, `load_state_dict` and
  `set_epoch` rebuild the private PRNG from the seed and replay the saved
  number of shuffles;
- epoch-boundary resume tests for deterministic order, `set_epoch` and
  validation (1635 tests total).

## [0.70.0] — 2026-12-07

### Added

- `F.fold` and `nn.Fold` expose ATen `col2im`, the inverse of `Unfold`;
  non-overlapping folds round-trip exactly and overlapping blocks sum;
- validation for block counts, channel divisibility and output sizes;
- `tests/test_fold.lua` covers round-trip, overlap sums and validation
  (1632 tests total).

## [0.69.0] — 2026-12-07

### Added

- `torch.amp.GradScaler` implements loss scaling, `unscale_`, finite-gradient
  detection, optimizer step skipping, growth/backoff, `get_scale`/`set_scale`
  and `enabled = false`;
- `tests/test_amp.lua` covers normal steps, non-finite skipping and growth
  (1629 tests total).

## [0.68.0] — 2026-12-07

### Added

- module serialization now handles complex64/complex128 tensors; `torch.save`/
  `torch.load` already round-trip complex ATen tensors;
- tests cover complex tensor archives and complex module buffers (1625 total).

## [0.67.0] — 2026-12-07

### Added

- true forward-mode AD: `torch.autograd.forward_ad.make_dual(primal, tangent)`
  and `unpack_dual` expose ATen dual tensors; ordinary ops propagate the
  tangent;
- elementwise, trigonometric and matmul tangent propagation are covered, plus
  validation (1623 tests total).

## [0.66.0] — 2026-12-07

### Added

- `torch.fft.fft`/`ifft` accept complex tensors and return complex tensors;
  `torch.fft.irfft` accepts a complex half-spectrum and returns real values;
- `rfft` explicitly rejects complex input; the real pair bridge remains for
  real tensors;
- complex FFT round-trip coverage (1620 tests total).

## [0.65.0] — 2026-12-07

### Added

- complex tensors now print real/imaginary values (`1 + 3i`) instead of a
  shape-only summary, with empty/large-tensor fallbacks;
- complex autograd through the real and imaginary parts is covered for a real
  loss (`abs():sum()`);
- tests for formatting and complex-part gradients (1619 total).

## [0.64.0] — 2026-12-07

### Added

- complex scalar access: `get` returns `{real, imag}`, `set` accepts a pair (or
  a real number), and `totable` returns nested pairs;
- complex dtype promotion: complex64/complex128, with float64 upgrading
  complex64 to complex128 and integer operands keeping complex64;
- tests for access, `totable`, promotion and `result_type` (1617 total).

### Known limits

- complex value formatting remains a compact summary and complex autograd is
  not implemented yet.

## [0.63.0] — 2026-12-07

### Added

- experimental complex64/complex128 dtypes: `torch.complex(real, imag)`,
  `is_complex`, `real`/`imag`, `conj`, `adjoint`, `view_as_real`, `abs`, and
  ATen-backed complex arithmetic/matmul;
- dtype names/ids/type names and C shim entries for the complex scalar types;
- `tests/test_complex.lua` covers construction, projections, arithmetic,
  adjoint and validation (1615 tests total).

### Known limits

- complex scalar `get`/`set`/`totable`, promotion, formatting of values and
  complex autograd are not implemented yet; use `real`/`imag`/`view_as_real`.

## [0.62.0] — 2026-12-07

### Fixed

- `var`/`std` over an empty dimension now return NaN instead of `-0`,
  matching ATen; this covers full reductions, single-dim and multi-dim forms,
  `var_mean`/`std_mean` and `nanvar`/`nanstd`;
- empty reductions/boolean identities and structural operations are covered by
  `tests/test_empty_nan.lua` (1612 tests total).

## [0.61.0] — 2026-12-07

### Added

- `torch.linalg.eig` and `torch.linalg.eigvals` for real square matrices,
  returning eigenvalues/eigenvectors with a final `{real, imag}` dimension via
  ATen's complex eigensolver;
- validation for square/floating inputs and shape checks;
- `tests/test_eig.lua` covers diagonal/rotation eigenvalues, eigenvector
  reconstruction and validation (1609 tests total).

## [0.60.0] — 2026-12-07

### Added

- `torch.fft.rfft`/`fft`/`ifft`/`irfft` expose ATen's complex FFT through a
  real tensor with a final `{real, imag}` dimension; `n`, `dim` and `norm`
  follow PyTorch;
- `torch.fft.fftfreq` and `torch.fft.rfftfreq` build frequency grids;
- `tests/test_fft.lua` covers known DFT values, round-trips, frequencies,
  validation and autograd through the real view (1605 tests total).

### Changed

- `docs/api.md` documents the real FFT bridge; a full complex dtype remains
  future work.

## [0.59.0] — 2026-12-07

### Added

- `nn.utils.spectral_norm`/`remove_spectral_norm`/`is_spectral_norm` implement
  power-iteration spectral normalisation with `weight_orig` and
  `weight_u`/`weight_v` buffers (`dim = 0`);
- `tests/test_spectral_norm.lua` covers the normalised singular value,
  gradients, state-dict round-trip, removal and validation.

## [0.58.0] — 2026-12-07

### Added

- `nn.utils.weight_norm` replaces a module's weight with `weight_g`/`weight_v`
  and recomputes the normalised weight through a forward pre-hook;
  `nn.utils.remove_weight_norm` restores a plain parameter, `dim = 0` is
  supported, and state dicts use `weight_g`/`weight_v`;
- `tests/test_weight_norm.lua` covers the reparameterisation, gradients,
  state-dict round-trip, removal and validation (1596 tests total).

### Changed

- `docs/nn.md` documents weight normalisation and drops the old limitation.

## [0.57.0] — 2026-12-07

### Added

- `F.multi_margin_loss`, `F.multilabel_margin_loss`,
  `F.gaussian_nll_loss`, `F.triplet_margin_with_distance_loss`, and
  `F.unfold` add the remaining functional losses and sliding-window
  extraction, with top-level aliases for the losses;
- `nn.MultiMarginLoss`, `nn.MultiLabelMarginLoss`, `nn.GaussianNLLLoss`,
  `nn.TripletMarginWithDistanceLoss`, and `nn.Unfold` expose those functions
  as modules;
- `torch.stride`, `torch.storage_offset`, `torch.retain_grad`,
  `torch.register_hook`, and `torch.requires_grad_` add layout and autograd
  aliases.

### Tests

- `tests/test_losses_unfold.lua` covers multi-margin, multilabel-margin,
  Gaussian NLL, distance-based triplet loss, unfold values, gradients, and
  validation;
- `tests/test_loss_modules_extra.lua` covers the corresponding modules,
  distance callbacks, Unfold blocks, gradients, and validation;
- `tests/test_layout_autograd_aliases.lua` covers stride/offset, retain_grad,
  hooks, requires_grad_, dtypes, and validation;
- full suite: 1592 tests, 0 failures; the attention regression covers 3-D
  float/boolean masks with `add_bias_kv`/`add_zero_attn`.

### Fixed

- `MultiheadAttention` padding of a 3-D `attn_mask` now preserves the mask's
  leading `N*H` dimension; combining per-head float/boolean masks with
  `add_bias_kv` or `add_zero_attn` no longer fails in `torch.cat`;
- regression coverage exercises both mask dtypes with both extra-key modes
  (1592 tests total).

## [0.56.0] — 2026-12-06

### Added

- `nn.TransformerEncoderLayer`, `nn.TransformerEncoder`,
  `nn.TransformerDecoderLayer`, `nn.TransformerDecoder`, and `nn.Transformer`
  add PyTorch-shaped Transformer building blocks with pre-norm and post-norm
  residual ordering, `batch_first`, boolean or additive attention masks, key
  padding masks, and `nn.Transformer.generate_square_subsequent_mask`;
- `torch.pad` and `nn.functional.pad` expose ATen padding with `constant`,
  `reflect`, `replicate`, and `circular` modes; the constant padding modules
  now delegate to `F.pad`;
- `nn.functional.interpolate`, `torch.interpolate`, and `nn.Upsample` add
  nearest, linear, bilinear, bicubic, and trilinear upsampling with PyTorch's
  size/scale_factor, align_corners, and recompute_scale_factor semantics;
- `Tensor:unfold` and `torch.unfold` build sliding-window views, while
  `Tensor:as_strided` / `torch.as_strided` expose raw strided views with
  explicit sizes, strides, and storage offsets; `Tensor:stride` and
  `Tensor:storage_offset` report that layout metadata;
- `Tensor:register_hook` attaches removable backward hooks that can replace the
  incoming gradient, and `Tensor:retain_grad` populates `.grad` on non-leaf
  tensors;
- `nn.Module` gains `register_forward_pre_hook`, `register_forward_hook`, and
  `register_full_backward_hook`, each returning a removable handle;
- `nn.functional.scaled_dot_product_attention` and `nn.MultiheadAttention` add
  PyTorch-compatible attention with boolean or additive masks, causal masking,
  key padding masks, `batch_first`, and optional bias/zero attention columns;
- `torch.exp_`, `torch.log_`, `torch.cos_`, `torch.sin_`, and `torch.tan_`
  add in-place transcendental aliases;
- `torch.acos_`, `torch.asin_`, `torch.atan_`, `torch.sinh_`, and
  `torch.cosh_` add in-place inverse/hyperbolic aliases;
- `torch.floor_`, `torch.ceil_`, `torch.round_`, `torch.trunc_`, and
  `torch.frac_` add in-place rounding aliases;
- `torch.erf_`, `torch.erfc_`, `torch.erfinv_`, `torch.log2_`, and
  `torch.log10_` add in-place error-function and logarithm aliases;
- `torch.expm1_`, `torch.log1p_`, `torch.sinc_`, `torch.rsqrt_`, and
  `torch.sign_` add in-place remaining unary aliases;
- `torch.softplus_`, `torch.silu_`, `torch.gelu_`, `torch.elu_`, and
  `torch.mish_` add in-place activation aliases;
- `torch.relu6_`, `torch.hardsigmoid_`, `torch.hardswish_`,
  `torch.softsign_`, and `torch.selu_` add the remaining in-place
  activation aliases;
- `torch.clamp_`, `torch.clamp_min_`, `torch.clamp_max_`, `torch.nextafter`,
  and `torch.nan_to_num_` add in-place clamping and numeric edge helpers;
- `torch.addcmul_`, `torch.addcdiv_`, `torch.lerp_`, `torch.copy_`, and
  `torch.fill_diagonal_` add in-place update/copy aliases;
- `index_put` and `index_put_` accept a single boolean mask index, broadcast
  integer index tensors of any rank against each other, and take number or
  0-d/1-element Tensor values;
- `t[mask] = value` assigns numbers or Tensors to the `true` elements of a
  boolean mask in place;
- `masked_fill` and `masked_fill_` accept tensor values, and
  `masked_scatter_` adds the in-place scatter;
- `torch.utils.data.Subset` and `torch.utils.data.random_split` expose 1-based
  index views of a dataset, with an optional seed for the split;
- `SequentialSampler`, `RandomSampler`, `SubsetRandomSampler`,
  `WeightedRandomSampler` and `BatchSampler` supply sampling orders;
- `DataLoader` accepts `sampler`, `batch_sampler` and `collate_fn` options and
  rejects conflicting combinations;
- `BatchSampler:num_batches()` reports the batches per epoch, and
  `DataLoader:num_batches()` uses it when a `batch_sampler` is configured;
- `nn.GRU` adds a multi-layer, optionally bidirectional gated recurrent unit
  with PyTorch parameter names;
- `nn.PReLU` adds a learned-slope rectifier and `nn.GLU` a gated linear unit;
- `nn.RMSNorm` normalizes the trailing `normalized_shape` dimensions by their
  root mean square;
- `nn.InstanceNorm1d` and `nn.InstanceNorm3d` join `InstanceNorm2d`, which
  now also accepts unbatched CHW input;
- `nn.ParameterList` and `nn.ParameterDict` register bare tensors as
  parameters;
- `nn.init` gains `trunc_normal_`, `dirac_`, `sparse_` and `eye_`;
- `Embedding` accepts `padding_idx`, which zeroes the padding row and keeps its
  gradient at zero;
- `Module:requires_grad_` flips `requires_grad` on every parameter;
- every optimizer has `state_dict()`/`load_state_dict`, with PyTorch-shaped
  `state` and `param_groups` entries keyed by 1-based parameter positions, and
  strict validation of group and parameter counts;
- every learning-rate scheduler has `state_dict()`/`load_state_dict`, which
  restore `last_epoch`, counters and the current rates and reject a dict from
  another scheduler class. Model, optimizer and scheduler dicts together
  resume training bit-exactly;
- `torch.fuse` inference kernels broadcast tensor inputs with PyTorch's
  right-aligned rules. Generated kernels bake the output shape and per-input
  strides into the loop, and broadcast kernels are cached per shape pattern;
  `torch.fuse.train` and `torch.fuse.reduce` keep the eager fallback for
  differing shapes.
- `torch.fuse.reduce` accepts `{ dim = d, keepdim = b }` to reduce one
  trailing dimension instead of the whole tensor, with negative dimensions and
  per-layout kernel caching; non-trailing dims, non-contiguous inputs, empty
  spans, and dim reductions with gradients fall back to eager.
- PyTorch parity: `Tensor:repeat` (spelled `t["repeat"]`/`t:repeat_` because
  `repeat` is a Lua keyword) right-pads sizes where `tile` left-pads, and
  `take_along_dim` without a dimension flattens the input first;
- PyTorch parity aliases: `broadcast_to`, `expand_as`, `view_as`, `clip`/
  `clip_`, `divide`/`true_divide`, `absolute`/`absolute_`, `tolist`, `msort`,
  `hsplit`/`vsplit`/`dsplit`, `torch.concatenate`, `torch.as_tensor`, and
  `new_zeros`/`new_ones`/`new_empty`/`new_full` constructors on a tensor;
- in-place `fmod_`, `mod_`, `remainder_`, `logical_and_`, `logical_or` and
  `logical_xor_`;
- `torch.where` accepts scalar branches and the one-argument
  `torch.where(cond)` form, and `Tensor:where(cond, other)` adds the method
  form;
- `torch.dist(a, b, p?)` and `torch.one_hot(t, num_classes?)`, whose labels
  are 1-based;
- `Tensor:squeeze_` and `Tensor:unsqueeze_` mutate in place;
- `clamp`, `clamp_min`, `clamp_max` and their in-place variants accept
  broadcastable Tensor bounds, mixed freely with scalar bounds;
- `Tensor:scatter_` and `torch.scatter_` write a source tensor or a scalar
  into the positions named by a 1-based index tensor, in place;
- `sum`, `mean`, `prod`, `max`, `min`, `var`, `std`, `var_mean`, and
  `std_mean` accept a table of dimensions and reduce them simultaneously;
- `torch.seed`, `torch.get_rng_state`, and `torch.set_rng_state` seed the
  default generator and save or restore its state.

### Fixed

- `nn.MultiheadAttention` applies `attn_mask` and `key_padding_mask` together
  instead of documenting them as mutually exclusive: a boolean `attn_mask`
  and a boolean `key_padding_mask` are combined with a logical OR, while an
  additive `attn_mask` is added to the logits and the masked positions are
  zeroed before the softmax; the `attn_mask` shape check also compared the
  `(L, S)` dimensions backwards and rejected valid rectangular 2-D masks when
  `L ~= S`;
- instance normalization computes its mean and variance over the spatial
  dimensions only; the 2-D implementation previously reduced across the batch
  as well, so per-sample statistics leaked between samples;
- `Tensor:var(dim)` honours `keepdim`: it previously always dropped the
  reduced dimension, so `var(dim, true)` returned a squeezed result;
- `Tensor:flatten` lays the merged range out explicitly, so flattening a range
  that starts after the first dimension merges every dimension and keeps the
  trailing ones;
- `README.md` and `docs/nn.md` no longer call the recurrent layers
  single-layer and unidirectional, which was wrong: `num_layers` and
  `bidirectional` were already supported;
- `docs/nn.md` documents `padding_idx`, which was listed as unsupported;
- The `index_put` docstring in `lua/torch/tensor.lua` now describes ATen's
  broadcasting rules instead of the old equal-length 1-D index restriction;
- CI checks out `luaplotlib` and points `scripts/repl.sh` at it through
  `LUAPLOTLIB_ROOT`, so the PTY figure coverage exercises the real library
  instead of failing when the optional dependency is not installed;
- a seeded `DataLoader` no longer reuses the same shuffle every epoch: orders
  now advance per epoch and the whole sequence replays from the seed;
- samplers passed to `DataLoader`/`BatchSampler` as objects lost `self`, so
  their `sample()` methods received the wrong argument;
- backward hooks no longer abort the process with `PANIC: ... (bad callback)`:
  the native backward and `autograd.grad` calls are marked `jit.off`, because
  LuaJIT cannot enter an FFI callback from JIT-compiled code;
- in-place shim functions return their input handle instead of a fresh one the
  Lua wrapper discards, so `scatter_add_`, `index_add_`, `index_copy_`,
  `index_fill_`, `put_`, `masked_fill_` and the `masked_fill_` tensor variant
  no longer leak a tensor handle and an `at::Tensor` copy on every call;
- the same handle fix covers the dimension-changing in-place calls
  `squeeze_`, `squeeze_()` with no dimension, and `unsqueeze_`, which leaked on
  every call whose result was not stored;
- `nextafter_` against a tensor or a scalar keeps the out-of-place allocation
  only on its non-in-place path, so repeated in-place calls no longer leak.

### Changed

- `Optimizer:zero_grad` clears every parameter gradient with one native call
  instead of one FFI round-trip per parameter, and still skips parameters that
  have no gradient (including parameters in several groups);
- fused inference calls with equal-shaped tensor arguments now cache the
  kernel, shape buffers, and FFI pointer/scalar arrays on the fused object, so
  repeated calls only allocate the output tensor; signature changes, dtype
  changes, and broadcast layouts still use the general path;
- `nn.Linear` keeps its transposed weight view while the parameter object and
  autograd mode are unchanged, avoiding a transpose op and a wrapper
  allocation per forward; `to(dtype)` and `load_state_dict` are reflected
  immediately, and the memo is dropped when the parameter object changes;
- the fused Adam, AdamW, SGD, RMSprop and Adagrad update kernels are
  specialized at compile time on their flag combinations (weight decay,
  decoupled decay, AMSGrad, momentum, Nesterov, centered), so the inner loop
  has no per-element branches;
- tensors above 20000 elements run the fused optimizer updates and gradient
  clipping kernels with OpenMP using libtorch's thread count. Adam, SGD,
  RMSprop and Adagrad results stay bit-identical to the single-threaded path
  elementwise; the gradient norm is accumulated as a parallel reduction, so
  its value and the gradients it scales may differ by a few ULPs.
- fused whole-tensor `sum`/`mean`/`logsumexp` reductions also use OpenMP above
  20000 elements, with per-thread accumulator groups combined by a reduction
  clause; trailing-dimension reductions parallelise the independent output
  rows. Thread counts therefore reassociate the sum, so results may differ in
  the last bits from a single-threaded run;
- `bench/bench.lua` and `bench/compare_moses.lua` time with monotonic
  wall-clock (`clock_gettime`) instead of `os.clock`, so the reported numbers
  include scheduler delays and CPU contention.

### Tests

- `tests/test_optim.lua` covers batched `zero_grad` across parameter groups,
  gradient-free parameters, and parameters added after the first call;
- `tests/test_fuse.lua` drives one fused instance through float32, float64, and
  a second shape to exercise kernel and shape cache invalidation;
- `tests/test_nn.lua` checks `Linear` forward values, dtype conversion,
  `load_state_dict`, a multi-step training loop, and the `no_grad` transition
  against the memoized weight transpose;
- `tests/test_inplace_exp_aliases.lua` covers in-place exponential, logarithm,
  cosine, sine, and tangent mutation, dtypes, and validation;
- `tests/test_inplace_inverse_trig.lua` covers in-place inverse trig and
  hyperbolic mutation, domain NaNs, dtypes, and validation;
- `tests/test_inplace_rounding.lua` covers in-place floor/ceil/round/trunc/
  frac mutation, bool rejection, dtypes, and validation;
- `tests/test_inplace_special.lua` covers in-place erf/erfc/erfinv/log2/log10
  mutation, domain NaNs, dtypes, and validation;
- `tests/test_inplace_more.lua` covers in-place expm1/log1p/sinc/rsqrt/sign
  mutation, dtypes, and validation;
- `tests/test_inplace_activations.lua` covers in-place softplus/silu/gelu/
  elu/mish mutation, alpha, dtypes, and validation;
- `tests/test_inplace_activations2.lua` covers relu6/hardsigmoid/hardswish/
  softsign/selu mutation, dtypes, and validation;
- `tests/test_inplace_clamp_aliases.lua` covers clamp_/clamp_min_/
  clamp_max_/nextafter/nan_to_num_, dtypes, and validation;
- `tests/test_inplace_more2.lua` covers addcmul/addcdiv/lerp/copy/
  fill_diagonal in-place updates, rectangular diagonals, and validation;
- `tests/test_index_put_mask.lua` covers boolean-mask indexing and
  assignment, broadcasting integer indices, 0-d values, tensor-valued
  masked_fill, masked_scatter_, and their validation;
- `tests/test_data_samplers.lua` covers `Subset`, `random_split`, every
  sampler, `collate_fn` with and without workers, per-epoch seeded shuffles,
  and option-conflict errors;
- `tests/test_optim_large.lua` covers 1.2M-element Adam, SGD, RMSprop and
  Adagrad steps across thread counts, clip-norm reassociation, and optimizer
  state validation;
- `tests/test_nn_quickwins.lua` covers `padding_idx`, `nn.GRU`, `nn.RMSNorm`,
  `nn.PReLU`, `nn.GLU`, the parameter containers, and the new initializers;
- `tests/test_nn_normalization_extra.lua` covers the `InstanceNorm2d` shape
  validation, including the unbatched CHW error paths;
- `tests/test_optim_state_dict.lua` covers the optimizer and scheduler state
  dicts, their validation errors, and bit-exact resume of Adam, AdamW,
  AMSGrad and SGD runs across learning-rate changes;
- `tests/test_fuse.lua` covers broadcasting across both backends, 0-dim inputs,
  `into` with a broadcast output, incompatible-shape errors, and per-layout
  kernel caching; `test_fusetrain.lua` and `test_fusereduce.lua` cover the
  eager fallback for differing shapes;
- `tests/test_fusereduce.lua` covers trailing-dimension `sum`/`mean`/
  `logsumexp` forward and `keepdim`, negative dims, per-layout kernel keys,
  non-trailing/non-contiguous/empty-span/autograd fallbacks, option
  validation, and 1-vs-4-thread agreement on a 1M-element float64 reduction.

## [0.55.2] — 2026-12-05

### Fixed

- luaplotlib figure methods return the figure itself; the REPL now suppresses
  that self-return for `fig:method(...)` calls, avoiding a dump of `_series` and
  style internals;
- typing `fig` prints a concise `<luaplotlib Figure WxH>` instead of the whole
  table;
- PTY coverage checks the plot call and the concise display (1236 tests total).

## [0.55.1] — 2026-12-05

### Fixed

- the luaplotlib REPL examples now assign `fig = plt.figure(...)` instead of a
  chunk-local `local fig`, so `fig:plot(...)` on the next prompt line works;
  docs explain that `local` is scoped to one input chunk.

## [0.55.0] — 2026-12-05

### Added

- `scripts/repl.sh` loads `luaplotlib` when available (sibling checkout or
  installed rock) and exposes it as `plt` and `luaplotlib`, so figures can be
  built and saved directly from the prompt; the load is optional and warns
  without aborting;
- the REPL banner/docs document the plotting globals.

### Changed

- luafun is no longer installed into `_G`: `scripts/repl.sh` does not call
  `luafun()` or create a global `fun`, so helpers stay behind
  `require("fun")` / the framework module surface.

## [0.54.2] — 2026-12-05

### Changed

- Ctrl-L now moves to the previous history entry (same as the up arrow); the
  screen-clear binding was removed. `?` help and docs were updated.

## [0.54.1] — 2026-12-05

### Fixed

- the REPL command surface is now exactly one function, `who()`, matching
  Torch7/trepl: it prints `== User Variables ==`, padded `[name] = type/size`
  rows and the closing `==`; `who(true)` adds `== System Variables ==`;
- removed the `%who`, `who`, `who_ls` and `%modules` aliases and the separate
  module listing;
- the REPL hides `who` itself and converts multiline results to CRLF in raw
  mode; tests updated (1235 total).

## [0.54.0] — 2026-12-05

### Added

- REPL commands `%who` / `who` / `who()` / `%who_ls` list variables defined
  since startup with compact type/value summaries, hiding the torch/luafun
  baseline;
- `%modules` / `modules` / `modules()` list loaded non-standard modules;
- `torch.repl.who`, `torch.repl.modules` and `torch.repl.run_command` are
  public; unit/PTY tests cover the commands and baseline filtering (1236 tests
  total).

### Changed

- `?` help and `docs/repl.md` document the commands; README/roadmap refreshed.

## [0.53.1] — 2026-12-05

### Changed

- the default REPL prompt is now plain `> ` (continuation remains `... `),
  matching the examples and other Lua prompts; `torch.repl.configure{prompt=...}`
  still customizes it;
- PTY tests wait for the new prompt and the configuration test asserts the
  default (1234 tests total).

## [0.53.0] — 2026-12-05

### Added

- `torch.pretty_print` is a pure-Lua adaptation of `luvit/pretty-print`
  (Apache 2.0): width-aware compact/wrapped table formatting, stable key order,
  cycle/depth/item limits, tensor `__tostring` support, 16/256-color themes,
  `dump`/`pretty`/`loadColors`/`strip` and no libuv or `_G.print` override;
- `third_party/luvit-pretty-print` carries the upstream Apache license and a
  NOTICE describing the adaptation;
- the REPL uses the module for table output with the terminal width, and
  `tests/test_pretty_print.lua` covers plain/colored output, width wrapping,
  cycles and tensors (1234 tests total).

### Changed

- `docs/repl.md` and the README document the vendored formatter and its
  compact/wrapped output; the 0.53.0 rockspec installs `torch.pretty_print`.

## [0.52.1] — 2026-12-05

### Fixed

- REPL completeness detection no longer treats a bare expression (`a`, `a.b`,
  `a[1]`) as an unfinished block because of a `<eof>` parse error; assigning a
  table and then typing `a` now prints the table instead of showing `...`;
- invalid expression statements after a semicolon (`a = {..}; a`) report a
  syntax error instead of waiting for more input;
- unit and PTY regressions cover assignment followed by a bare table lookup
  (1233 tests total).

## [0.52.0] — 2026-12-05

### Added

- the REPL pretty-prints tables automatically: contiguous integer keys render
  as arrays, other keys as sorted `key = value` maps, nested tables indent,
  cycles render `<cycle>`, depth/item limits apply, and torch tensors keep their
  native `__tostring` representation;
- table output is syntax-highlighted with ANSI styles for keys, strings,
  numbers, booleans, punctuation and tensors, with a plain non-TTY path;
- `torch.repl.pretty` is public, and `tests/test_repl.lua` covers arrays, maps,
  nesting, cycles and ANSI round-trips; the PTY golden test prints a table and
  checks keys/values (1232 tests total).

### Changed

- `docs/repl.md` and the README document automatic table output; the REPL
  status/banner and roadmap were refreshed.

## [0.51.0] — 2026-12-05

### Added

- `torch.autograd.functional.jacobian(fn, inputs, opts?)` returns exact
  per-input Jacobian matrices by differentiating each output component through
  the public backward pass;
- `torch.autograd.functional.hessian(fn, inputs, opts?)` returns the Hessian
  matrix for one input or `i, j` blocks for multiple inputs, using
  `create_graph` for the second derivative; constant/linear cases return zero
  blocks without requiring a graph;
- `torch.abs_`, `torch.neg_`, `torch.sqrt_`, `torch.relu_`, and
  `torch.sigmoid_` add in-place unary aliases;
- tests cover Jacobian/Hessian values, multi-input blocks, constant/linear zero
  derivatives, validation, and the in-place aliases (1231 tests total).

### Changed

- README, `docs/api.md` and `ROADMAP.md` document Jacobian/Hessian and the
  in-place unary aliases.

- `torch.abs_`, `torch.neg_`, `torch.sqrt_`, `torch.relu_`, and
  `torch.sigmoid_` add in-place unary aliases.

### Tests

- `tests/test_inplace_unary.lua` covers in-place absolute, negation, square
  root, ReLU, and sigmoid mutation, dtypes, and validation;

## [0.50.0] — 2026-12-05

### Added

- `torch.autograd.gradgradcheck(fn, inputs, opts?)` checks the Hessian: it
  builds the first gradient with `create_graph`, differentiates each component
  again, and compares every entry with a central difference of the
  first-gradient function; `raise=false`, `eps`, `atol` and `rtol` mirror
  `gradcheck`;
- tests cover the cubic Hessian, a mixed (off-diagonal) Hessian, validation and
  the non-raising path (1219 tests total).

### Changed

- README, `docs/api.md` and `ROADMAP.md` document the Hessian checker; the
  autograd phase now lists only hooks and true forward-mode AD as remaining.

## [0.49.0] — 2026-12-05

### Added

- `Tensor:backward(gradient?, opts?)` accepts `create_graph` and
  `retain_graph`; the C shim exposes `lt_backward_ex` for the flagged path;
- `torch.autograd.grad` now calls `torch::autograd::grad` directly, so it does
  not accumulate into `.grad`, supports `create_graph`/`retain_graph` and
  returns differentiable gradients for higher-order chains;
- `tests/test_autograd_grad.lua` covers a second-order `x^3` chain
  (`6x` from the gradient of the gradient); the gradgradcheck stub now reports
  "not implemented" instead of blaming `create_graph`.

### Changed

- README, `docs/api.md` and `ROADMAP.md` document higher-order gradients;
  1216 tests total.

## [0.48.0] — 2026-12-05

### Added

- `torch.autograd.functional.vjp(fn, inputs, v?, opts?)` returns the output and
  one vector-Jacobian product per input through the public backward pass;
- `torch.autograd.functional.jvp(fn, inputs, tangents, opts?)` returns the base
  output and a central-finite-difference directional derivative (explicitly a
  numerical approximation, not forward-mode AD);
- both validate input/tangent tensors, sizes and function results;
- `tests/test_autograd_functional.lua` covers vjp, jvp and the validation paths
  (1215 tests total).

### Changed

- README, `docs/api.md` and `ROADMAP.md` document the functional products; the
  phase-2 autograd summary now lists vjp/jvp as done.

## [0.47.0] — 2026-12-05

### Added

- `torch.autograd.grad(outputs, inputs, grad_outputs?, opts?)` runs the public
  backward pass and returns one gradient per input (`nil` for unused inputs);
  non-scalar outputs require explicit `grad_outputs`, and `create_graph`/
  `retain_graph` are rejected until higher-order support lands;
- `torch.autograd.backward(outputs, grad_outputs?)` is the thin module-level
  alias for the output method;
- `tests/test_autograd_grad.lua` covers scalar and explicit upstream gradients,
  validation, unused inputs and the unsupported options;
- `tests/test_repl_fuzz.lua` fuzzes the lexer/highlighter (400 deterministic
  samples, ANSI round-trip) plus `incomplete` and completion entry points,
  closing the 0.48 harness item.

### Changed

- README, `docs/api.md` and `ROADMAP.md` document explicit gradients and mark
  the autograd/REPL harness items; 1212 tests total.

## [0.46.0] — 2026-12-05

### Added

- `torch.autograd.gradcheck(fn, inputs, opts)` clones floating inputs, takes
  the analytic gradient through the public backward pass and compares every
  element with a central finite difference; `raise=false` returns the failure
  message, and `torch.gradcheck` is the module-level alias;
- `torch.autograd.gradgradcheck` reports that `create_graph` is not supported
  yet instead of silently succeeding;
- `tests/test_gradcheck.lua` covers single- and two-input checks, the
  `raise=false` path, non-scalar outputs, non-floating inputs, non-tensor
  inputs and the gradgradcheck limitation (1208 tests total).

### Changed

- README, `docs/api.md` and `ROADMAP.md` document the checker; the gradcheck
  item in the tensor/autograd phase is marked done.

## [0.45.0] — 2026-12-05

### Added

- the REPL width/cursor logic is grapheme-aware (combining marks, variation
  selectors and ZWJ no longer consume a cell), improving soft wrap and
  left/right/delete movement for UTF-8 text;
- `tests/repl_pty.py` is a golden PTY test covering highlighted input, results,
  bracketed paste and Ctrl-D; `scripts/test.sh` runs it on Linux after the Lua
  suite;
- `scripts/repl-startup.sh` measures best-of-three startup latency against a
  1 s budget (the current reference is ~0.7 s, dominated by libtorch load) and
  `make test-repl` exposes it;
- `tests/test_repl.lua` adds grapheme-width coverage (1205 tests total).

### Changed

- README, `docs/repl.md` and `ROADMAP.md` mark the PTY/golden harness, startup
  budget and grapheme work as shipped; fuzzed input remains the 0.48 follow-up.

## [0.44.0] — 2026-12-05

### Added

- the REPL soft-wraps long input across terminal rows using the terminal width
  (ioctl/`winsize`, fallback 80 columns), tracks the prompt row while redrawing
  and positions the cursor on the correct wrapped line;
- `tests/test_repl.lua` continues to cover the editor primitives (1204 tests).

### Changed

- README, `docs/repl.md` and `ROADMAP.md` mark soft wrapping as shipped; the
  remaining REPL work is the PTY/golden harness, grapheme-aware cursor and the
  startup latency budget.

## [0.43.0] — 2026-12-05

### Added

- the REPL supports **bracketed paste**: pasted text is inserted literally
  (single line) or evaluated as a block when it contains newlines;
- Tab completion now includes filesystem paths (`./`, `../`, absolute and `~/`
  prefixes) alongside globals, `torch.*` fields and `Tensor` methods;
- `scripts/repl.sh` accepts `--eval CODE` / `-e CODE` and `--no-banner`, with a
  non-zero exit status when the evaluated code fails;
- `tests/test_repl.lua` covers path completion (1204 tests total).

### Changed

- README, `docs/repl.md` and `ROADMAP.md` reflect the 0.43.0 prompt; the
  remaining REPL polish is soft wrapping, golden PTY tests and the startup
  latency budget.

## [0.42.0] — 2026-12-05

### Added

- Tab completion now covers `Tensor` methods after `:` as well as globals and
  `torch.*` fields;
- `_` holds the last REPL result and can be used in the next expression;
- `~/.luatorchrc` (or `LUATORCH_REPL_RC`) runs in the REPL environment before
  the banner, and `require("torch.repl").configure{...}` customizes the prompt,
  continuation prompt, history file/limit and ANSI theme;
- `?` help lists the editing, completion, startup and configuration commands;
- `tests/test_repl.lua` covers method completion, `_`, the rc loader and
  configuration (1203 tests total).

### Changed

- README, `docs/repl.md`, `ROADMAP.md` and the API version were refreshed for
  0.42.0; the shipped REPL phases (0.44/0.45, 0.46 partial) are marked.

## [0.41.0] — 2026-12-05

### Added

- `torch.repl` provides a dependency-free interactive REPL: raw-mode line
  editing, history (`~/.luatorch_history`), Tab completion of globals and
  `torch.` fields, multiline continuation, Ctrl-C/Ctrl-D, colored errors and
  **ANSI syntax highlighting** for keywords, strings/long strings, comments,
  numbers, operators, globals and `:methods`; a plain line loop is used when
  stdin is not a TTY;
- the `torch` module is callable: `require("torch")()` installs `torch`,
  `tensor` and `Tensor` globally and returns the module, matching the Torch7
  import style (`torch.install_globals()` is the explicit form);
- `scripts/repl.sh` / `make repl` preload the Torch7-style globals (`torch`,
  `tensor`, `Tensor`, luafun helpers and `fun`) and start the new prompt;
- `lua/torch/repl.lua` is included in the 0.41.0 rockspec;
- `tests/test_import_globals.lua` and `tests/test_repl.lua` cover the call,
  `tensor(...):cumsum()`, tokenizer/highlight round-trips, multiline detection,
  evaluation and completion;
- `docs/repl.md` documents the REPL and the remaining 0.42–0.49 polish;
  `ROADMAP.md` maps the path to 0.500.0 and marks the shipped ergonomics work.

### Changed

- README and `docs/torch7-compat.md` state explicitly that Torch7 is the
  ergonomics/API reference, not a runtime dependency; the build section test
  count, documentation index and API reference were refreshed for 0.41.0.

### Tests

- `scripts/test.sh`: 1201 tests, 0 failures (including the new REPL and global
  import tests).

- the `torch` module is callable: `require("torch")()` installs `torch`,
  `tensor` and `Tensor` globally and returns the module, matching the Torch7
  import style (`torch.install_globals()` is the explicit form);
- `scripts/repl.sh` / `make repl` now preload the Torch7-style globals
  (`torch`, `tensor`, `Tensor`, luafun helpers and `fun`) and print a banner;
  `tests/test_import_globals.lua` covers the call and the `tensor(...):cumsum()`
  flow;
- `docs/repl.md` specifies the th/trepl-like REPL, including syntax
  highlighting, completion, history and multiline input; `ROADMAP.md` now maps
  the path to 0.500.0.

### Changed

- README and `docs/torch7-compat.md` state explicitly that Torch7 is the
  ergonomics/API reference, not a runtime dependency; the build section test
  count and the documentation index were refreshed.

## [0.40.0] — 2026-12-05

### Added

- `Tensor:select_scatter`, `Tensor:diagonal_scatter`, and
  `Tensor:slice_scatter` return a copy with `src` written into a selected
  index, diagonal, or inclusive 1-based range, wrapping ATen's structural
  scatter ops;
- the structural scatters support negative indices and bounds, diagonal
  offsets, slice steps, empty-range clones, and autograd for both inputs;
- `torch.select_scatter`, `torch.diagonal_scatter`, and `torch.slice_scatter`
  add the module-level wrappers;
- `tests/test_scatter_structural.lua` covers values, offsets, steps, negative
  bounds, gradients, selection-shape mismatches, and validation.

## [0.39.0] — 2026-12-05

### Added

- `Tensor:index_put` and `Tensor:index_put_` write values at 1-based
  coordinates given by a table of integer index tensors, wrapping ATen's
  `index_put` for out-of-place and in-place assignment;
- `index_put` normalizes negative indices, broadcasts `values` over trailing
  dimensions, and accepts an `accumulate` flag that sums duplicate
  coordinates;
- `torch.index_put` and `torch.index_put_` add module-level wrappers, and
  `torch.index_copy_`, `torch.index_fill_`, `torch.masked_fill_`, and
  `torch.scatter_add_` add the missing in-place indexing aliases;
- `tests/test_index_put.lua` covers values, trailing-dimension broadcasting,
  negative and int32 indices, accumulation, integer dtypes, gradients, and
  validation for out-of-range, zero, non-integer, shape, and argument errors.

## [0.38.0] — 2026-12-05

### Added

- this cycle completes the remaining module-level aliases and 3-D pooling
  forms, forwarding to the existing `Tensor:` methods and ATen shims without
  new kernels or autograd paths;
- `torch.ndimension`, `torch.device`, `torch.dtype`, `torch.element_size`,
  and `torch.nbytes` add metadata aliases for tensor rank, backend, dtype,
  and storage size;
- `torch.add`, `torch.sub`, `torch.mul`, `torch.pow`, and `torch.mod` add
  module-level arithmetic aliases with scalar `alpha` support for add/sub;
- `torch.gt`, `torch.lt`, `torch.ge`, `torch.le`, and `torch.ne` add the
  short comparison aliases alongside the longer spellings;
- `torch.eq`, `torch.logical_and`, `torch.logical_or`, `torch.logical_not`,
  and `torch.logical_xor` add logical aliases;
- `F.lp_pool1d`, `F.adaptive_avg_pool3d`, `F.adaptive_max_pool3d`,
  `nn.AdaptiveAvgPool3d`, and `nn.AdaptiveMaxPool3d` add 1-D Lp pooling and
  3-D adaptive pooling;
- `F.max_pool3d`, `F.avg_pool3d`, `F.lp_pool3d`, `nn.MaxPool3d`,
  `nn.AvgPool3d`, and `nn.LPPool3d` add sliding-window 3-D pooling;
- `torch.all`, `torch.any`, `torch.argmax`, `torch.argmin`, `torch.nanmax`,
  and `torch.nanmin` add reduction aliases;
- `torch.add_`, `torch.sub_`, `torch.mul_`, `torch.div_`, and `torch.pow_`
  add in-place arithmetic aliases;
- `torch.fill_`, `torch.zero_`, `torch.normal_`, `torch.uniform_`, and
  `torch.bernoulli_` add in-place filling/random aliases.

### Tests

- `tests/test_meta_aliases2.lua` covers rank/device/dtype/element-size/nbytes
  values, method parity, and validation;
- `tests/test_arith_aliases.lua` covers add/sub/mul/pow/mod values,
  broadcasting, dtypes, gradients, and validation;
- `tests/test_compare_ops.lua` covers gt/lt/ge/le/ne values, broadcasting,
  NaN behavior, parity with longer aliases, and validation;
- `tests/test_logical_aliases.lua` covers and/or/not/xor/eq truth tables,
  numeric truthiness, broadcasting, and validation;
- `tests/test_pool3d_extra.lua` covers 1-D Lp pooling, adaptive 3-D
  average/max pooling, modules, gradients, float16, and validation;
- `tests/test_pool3d_ops.lua` covers sliding max/avg/Lp 3-D pooling,
  padding/count-include-pad, modules, gradients, and validation;
- `tests/test_reduce_aliases2.lua` covers all/any/argmax/argmin/nanmax/nanmin
  values, keepdim, bool/integer paths, and validation;
- `tests/test_inplace_aliases.lua` covers add_/sub_/mul_/div_/pow_ mutation,
  tensor operands, dtypes, and validation;
- `tests/test_inplace_fill_aliases.lua` covers fill_/zero_/normal_/uniform_/
  bernoulli_ mutation, ranges, dtypes, and validation;

## [0.37.0] — 2026-12-04

### Added

- module-level aliases now forward to the existing Tensor methods and ATen
  shims, so this cycle adds spellings without new kernels or autograd paths;
- `torch.cos`, `torch.sin`, `torch.tan`, `torch.acos`, and `torch.asin` add
  module-level trigonometric aliases;
- `torch.atan`, `torch.sinh`, `torch.cosh`, `torch.floor`, and `torch.ceil`
  add the remaining elementwise aliases;
- `torch.round`, `torch.trunc`, `torch.rsqrt`, `torch.neg`, and `torch.clamp`
  add rounding, reciprocal-root, negation, and clamping aliases;
- `torch.softmin`, `torch.logsigmoid`, `torch.threshold`, `torch.celu`, and
  `torch.hardtanh` add module-level activation aliases;
- `torch.relu6`, `torch.mish`, `torch.row_stack`, `torch.hsplit`, and
  `torch.vsplit` add activation and stacking/splitting aliases;
- `torch.mse_loss`, `torch.l1_loss`, `torch.smooth_l1_loss`,
  `torch.huber_loss`, and `torch.hinge_embedding_loss` add loss aliases;
- `torch.margin_ranking_loss`, `torch.cosine_embedding_loss`,
  `torch.triplet_margin_loss`, `torch.binary_cross_entropy`, and
  `torch.kl_div` add the remaining loss aliases;
- `torch.poisson_nll_loss`, `torch.soft_margin_loss`,
  `torch.multilabel_soft_margin_loss`, `torch.dim`, and `torch.dsplit` add
  the final loss and metadata aliases;
- `torch.greater`, `torch.less`, `torch.greater_equal`,
  `torch.less_equal`, and `torch.not_equal` add comparison aliases;
- `torch.clone`, `torch.contiguous`, `torch.detach`,
  `torch.is_contiguous`, and `torch.is_cuda` add tensor metadata aliases.

### Tests

- `tests/test_trig_aliases.lua` covers cos/sin/tan/acos/asin values,
  inverses, domain NaNs, float16/gradients, and validation;
- `tests/test_more_math_aliases.lua` covers atan/sinh/cosh/floor/ceil
  values, hyperbolic identities, float16, gradients, and validation;
- `tests/test_round_aliases.lua` covers round/trunc/rsqrt/neg/clamp values,
  one-sided clamping, float16/gradients, and validation;
- `tests/test_activation_aliases.lua` covers softmin/logsigmoid/threshold/
  celu/hardtanh values, float16/gradients, and validation;
- `tests/test_more_aliases2.lua` covers relu6/mish/row_stack/hsplit/vsplit
  values, uneven splits, dtypes/gradients, and validation;
- `tests/test_loss_aliases.lua` covers mse/l1/smooth_l1/huber/hinge losses,
  reductions, dtypes/gradients, and validation;
- `tests/test_loss_aliases2.lua` covers margin/cosine/triplet/BCE/KL losses,
  reductions, gradients, and validation;
- `tests/test_misc_aliases.lua` covers poisson/soft/multilabel losses,
  `dim`, `dsplit`, gradients, and validation;
- `tests/test_compare_aliases.lua` covers greater/less/ge/le/ne values,
  broadcasting, NaN behavior, and validation;
- `tests/test_tensor_meta_aliases.lua` covers clone independence,
  contiguous layout, detach, is_contiguous/is_cuda, and validation.

## [0.36.0] — 2026-12-03

### Added

- `torch.nextafter` / `Tensor:nextafter` (and the in-place form) move each
  float one representable step toward the other operand, promoting integer
  inputs to float32;
- `torch.index_add` / `Tensor:index_add` now call ATen instead of building a
  one-hot matrix and multiplying it, and `Tensor:index_add_` /
  `torch.index_add_` add the in-place form;
- `torch.put` / `Tensor:put` and the in-place `put_` write flat positions
  with optional accumulation, and `torch.tensor_split` divides a tensor into
  contiguous pieces by section count or by 1-based split points;
- `torch.special.airy_ai`;
- `torch.special.modified_bessel_i0/i1` and
  `scaled_modified_bessel_k0/k1`;
- `torch.special.zeta`, `gammainc`, `gammaincc` and `multigammaln` (ATen
  shims, with the multigammaln p argument validated as an integer);
- linear algebra functional wrappers `torch.inverse`, `det`, `slogdet`,
  `matrix_exp`, `svdvals`, `pinv`, `matrix_power`, `norm`, `vecdot` and
  `select`;
- functional forms for comparisons (`torch.eq/ne/lt/le/gt/ge`), logical ops,
  `maximum`/`minimum`, `clone`/`detach`, `cumsum`/`cumprod` and the
  `all`/`any`/`std`/`var` reductions;
- functional wrappers for the unary methods that only existed as `Tensor:`
  calls: `torch.neg`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`,
  `cosh`, `rsqrt`, `floor`, `ceil`, `round`, `trunc` and `sign`, each with the
  usual type check;
- `torch.exp2` / `Tensor:exp2` and the missing `torch.special` aliases
  (`gammaln`, `logsumexp`, `sinc`, `softmax`, `log_softmax`) complete the
  PyTorch namespace;
- `torch.is_same_size(a, b)`, `torch.is_floating_point(t)` and the
  `torch.pi` constant complete the common shape/dtype utilities;
- `Tensor:nan_to_num_` and `torch.nan_to_num_` add the in-place form of the
  NaN/Inf replacement (a no-op for integer tensors);
- `torch.histogram` / `Tensor:histogram` return the counts and bin edges
  computed by ATen, with optional explicit range and weights, and also accept
  a 1-D tensor of explicit bin edges (combining edges with a range fails);
- `torch.real` / `torch.imag` / `torch.adjoint` / `torch.view_as_real` (and
  the Tensor methods) project the complex API onto real tensors: real is the
  tensor, imag is zeros, adjoint transposes the last two dimensions and
  view_as_real fails explicitly;
- `torch.scatter_reduce` / `Tensor:scatter_reduce` (sum, prod, mean, amax,
  amin; `include_self` defaults to true) and `torch.index_reduce` /
  `Tensor:index_reduce` (prod, mean, amax, amin; sums point to index_add),
  plus `torch.narrow_copy` / `Tensor:narrow_copy` for a contiguous copy of a
  narrow view;
- in-place `Tensor:masked_fill_`, `Tensor:index_fill_`, `Tensor:index_copy_`
  and `Tensor:scatter_add_` (shim `lt_*_` entries) return the same tensor and
  are covered by identity, mutation, duplicate and validation tests;
- `torch.index_fill` / `Tensor:index_fill` and `torch.masked_scatter` /
  `Tensor:masked_scatter` (shim entries `lt_index_fill` and
  `lt_masked_scatter`); index_fill fills the selected slices with a scalar and
  masked_scatter consumes source values in row-major order;
- `torch.scatter_add` / `Tensor:scatter_add` and `torch.index_copy` /
  `Tensor:index_copy` (with the ATen shim entries `lt_scatter_add` and
  `lt_index_copy`); duplicate scatter indices accumulate, duplicate copy
  indices keep the last write, and both differentiate through the shim;

- `torch.combinations(input, r?, with_replacement?)` returns the r-length
  combinations of a 1-D tensor as rows in lexicographic order, preserves the
  dtype, supports replacement, and differentiates through the underlying
  index selection;

### Performance

- fused `into`/`run` no longer call `contiguous()` for inputs that are
  already contiguous (only non-contiguous ones are copied): the 16-element
  fused chain drops from ~0.90 ms to ~0.0095 ms per call and the
  1M-element chain from ~2.8 ms to ~0.97 ms (bench/luatorch_bench.lua,
  best-of-N);

- `searchsorted` (and `bucketize`) now call the ATen kernel instead of a
  Lua binary search; 100k queries run in milliseconds.

- `unique_consecutive` now calls the ATen kernel instead of building Lua
  tables and re-creating tensors; 100k elements drop from ~17 ms to ~4 ms and
  the inverse/counts come back in the same call.

- `torch.isin` now sorts the test set once and binary-searches each element
  instead of materialising `numel(elements) * numel(test)` booleans; 20k
  elements against a 20k set now run in milliseconds.

### Changed

- `torch.cartesian_prod` now uses the ATen kernel; a single 1-D input is
  returned as-is (1-D, matching PyTorch) instead of the previous `(n, 1)`
  column.

### Fixed

- `tensor_split` now calls the ATen kernel: it returns the requested number
  of sections (empty trailing chunks when `sections` exceeds the length) and
  keeps empty chunks for duplicate split points, matching PyTorch; the Lua
  version silently dropped those sections.

## [0.35.0] — 2026-12-02

### Added

- `torch.isposinf` / `Tensor:isposinf()` and `torch.isneginf` /
  `Tensor:isneginf()` return detached bool masks that split infinities by
  sign; NaN and finite values match neither, and integer/bool inputs produce
  all-false masks;
- `torch.nansum` / `Tensor:nansum(dim?, keepdim?)` sums while treating NaNs as
  missing, returns zero for an all-NaN slice, keeps infinities as ordinary
  values, and passes gradients only through non-NaN entries;
- `torch.nanprod`, `torch.nanargmax`, `torch.nanargmin`,
  `torch.nancumsum`, and `torch.nancumprod` add the remaining NaN-aware
  reductions, with Tensor methods and integer pass-through;
- `torch.nanmean` / `Tensor:nanmean(dim?, keepdim?)` averages over the
  non-NaN entries per slice, returns NaN when a slice has no valid entries,
  requires float16/float32/float64, and passes gradients only through non-NaN
  entries;
- `torch.addcmul` / `Tensor:addcmul(t1, t2, value?)` computes
  `self + value * (t1 * t2)` and `torch.addcdiv` / `Tensor:addcdiv` computes
  `self + value * (t1 / t2)`, with broadcasting, a default `value` of 1,
  bool rejection, and autograd through all operands;
- `torch.lerp` / `Tensor:lerp(end, weight)` interpolates
  `self + weight * (end - self)` for float16/float32/float64 inputs, with a
  scalar or broadcastable same-dtype weight and gradients to both endpoints
  and a tensor weight;
- `torch.amin` / `Tensor:amin(dim?, keepdim?)` and `torch.amax` /
  `Tensor:amax(...)` return values only and accept an integer, negative, or
  table of distinct dimensions; table reductions run from the highest index
  down so indices stay valid without `keepdim`;
- `torch.nanvar` / `Tensor:nanvar(dim?, unbiased?, keepdim?)` and
  `torch.nanstd` / `Tensor:nanstd(...)` extend the NaN-aware reductions to
  variance and standard deviation. The valid count excludes NaNs, `unbiased`
  defaults to true, slices with too few valid entries return NaN, only
  floating-point dtypes are accepted, and gradients pass only through non-NaN
  entries;
- `torch.var_mean`/`torch.std_mean`, `torch.remainder`, `torch.cov`, and
  `torch.corrcoef` add paired reductions, Python-style modulo, and covariance
  helpers, with Tensor methods where applicable;
- `torch.logaddexp` / `Tensor:logaddexp(other)` and `torch.logaddexp2` /
  `Tensor:logaddexp2(other)` compute `log(exp(a) + exp(b))` in base e or 2 with
  a max shift, broadcasting, shared floating dtype, and autograd;
- `torch.hypot` / `Tensor:hypot(other)` computes `sqrt(a^2 + b^2)` for
  broadcastable same-dtype floating tensors with a magnitude shift, returning
  zero for `hypot(0, 0)`, keeping infinities infinite, and carrying autograd;
- `torch.frac` / `Tensor:frac()` returns `self - trunc(self)`, the signed
  fractional part for floating dtypes and zero for integer dtypes, with
  autograd through the subtraction;
- `torch.sinc`, `torch.signbit`, `torch.ldexp`, `torch.frexp`, and
  `torch.logsumexp` add the remaining numeric helpers with Tensor methods;
- `torch.log1p`, `torch.square`, `torch.reciprocal`, `torch.negative`, and
  `torch.erfcx` add module aliases and the scaled complementary error
  function, also under `torch.special`;
- `log2` and `log10` Tensor methods (with `_` in-place variants) compute
  base-2 and base-10 logarithms through ATen, alongside `torch.log2` and
  `torch.log10`;
- `expm1` / `expm1_` compute `exp(x) - 1` with preserved precision near zero,
  alongside `torch.expm1`;
- `erf` / `erfc` (and `_` variants) compute the error and complementary error
  functions, alongside `torch.erf` and `torch.erfc`;
- `sinc` (`sinc_`) computes the normalized `sin(pi x)/(pi x)` with
  `sinc(0) = 1`, alongside `torch.sinc`;
- `torch.softplus` / `Tensor:softplus(beta?, threshold?)` computes
  `log(1 + exp(beta*x)) / beta` with a stable max shift and a linear branch
  above `threshold` (default `beta = 1`, `threshold = 20`);
- `torch.elu` / `Tensor:elu(alpha?)` computes
  `x` for `x > 0` and `alpha*(exp(x) - 1)` otherwise; `torch.selu` /
  `Tensor:selu()` applies the fixed scaled-ELU constants;
- `torch.silu` / `Tensor:silu()` computes `x * sigmoid(x)`;
- `torch.gelu` / `Tensor:gelu(approximate?)` computes the exact `erf` form by
  default and the standard tanh approximation with `approximate = "tanh"`;
- `torch.deg2rad` / `Tensor:deg2rad()` and `torch.rad2deg` /
  `Tensor:rad2deg()` convert angles by `pi/180` and `180/pi`;
- `torch.softsign` / `Tensor:softsign()` computes `x / (1 + |x|)`;
- `torch.hardsigmoid` / `Tensor:hardsigmoid()` computes
  `clamp(x + 3, 0, 6) / 6`, and `torch.hardswish` / `Tensor:hardswish()`
  computes `x * hardsigmoid(x)`;
- `erfinv` (`erfinv_`) exposes the inverse error function, `i0` the modified
  Bessel function of order zero, `lgamma` the log-gamma function, `digamma`
  the psi function, and `ndtr` the standard normal CDF, with `torch.*`
  aliases and in-place variants;
- `log_ndtr` and `ndtri` expose the log normal CDF and its inverse, and
  `i0e`, `i1`, and `i1e` expose the exponentially scaled order-zero Bessel,
  order-one Bessel, and scaled order-one Bessel functions, with `torch.*`
  aliases and in-place variants;
- `bessel_j0` exposes the ordinary Bessel function of order zero, with a
  `torch.*` alias and an in-place variant;
- `bessel_j1`, `bessel_y0`, `bessel_y1`, `modified_bessel_k0`,
  `modified_bessel_k1`, and `spherical_bessel_j0` add the remaining real
  Bessel functions, with `torch.*`/`torch.special.*` aliases and in-place
  variants;
- `torch.special.chebyshev_polynomial_t/u/v/w` and
  `torch.special.hermite_polynomial_h` add scalar-degree orthogonal
  polynomials with recurrence-based evaluation and autograd;
- `torch.laguerre_polynomial_l`, `torch.legendre_polynomial_p`, and the
  `torch.shifted_chebyshev_polynomial_t/u/v/w` family complete the scalar
  orthogonal polynomials, also under `torch.special`;
- `polygamma(order)` and `mvlgamma(order)` expose the polygamma and
  multivariate log-gamma functions with integer orders, `torch.polygamma` /
  `torch.mvlgamma` forms, and in-place variants;
- `igamma(other)` and `igammac(other)` expose the lower and upper incomplete
  gamma functions with broadcastable operands, `torch.*` aliases, and in-place
  variants;
- `torch.mode` / `Tensor:mode(dim?, keepdim?)` returns the most frequent value
  and its 1-based index along a dimension;
- `torch.nanmedian` / `Tensor:nanmedian(dim?, keepdim?)` and
  `torch.nanquantile` / `Tensor:nanquantile(q, dim?, keepdim?)` add
  NaN-ignoring median and interpolated quantile reductions, with optional
  1-based indices for the dimension form of `nanmedian`;
- `torch.special` mirrors the PyTorch special-function namespace (`erf`,
  `erfc`, `erfinv`, `i0`, `i0e`, `i1`, `i1e`, `lgamma`, `digamma`/`psi`,
  `ndtr`, `log_ndtr`, `ndtri`, `entr`, `xlogy`, `xlog1py`, `expit`, `logit`);
- `torch.nn.functional` gains `softplus`, `elu`, `selu`, `silu`, `gelu`,
  `hardsigmoid`, `hardswish`, and `softsign` wrappers, with `inplace` support
  where the underlying activation supports it;
- `torch.nn.functional` gains `hardtanh`, `celu`, `softmin`, `logsigmoid`, and
  `threshold` wrappers;
- `torch.nn` gains `Softplus`, `ELU`, `SELU`, `SiLU`, and `GELU` activation
  modules with PyTorch-compatible constructor options and `format` output;
- `torch.nn` gains `Hardsigmoid`, `Hardswish`, `Softsign`, `ReLU6`, and `Mish`
  activation modules, with in-place forms where applicable;
- `torch.nn` gains `Hardtanh`, `CELU`, `Softmin`, `LogSigmoid`, and `Threshold`
  activation modules;
- `nn.init` gains `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`,
  `kaiming_normal_`, `orthogonal_`, and `calculate_gain`, with fan
  inference for linear and convolutional shapes;
- `torch.nn` gains `Unflatten`, `PixelShuffle`, `PixelUnshuffle`,
  `ChannelShuffle`, and `ZeroPad2d` shape/layout modules;
- `torch.nn` gains `ConstantPad1d`, `ConstantPad2d`, `ReflectionPad1d`,
  `ReflectionPad2d`, and `ReplicationPad2d` padding modules;
- `torch.nn` gains `ReplicationPad1d`, `CircularPad1d`, `CircularPad2d`,
  `ConstantPad3d`, and `ReplicationPad3d` padding modules;
- `optim.lr_scheduler` gains `ConstantLR`, `LinearLR`, `MultiplicativeLR`,
  `CosineAnnealingWarmRestarts`, and `CyclicLR`;
- `torch.nn` gains `SmoothL1Loss`, `HuberLoss`, `MarginRankingLoss`,
  `CosineEmbeddingLoss`, and `TripletMarginLoss`, with mean/sum/none
  reductions and autograd through the inputs;
- `torch.nn` gains `PoissonNLLLoss`, `KLDivLoss`, `HingeEmbeddingLoss`,
  `SoftMarginLoss`, and `MultiLabelSoftMarginLoss`, with functional forms;
- `torch.nn` gains `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d`,
  `AdaptiveMaxPool2d`, and `LPPool2d` pooling modules;
- `torch.nn` gains `AdaptiveMaxPool1d`, `LPPool1d`, `Softmax2d`, and
  `Bilinear`, plus `F.mish` and `F.relu6`;
- `torch.nn.functional` gains `max_pool1d`, `avg_pool1d`,
  `adaptive_avg_pool1d`, `adaptive_max_pool2d`, and `lp_pool2d`;
- `torch.nn` gains channel-wise `Dropout1d`/`Dropout2d`/`Dropout3d` and the
  SELU-preserving `AlphaDropout`/`FeatureAlphaDropout`;
- `torch.nn` gains `BatchNorm1d`, `BatchNorm3d`, `InstanceNorm2d`,
  `LocalResponseNorm`, and `CrossMapLRN2d` normalization modules;
- `torch.cosine_similarity`, `torch.pairwise_distance`, `torch.pdist`, and
  `torch.cdist` add distance/similarity helpers, with `nn.CosineSimilarity`,
  `nn.PairwiseDistance`, and functional wrappers;
- `torch.empty_like(t, opts?)` allocates uninitialized storage with the input
  shape and dtype, with optional dtype overrides;
- `torch.logspace(start, stop, steps, base?, opts?)` generates geometric
  sequences for floating dtypes, with `base = 10` by default;
- `torch.randint(low, high, shape..., opts?)` samples integers in
  `[low, high)`, defaults to `int64`, and accepts either a shape table or
  trailing dimensions;
- `torch.hann_window`, `torch.hamming_window`, `torch.bartlett_window`,
  `torch.blackman_window`, and `torch.kaiser_window` create periodic or
  symmetric 1-D windows in floating dtypes, with `kaiser_window` defaulting to
  `beta = 12`;
- `torch.eye(n, m?, opts?)` accepts a second dimension for rectangular
  identity matrices;
- `torch.meshgrid(t1, t2, ..., indexing?)` returns expanded coordinate grids
  for same-dtype 1-D inputs, supporting `"ij"` and `"xy"` indexing;
- `torch.numel(t)` and `torch.is_nonzero(t)` add the element-count and
  single-element truthiness helpers;
- `torch.argwhere`, `torch.positive`, `torch.ravel`, `torch.swapaxes`, and
  `torch.swapdims` add shape/index aliases with Tensor methods;
- `torch.flatten`, `torch.squeeze`, `torch.unsqueeze`, `torch.transpose`, and
  `torch.narrow` add module-level dimension helpers;
- `torch.permute`, `torch.select`, `torch.t`, `torch.msort`, and `torch.isin`
  add reordering, selection, sorting, and membership helpers;
- `torch.flip`, `torch.fliplr`, `torch.flipud`, `torch.rot90`, and
  `torch.broadcast_to` add array transforms and explicit broadcasting;
- `torch.index_select`, `torch.masked_select`, `torch.masked_fill`,
  `torch.take_along_dim`, and `torch.index_add` add indexing helpers;
- `torch.median`, `torch.quantile`, `torch.div`, `torch.divide`, and
  `torch.true_divide` add reduction and division aliases;
- `torch.relu`, `torch.sigmoid`, `torch.tanh`, `torch.exp`, and `torch.log`
  add module-level elementwise aliases;
- `torch.inner`, `torch.addmv`, `torch.addbmm`, `torch.addr`, and
  `torch.bilinear` add BLAS-style contraction and affine-update helpers;
- `torch.bernoulli`, `torch.exponential`, `torch.geometric`, `torch.cauchy`,
  and `torch.log_normal` add scalar-parameter random distributions with shape
  and floating-dtype options;
- `torch.normal`, `torch.uniform`, and `torch.poisson` add the remaining
  scalar random samplers, and `torch.randint_like`/`torch.bernoulli_like`
  preserve a source tensor shape and dtype;
- `torch.promote_types(first, second)` and `torch.result_type(first, second)`
  expose dtype promotion as numeric dtype ids, covering bool/integer/float
  categories, widening, and `uint8` plus signed 8-bit promotion;
- `Tensor:is_signed()`, `is_complex()`, `is_conj()`, and `is_neg()` add the
  remaining dtype predicates, with `torch.*` aliases; the last three are always
  false for the real-only build;
- `torch.cummax` / `Tensor:cummax(dim?)` and `torch.cummin` /
  `Tensor:cummin(dim?)` return running extrema and 1-based indices along a
  dimension (default 1), with differentiable values;
- `torch.entr` / `Tensor:entr()` computes `-x log(x)` with `0` at zero,
  `-inf` for negatives, and NaN propagation;
- `torch.xlogy` / `Tensor:xlogy(other)` computes `x log(y)` and
  `torch.xlog1py` / `Tensor:xlog1py(other)` computes `x log1p(y)`, returning
  zero when `x == 0` for same-dtype floating tensors;
- `torch.broadcast_shapes(...)` returns the broadcast result of shape tables
  (varargs, a single table of shapes, or no arguments), and
  `torch.broadcast_tensors(...)` expands every input to that shape and returns
  the views; both accept a single table argument as well as varargs;
- `torch.take` / `Tensor:take(index)` performs a flattened 1-based gather whose
  output shape is the index shape, with int8/int16/int32/int64 indices and
  autograd through `index_select`;
- `torch.logit` / `Tensor:logit(eps?)` is the inverse sigmoid with an optional
  `eps` clamp to `[eps, 1-eps]`;
- `torch.clamp_min` / `Tensor:clamp_min(value)` and `torch.clamp_max` /
  `Tensor:clamp_max(value)` are one-sided clamps with `_` in-place variants for
  floating-point tensors, preserving NaN entries;
- `torch.argsort` / `Tensor:argsort(dim?, descending?)` returns 1-based sort
  indices without materializing values;
- `torch.diff` / `Tensor:diff(n?, dim?)` computes the `n`-th discrete
  difference along the last dimension by default, with `n = 0` cloning the
  input and subtraction carrying autograd;
- `torch.roll` / `Tensor:roll(shifts, dims?)` performs circular shifts,
  flattening first when `dims` is omitted and accepting integer or
  equal-length shift/dim lists otherwise;
- `torch.tile` / `Tensor:tile(reps)` repeats each dimension, padding missing
  leading repeats with 1 and promoting extra repeats with size-1 dimensions;
- `torch.repeat_interleave` / `Tensor:repeat_interleave(repeats, dim?)`
  repeats elements or slices from a non-negative scalar or 1-D integer repeats
  tensor, flattening first when `dim` is omitted;
- `torch.split` / `Tensor:split(size_or_sections, dim?)` returns a Lua array
  of views from a positive chunk size or explicit section sizes that must sum
  to the dimension;
- `torch.chunk` / `Tensor:chunk(chunks, dim?)` splits into at most `chunks`
  roughly equal parts using `ceil(size/chunks)`;
- `torch.unbind` / `Tensor:unbind(dim?)` removes a dimension and returns its
  slices as a Lua array;
- `torch.swapaxes` / `Tensor:swapaxes(d1, d2)` transposes two dimensions, and
  `torch.moveaxis` / `Tensor:moveaxis(source, destination)` moves one or more
  axes (also exposed as `torch.movedim`);
- `torch.atleast_1d`, `torch.atleast_2d`, and `torch.atleast_3d` return each
  input at the requested minimum rank, leaving already-large inputs unchanged;
- `torch.kron` / `Tensor:kron(other)` computes the Kronecker product with
  shapes aligned from the right, promoting missing leading dimensions to 1 and
  producing product dimensions; it is differentiable through elementwise
  multiplication;
- `torch.cartesian_prod(t1, t2, ...)` enumerates the Cartesian product of 1-D
  tensors as rows, with the first input varying slowest;
- `torch.hstack`, `torch.vstack`, `torch.dstack`, `torch.column_stack`, and
  `torch.row_stack` concatenate tensor lists with the usual rank promotion and
  column/row/depth layouts (`row_stack` aliases `vstack`);
- `torch.searchsorted(sorted_sequence, values, right?)` returns 1-based
  insertion positions from a 1-D sorted sequence, and
  `torch.bucketize(input, boundaries, right?)` applies the same search to any
  input shape;
- `torch.fmax` / `Tensor:fmax(other)` and `torch.fmin` / `Tensor:fmin(other)`
  return the other operand when either side is NaN, NaN when both are, and
  otherwise behave like `maximum`/`minimum`; they broadcast, require matching
  non-bool dtypes, and carry autograd;
- `torch.kthvalue` / `Tensor:kthvalue(k, dim?, keepdim?)` returns the k-th
  smallest value and its 1-based index along a dimension;
- `torch.unique_consecutive` / `Tensor:unique_consecutive(inverse?, counts?)`
  collapses adjacent equal elements of the flattened input with optional
  1-based inverse indices and run counts;
- `torch.logcumsumexp` / `Tensor:logcumsumexp(dim?)` accumulates a stable
  log-sum-exp along the selected dimension (last by default);
- `torch.fmod` / `Tensor:fmod(other)` follows C `fmod` (sign of the dividend)
  and differs from `remainder` for mixed signs;
- `torch.floor_divide` / `Tensor:floor_divide(other)` rounds the quotient
  toward negative infinity for floating and integer dtypes;
- `torch.atan2` / `Tensor:atan2(other)` returns the four-quadrant angle of
  `y/x` with broadcasting;
- `torch.copysign` / `Tensor:copysign(other)` copies the first operand's
  magnitude and the second operand's sign, including signed zero;
- `torch.heaviside` / `Tensor:heaviside(values)` returns 0 below zero, 1 above
  zero, and the supplied number or same-dtype tensor at zero, with in-place
  variants for all five operations;
- `tests/test_elementwise_extra.lua` covers signed infinities, NaN-aware
  reductions and their gradients, `addcmul`/`addcdiv` broadcasting and
  gradients, `lerp` with scalar/tensor weights, and validation errors;
- `tests/test_math_extra.lua` covers `amin`/`amax` dimension forms,
  `nanvar`/`nanstd` biased and unbiased behavior and gradients, stable
  `logaddexp`/`logaddexp2` values, `hypot` zeros/infinities/broadcasting,
  `frac` for floats and integers, and validation errors;
- `tests/test_unary_extra.lua` covers `log2`/`log10` values, in-place and
  float16 calls, `expm1` precision near zero, `erf`/`erfc` known values and
  complement identity, `sinc` values, and gradients;
- `tests/test_activations.lua` covers softplus/ELU/SELU/SiLU/GELU values,
  thresholds, exact vs tanh GELU, float16 behavior, gradients, and validation
  errors;
- `tests/test_utils_extra.lua` covers broadcast shape merging, expanded tensor
  views, flattened 1-based `take` and its gradients, `logit` values/clamping,
  `clamp_min`/`clamp_max` NaN preservation and gradients, and validation
  errors;
- `tests/test_sequence_extra.lua` covers `argsort` indices, `diff` orders and
  gradients, flattened/dimension `roll`, rank-promoting `tile`, and scalar or
  tensor `repeat_interleave`, including empty and error cases;
- `tests/test_split_extra.lua` covers fixed/section `split`, `chunk` part
  counts, `unbind` slices and gradients, `swapaxes`/`moveaxis` shapes and
  gradients, and `atleast_1d`/`2d`/`3d` rank promotion;
- `tests/test_linalg_construction.lua` covers `kron` values and gradients,
  stacking layouts and gradients, `cartesian_prod` ordering and gradients,
  `searchsorted` left/right positions, and `bucketize` shapes;
- `tests/test_reduce_extra.lua` covers `fmax`/`fmin` NaN behavior and
  gradients, `kthvalue` values/indices and errors, `unique_consecutive`
  inverse/counts and empty/bool inputs, and `logcumsumexp` values and
  gradients;
- `tests/test_numeric_extra.lua` covers sinc/signbit/ldexp/frexp/logsumexp
  values, dtypes, gradients, and validation;
- `tests/test_unary_aliases.lua` covers log1p/square/reciprocal/negative/
  erfcx values, aliases, dtypes, gradients, and validation;
- `tests/test_shape_extra.lua` covers argwhere, positive, ravel,
  swapaxes/swapdims, dtypes, gradients, and validation;
- `tests/test_dim_ops.lua` covers flatten/squeeze/unsqueeze/transpose/narrow
  values, 1-based slicing, dtypes, gradients, and validation;
- `tests/test_dim_ops2.lua` covers permute/select/t/msort/isin values,
  inversion, dtypes, gradients, and validation;
- `tests/test_flip_extra.lua` covers flip/fliplr/flipud/rot90/broadcast_to
  values, custom dimensions, dtypes, gradients, and validation;
- `tests/test_index_ops.lua` covers index/mask selection, masked fill,
  take-along-dim, index_add duplicates/scaling, gradients, and validation;
- `tests/test_math_aliases2.lua` covers median/quantile/div/divide/
  true_divide values, broadcasting, dtypes, gradients, and validation;
- `tests/test_elementwise_aliases.lua` covers relu/sigmoid/tanh/exp/log
  values, float16/integer paths, gradients, and validation;
- `tests/test_stats_extra.lua` covers var_mean/std_mean, remainder, cov,
  corrcoef, gradients, dtypes, and validation;
- `tests/test_nan_reduce_extra.lua` covers nanprod, nanargmax/nanargmin,
  nancumsum/nancumprod values, integer paths, gradients, and aliases;
- `tests/test_binary_extra.lua` covers `fmod` vs `remainder`, negative
  `floor_divide`, all `atan2` quadrants, `copysign` signed zero, scalar/tensor
  `heaviside`, float16 behavior, and validation errors;
- `tests/test_activation2.lua` covers angle conversions and gradients,
  `softsign`, `hardsigmoid`/`hardswish` values and gradients, float16
  behavior, and validation errors;
- `tests/test_special_extra.lua` covers `erfinv` inversion, `i0`/`lgamma`/
  `digamma` known values, `ndtr` symmetry, differentiability, and alias
  validation;
- `tests/test_special2.lua` covers `cummax`/`cummin` values, indices and
  gradients, `entr` boundaries and gradients, and `xlogy`/`xlog1py` values,
  gradients, and validation;
- `tests/test_special3.lua` covers `log_ndtr`/`ndtri` identities,
  `i0e`/`i1`/`i1e` values and scaling identities, gradients, in-place calls,
  and alias validation;
- `tests/test_special4.lua` covers `bessel_j0` values, `polygamma`/`mvlgamma`
  identities, `igamma`/`igammac` complement values, in-place calls, and order
  validation;
- `tests/test_bessel_extra.lua` covers `bessel_j1`, `bessel_y0`, `bessel_y1`,
  `modified_bessel_k0`, `modified_bessel_k1`, and `spherical_bessel_j0`
  values, aliases, in-place calls, and argument validation;
- `tests/test_polynomials_extra.lua` covers Chebyshev T/U/V/W and Hermite H
  degrees, aliases, dtype/shape/gradients, and validation;
- `tests/test_polynomials_extra2.lua` covers Legendre, Laguerre, and shifted
  Chebyshev T/U/V/W values, aliases, gradients, and validation;
- `tests/test_blas_extra.lua` covers inner/addmv/addbmm/addr/bilinear values,
  scaling, bias, gradients, and validation;
- `tests/test_api_misc.lua` covers rectangular `eye`, `meshgrid` indexing and
  validation, `numel`, and `is_nonzero`;
- `tests/test_distributions.lua` covers shapes, ranges, dtype options,
  reproducibility with a fixed seed, and validation for the five distributions;
- `tests/test_random_extra.lua` covers normal/uniform/poisson sampling,
  `randint_like`/`bernoulli_like`, dtypes, reproducibility, and validation;
- `tests/test_namespace_extra.lua` covers `mode`, `nanmedian`/`nanquantile`,
  the `torch.special` aliases, and the new `nn.functional` activation wrappers,
  including in-place forms;
- `tests/test_nn_activation.lua` covers `Softplus`, `ELU`, `SELU`, `SiLU`, and
  `GELU` module values, in-place behavior, `format` output, Sequential
  composition, autograd, and float16 dtype preservation;
- `tests/test_nn_activation2.lua` covers Hardsigmoid, Hardswish, Softsign,
  ReLU6, and Mish values, in-place behavior, Sequential composition, autograd,
  and float16 preservation;
- `tests/test_nn_activation3.lua` covers Hardtanh, CELU, Softmin, LogSigmoid,
  and Threshold values, in-place behavior, composition, autograd, and float16;
- `tests/test_functional_activation.lua` covers the matching functional
  wrappers, in-place forms, float16, and gradients;
- `tests/test_nn_init_extra.lua` covers xavier bounds/reproducibility, kaiming
  modes, orthogonal square/rectangular shapes, gains, and validation;
- `tests/test_nn_shape.lua` covers Unflatten, PixelShuffle/PixelUnshuffle,
  ChannelShuffle, ZeroPad2d, gradients, and validation;
- `tests/test_nn_padding.lua` covers constant, reflection, and replication
  padding values, extra dimensions, gradients, and validation;
- `tests/test_nn_padding2.lua` covers 1-D/2-D circular padding, 1-D and 3-D
  replication, 3-D constant padding, gradients, and validation;
- `tests/test_schedulers_extra.lua` covers constant/linear/multiplicative
  schedules, warm restarts, triangular cycles, formatting, and validation;
- `tests/test_loss_extra.lua` covers SmoothL1/Huber thresholds,
  MarginRanking/CosineEmbedding/Triplet decisions, reductions, gradients, and
  validation;
- `tests/test_loss_extra2.lua` covers PoissonNLL/KLDiv/HingeEmbedding/
  SoftMargin/MultiLabelSoftMargin values, reductions, gradients, and
  validation;
- `tests/test_nn_pooling_extra.lua` covers 1-D max/average/adaptive pooling,
  adaptive 2-D max pooling, Lp pooling, batch/channel shapes, and validation;
- `tests/test_nn_modules_extra.lua` covers Softmax2d, Bilinear,
  AdaptiveMaxPool1d, LPPool1d, F.mish/F.relu6, dtypes, and validation;
- `tests/test_pooling_functional.lua` covers the five functional pooling
  wrappers, shapes, gradients, and validation;
- `tests/test_dropout_extra.lua` covers channel dropout, alpha dropout,
  inplace/eval behavior, float16, and validation;
- `tests/test_nn_normalization_extra.lua` covers BatchNorm1d/3d,
  InstanceNorm2d, LocalResponseNorm/CrossMapLRN2d, running stats, gradients,
  and validation;
- `tests/test_distance_extra.lua` covers cosine similarity,
  pairwise/pdist/cdist values, batched forms, modules, gradients, and
  validation;
- `tests/test_creation_extra.lua` covers `empty_like`, `logspace`, `randint`,
  dtype promotion, and the repaired `ones_like`/`full_like`/`bincount`/`histc`
  paths;
- `tests/test_tensor_bulk.lua` guards `totable`/`iter` across all supported
  dtypes and shapes without relying on optional Luar helpers;
- `tests/test_dtype_predicates.lua` covers `is_signed`, `is_complex`,
  `is_conj`, `is_neg`, and their module aliases;
- `tests/test_windows.lua` covers periodic/symmetric hann, hamming, bartlett,
  blackman, kaiser values, dtype options, empty windows, and validation.

### Fixed

- `Tensor:totable` and `Tensor:iter` feature-detect the optional Luar bulk
  helpers and fall back to the scalar reader when they are unavailable,
  restoring all tests on stock LuaJIT.

- `torch.ones_like`, `torch.full_like`, `torch.bincount`, and `torch.histc`
  are exported top-level functions again; a previous edit had nested their
  definitions inside `torch.ones_like`, leaving `torch.bincount`/`torch.histc`
  undefined. `torch.histc` also uses LuaJIT's `unpack` instead of the missing
  `table.unpack`.

### Changed

- `docs/api.md` and its docs guards describe the new predicates, reductions,
  elementwise/math helpers, unary functions, activation helpers, tensor
  utilities, splitting/axis helpers, construction/search helpers, and
  NaN/extrema/sorting helpers. Earlier batches add six unary, five binary,
  five special unary, two reduction, and three reduction/selection shim entry
  points (`log2`, `log10`, `expm1`, `erf`, `erfc`, `sinc`; `fmod`, `atan2`,
  `copysign`, `floor_divide`, `heaviside`; `erfinv`, `i0`, `lgamma`,
  `digamma`, `ndtr`; `cummax`, `cummin`; `mode`, `nanmedian`,
  `nanquantile`); a recent batch adds five special shims (`bessel_j0`,
  `polygamma`, `mvlgamma`, `igamma`, `igammac`) plus their header and FFI
  declarations; a previous batch adds one Bessel shim (`modified_bessel_k1`),
  extends `lt_eye` with a column count, and adds pure-Lua
  `meshgrid`/`numel`/`is_nonzero` helpers; a previous batch adds the five
  distribution creators; a previous batch adds five activation modules; a
  previous batch adds the `nn.init` fan-in/fan-out initializers; a previous
  batch adds the shape/layout modules; a previous batch adds the 1-D/2-D
  padding modules; a previous batch adds the remaining padding variants; a
  previous batch adds the LR schedulers; a previous batch adds five losses;
  a previous batch adds five pooling modules; a previous batch adds five
  normalization modules; a previous batch adds the distance/similarity
  helpers; a previous batch adds the random samplers and like-helpers; a
  previous batch adds the first orthogonal polynomials; a previous batch adds
  Legendre, Laguerre, and the shifted Chebyshev family; a previous batch adds
  the BLAS-style helpers; a previous batch adds the NaN-aware reductions;
  a previous batch adds the 1-D adaptive/Lp pooling and bilinear/softmax
  modules; a previous batch adds the sinc/signbit/ldexp/frexp helpers; this
  cycle adds the paired reductions and covariance helpers; this cycle adds
  a previous batch adds the unary aliases and erfcx; a previous batch adds
  the functional pooling wrappers; a previous batch adds the dropout
  variants; a previous batch adds the shape/index aliases; this cycle adds
  a previous batch adds the dimension helpers; a previous batch adds the
  reordering/selection/sorting helpers; a previous batch adds the array
  transforms; a previous batch adds the indexing helpers; this cycle adds
  a previous batch adds the reduction/division aliases; this cycle adds the
  elementwise aliases.
  The `torch.special` namespace, `nn.functional` wrappers, the
  `Softplus`/`ELU`/`SELU`/`SiLU`/`GELU`/`Hardsigmoid`/`Hardswish`/`Softsign`/
  `ReLU6`/`Mish`/`Hardtanh`/`CELU`/`Softmin`/`LogSigmoid`/`Threshold` modules,
  `Unflatten`/`PixelShuffle`/`PixelUnshuffle`/`ChannelShuffle`/`ZeroPad2d`,
  `ConstantPad1d`/`ConstantPad2d`/`ReflectionPad1d`/`ReflectionPad2d`/
  `ReplicationPad2d`/`ReplicationPad1d`/`CircularPad1d`/`CircularPad2d`/
  `ConstantPad3d`/`ReplicationPad3d`, the `ConstantLR`/`LinearLR`/
  `MultiplicativeLR`/`CosineAnnealingWarmRestarts`/`CyclicLR` schedulers,
  `PoissonNLLLoss`/`KLDivLoss`/`HingeEmbeddingLoss`/`SoftMarginLoss`/
  `MultiLabelSoftMarginLoss`, `MaxPool1d`/`AvgPool1d`/`AdaptiveAvgPool1d`/
  `AdaptiveMaxPool1d`/`AdaptiveMaxPool2d`/`LPPool1d`/`LPPool2d`,
  `max_pool1d`/`avg_pool1d`/`adaptive_avg_pool1d`/`adaptive_max_pool2d`/
  `lp_pool2d`, `Softmax2d`/`Bilinear`, `Dropout1d`/`Dropout2d`/
  `Dropout3d`/`AlphaDropout`/`FeatureAlphaDropout`,
  `BatchNorm1d`/`BatchNorm3d`/
  `InstanceNorm2d`/`LocalResponseNorm`/`CrossMapLRN2d`,
  `cosine_similarity`/`pairwise_distance`/`pdist`/`cdist`,
  `normal`/`uniform`/`poisson`/`randint_like`/`bernoulli_like`,
  `sinc`/`signbit`/`ldexp`/`frexp`/`logsumexp`,
  `var_mean`/`std_mean`/`remainder`/`cov`/`corrcoef`,
  `log1p`/`square`/`reciprocal`/`negative`/`erfcx`,
  `argwhere`/`positive`/`ravel`/`swapaxes`/`swapdims`,
  `flatten`/`squeeze`/`unsqueeze`/`transpose`/`narrow`,
  `permute`/`select`/`t`/`msort`/`isin`,
  `flip`/`fliplr`/`flipud`/`rot90`/`broadcast_to`,
  `index_select`/`masked_select`/`masked_fill`/`take_along_dim`/`index_add`,
  `median`/`quantile`/`div`/`divide`/`true_divide`,
  `relu`/`sigmoid`/`tanh`/`exp`/`log`,
  `chebyshev_polynomial_t`/`u`/`v`/`w`/`hermite_polynomial_h`,
  `laguerre_polynomial_l`/`legendre_polynomial_p` and the
  `shifted_chebyshev_polynomial_t`/`u`/`v`/`w` family,
  `inner`/`addmv`/`addbmm`/`addr`/`bilinear`,
  `nanprod`/`nanargmax`/`nanargmin`/`nancumsum`/`nancumprod`,
  the `nn.init` helpers, the window creators, the
  creation helpers, the distributions, and dtype promotion are pure Lua.

## [0.34.0] — 2026-11-24

### Added

- `torch.diag_embed` / `Tensor:diag_embed(diagonal?)` embeds the last
  dimension of a tensor on a diagonal of two new trailing dimensions: an input
  of shape `(*, n)` returns `(*, size, size)` with `size = n + |offset|`.
  The 0-based offset defaults to 0, leading dimensions are batch dimensions,
  empty/1-D/2-D/integer/bool inputs are supported, and the result is
  differentiable;
- `torch.diagflat(input, diagonal?)` flattens its input and builds a 2-D
  diagonal matrix from the resulting vector, with the same offset convention
  and autograd behavior as `diag`;
- `torch.tril_indices(row, col, diagonal?, opts?)` and
  `torch.triu_indices(row, col, diagonal?, opts?)` return the selected
  triangle's coordinates as a `2 x N` integer tensor in row-major order.
  Coordinates are 1-based to match the Lua surface; `opts.dtype` selects the
  output dtype (default int64) and `opts.device` must be `"cpu"`;
- `torch.tensordot(a, b, dims?)` contracts the last `dims` dimensions of `a`
  with the first `dims` of `b` (integer form), or arbitrary dimensions via a
  `{a_dims, b_dims}` pair. Paired dimensions must match, both operands must
  share a dtype, free dimensions keep their order, and autograd flows through
  the permute/reshape/matmul implementation;
- `torch.linalg.matrix_rank` accepts an options table
  `{ tol = t, rtol = r, hermitian = h }`. `rtol` uses the relative threshold
  `rtol * largest`; `tol` remains an absolute cutoff, supplying both is an
  error, and the historical numeric/hermitian arguments keep working;
- 15 tests in `tests/test_linalg_build.lua` cover embedded diagonals, batches,
  bool/empty inputs, index coordinates and offsets, tensordot shapes and
  explicit/negative dimensions, autograd for construction and contraction, and
  `matrix_rank` tolerance options; the suite is now **557 tests**.

### Changed

- `docs/api.md`, the docs API guards, README status/feature table/build count,
  roadmap, release notes, and the `0.34.0` rockspec describe or guard the new
  APIs. All changes are pure Lua; no C++ shim or FFI declaration changed.

## [0.33.0] — 2026-11-24

### Added

- `torch.tril` / `Tensor:tril(diagonal?)` and `torch.triu` /
  `Tensor:triu(diagonal?)` return the lower or upper triangular part of a
  matrix or batch of matrices, zeroing the opposite half. The 0-based
  `diagonal` defaults to 0, is positive above the main diagonal and negative
  below it; the mask broadcasts over batch dimensions, every dtype is
  accepted, and autograd flows through the kept triangle with zero gradient in
  the zeroed half;
- `torch.trace` / `Tensor:trace()` sums the main diagonal of a 2-D matrix and
  returns a 0-dim tensor; it accepts integer and floating dtypes and is
  differentiable;
- `torch.diag` / `Tensor:diag(diagonal?)` mirrors `torch.diag`: a 2-D input
  extracts the requested diagonal as a 1-D tensor, while a 1-D input builds a
  square matrix with the vector on that diagonal (padded with zeros). The
  offset uses the same 0-based convention as `tril`/`triu`, empty vectors are
  supported, 1-D construction accepts every dtype including bool, 2-D
  extraction follows `diagonal` (integer and floating dtypes), and both
  directions are differentiable;
- `torch.linalg.solve(a, b, opts?)` and `Tensor:solve(b, opts?)` accept
  `{ left = false }` to solve `X A = B`. The right-hand side then has shape
  `(*, k, n)` and the result keeps that shape; the solve is computed through a
  transposed left solve, so gradients flow to both operands, and vector
  right-hand sides remain left-solve only;
- 13 tests in `tests/test_linalg_triangular.lua` cover values, offsets,
  batches, integer/bool dtypes, empty shapes, autograd, validation, `diag`
  construction and extraction, and the right-side solve; the suite is now
  **542 tests**.

### Changed

- `docs/api.md`, the docs API guards, README status/feature table/build count,
  roadmaps, release notes, and the `0.33.0` rockspec describe or guard the new
  APIs. All changes are pure Lua; no C++ shim or FFI declaration changed.

## [0.32.0] — 2026-11-24

### Added

- `torch.aminmax` / `Tensor:aminmax(dim?, keepdim?)` returns the minimum and
  maximum values without materializing the indices; the full reduction returns
  two 0-dim tensors, an integer dimension returns both reduced shapes, and
  `keepdim` keeps them; NaN propagates through both values;
- `torch.count_nonzero` / `Tensor:count_nonzero(dim?)` counts non-zero entries
  in a 0-dim int64 tensor, or over an integer or table of distinct dimensions
  with the reduced dimensions removed; NaN counts as non-zero;
- `torch.isclose` / `Tensor:isclose(other, rtol?, atol?, equal_nan?)` compares
  two numeric tensors elementwise with broadcasting, defaults
  `rtol = 1e-5`/`atol = 1e-8`, exact equality for matching infinities, and
  optional matching-NaN equality; `allclose` gains the same `equal_nan`
  argument and is now defined through `isclose`, keeping its historical
  defaults and whole-tensor bool result;
- `torch.nan_to_num` / `Tensor:nan_to_num(nan?, posinf?, neginf?)` replaces
  `NaN`, `+Inf`, and `-Inf` with finite values; floating tensors default to
  zero and the dtype's largest/smallest finite value, explicit numbers
  override individual replacements, integer/bool tensors are cloned unchanged,
  and autograd passes through finite entries while replaced entries get zero
  gradient;
- `torch.linalg.matmul`, `torch.linalg.mm`, `torch.linalg.mv`, and
  `torch.linalg.outer` mirror the corresponding `torch`/`Tensor` products,
  including broadcasting, dtype promotion, autograd, and non-tensor validation;
- 14 tests in `tests/test_api_compat.lua` cover values, dimensions, keepdim,
  dtype behavior, warnings/NaN inheritance, autograd for `nan_to_num`,
  `isclose`/`allclose` tolerances, `equal_nan`, infinities, aliases, and
  validation errors; the suite is now **529 tests**.

### Fixed

- Reading a tensor value through `get`, `totable`, or `iter` now canonicalizes
  NaN payloads that collide with LuaJIT's NaN boxing. Reductions such as
  `min`/`max` (and the new `aminmax`) can produce a NaN bit pattern that
  previously read back as `nil` or a NULL cdata; they now return a Lua NaN, so
  printing, table conversion, and iteration work for those results.

### Changed

- `docs/api.md`, the docs API guards, README status/feature table/build count,
  roadmap, release notes, and the `0.32.0` rockspec describe or guard the new
  APIs. All changes are pure Lua; no C++ shim or FFI declaration changed.

## [0.31.0] — 2026-11-24

### Added

- `torch.linalg.cholesky_inverse` / `Tensor:cholesky_inverse(upper?)` /
  `torch.cholesky_inverse` recovers the inverse of a real symmetric
  positive-definite matrix from its lower (`A = L L^T`) or upper
  (`A = U^T U`) Cholesky factor; square, batched, and float32/float64 inputs
  are supported, and the inverse is differentiable;
- `torch.cholesky_solve` / `Tensor:cholesky_solve(factor, upper?)` solves
  `A X = B` from a Cholesky factor, with `B` of shape `(*, n, k)`, broadcast
  batch dimensions, lower/upper factors, shared float32/float64 dtype, and
  autograd through the right-hand side;
- `torch.linalg.lu_unpack(lu, pivots, opts?)` is now exposed as an alias of
  `torch.lu_unpack`, including the namespace and docs guards;
- `torch.linalg.matrix_rank` accepts matrices or batches, an absolute `tol`,
  and `hermitian=true` for real symmetric square inputs; 2-D calls keep the
  historical Lua-number result while batches return an int64 tensor with the
  batch shape, and the default tolerance is
  `max(m, n) * eps(dtype) * largest singular value`;
- `torch.linalg.cond` accepts batches and every real-valued order: `2`, `-2`,
  `1`, `-1`, `inf`, `-inf`, `"fro"`, and `"nuc"` (case-insensitive). The
  spectral orders accept rectangular inputs and `-2` is the reciprocal
  (smallest/largest), while the remaining orders require square matrices;
  2-D calls keep the historical Lua-number result.

### Changed

- `docs/api.md`, the docs API guards, README status/examples/feature table,
  roadmap, release notes, and the `0.31.0` rockspec describe or guard the new
  APIs. C++ changes are limited to two Cholesky shim entry points plus their
  header and FFI declarations; `matrix_rank` and `cond` are pure Lua.
- 515 tests cover the new values, lower/upper factors, batched and empty
  inputs, central-difference gradients, rank tolerances and hermitian paths,
  all condition orders, and validation errors.

## [0.30.0] — 2026-11-23

### Added

- `torch.linalg.lu_factor_ex` / `Tensor:lu_factor_ex(opts?)` returns the
  packed LU, int32 1-based pivots, and an int32 `info` tensor; `pivot`
  defaults to true (the CPU backend rejects unpivoted factorization) and
  `check_errors` defaults to false, so singular batches are reported instead
  of raising. Square, rectangular, batched, and empty float32/float64 inputs
  are supported, and the factor is differentiable;
- `torch.linalg.solve_ex` / `Tensor:solve_ex(b, opts?)` returns the solution
  plus an int32 `info` tensor; `left` and `check_errors` default to
  true/false, vector and matrix right-hand sides are supported with
  broadcast batches, and the solution is differentiable;
- `torch.linalg.ldl_factor` / `Tensor:ldl_factor(opts?)` exposes compact
  LDL^T factors through `at::linalg_ldl_factor_ex`: `LD` keeps the same shape
  as the input and int32 1-based block `pivots` has shape `(*, n)`; real
  symmetric float32/float64 square, batched, and empty inputs are supported,
  singular matrices raise a stable message, and `hermitian` is validated;
- `torch.linalg.ldl_factor_ex` / `Tensor:ldl_factor_ex(opts?)` returns
  `(LD, pivots, info)`; `info` is zero on success and positive for singular
  batches, `check_errors=false` is the default, and `check_errors=true`
  raises. libtorch 2.5 maps the sytrf positive-info code to an internal
  assertion, so the shim checks `info` itself and reports a stable error;
- `torch.linalg.ldl_solve` / `Tensor:ldl_solve(pivots, b, opts?)` solves
  `A X = B` from a compact LDL^T factor and its 1-based block pivots; `B`
  has shape `(*, n, k)` with broadcast batch dimensions, dtype/pivot/shape
  validation matches `lu_solve`, and `hermitian` is accepted for real inputs;
- 504 tests cover the new values, reconstructions, `info` diagnostics,
  rectangular/batched/empty factors, singular handling, gradients for the
  error-reporting LU factor and solve, and validation errors.

### Changed

- `docs/api.md`, the docs API guards, README status/examples/feature table,
  roadmap, release notes, and the `0.30.0` rockspec describe or guard the new
  APIs; C++ changes are limited to five shim entry points plus their header
  and FFI declarations.

## [0.29.0] — 2026-11-23

### Added

- `torch.linalg.eigh` / `Tensor:eigh(uplo?)` and
  `torch.linalg.eigvalsh` / `Tensor:eigvalsh(uplo?)` expose real symmetric
  eigendecomposition through `at::linalg_eigh` and `at::linalg_eigvalsh`;
  eigenvalues are ascending, eigenvectors are orthonormal columns, lower or
  upper triangle selection is validated, and square, batched, and empty
  float32/float64 inputs are supported with autograd;
- `torch.linalg.cholesky_ex` / `Tensor:cholesky_ex(opts?)` returns the
  Cholesky factor plus an int32 `info` tensor, keeps the factor on failed
  factorizations by default, raises with `check_errors=true`, and supports
  `upper`, batches, and empty matrices;
- `torch.linalg.inv_ex` / `Tensor:inv_ex(opts?)` returns the inverse plus an
  int32 `info` tensor, reports singular batch elements without raising by
  default, raises with `check_errors=true`, and differentiates through the
  inverse;
- `torch.linalg.norm` dispatches flattened, vector, and matrix norms from
  `ord` and `dim`, including integer dimensions and one- or two-element
  dimension tables; `vector_norm` gains zero, negative finite, and `-inf`
  orders plus flattened keepdim shaping;
- `torch.linalg.matrix_norm` now accepts batches, arbitrary dimension pairs,
  `keepdim`, and the nuclear norm, while preserving the historical Lua-number
  result for plain 2-D inputs;
- 493 tests cover the new values, reconstructions, UPLO/triangle handling,
  batch and empty inputs, `info` diagnostics, central-difference gradients,
  all norm orders, dimension pairs, keepdim shapes, and validation errors.

### Changed

- `docs/api.md`, the docs API guards, README status/examples/feature table,
  roadmap, release notes, and the `0.29.0` rockspec describe or guard the new
  APIs; C++ changes are limited to four shim entry points plus their header
  and FFI declarations.

## [0.28.0] — 2026-11-23

### Added

- `torch.linalg.svdvals` / `Tensor:svdvals()` returns the descending singular
  values of a matrix or batch through the existing real SVD path, with shape
  `(*, min(m, n))`, float32/float64 validation, and autograd through the
  values;
- `torch.linalg.vecdot` / `Tensor:vecdot(other, dim?)` computes a broadcast
  vector dot product along one dimension, resolving `dim` against the
  broadcast rank, accepting float16/float32/float64, and differentiating
  through both inputs;
- `torch.linalg.tensorinv` / `Tensor:tensorinv(ind?)` groups the first `ind`
  dimensions of a tensor into rows and the rest into columns, inverts the
  square reshaping, and returns the trailing dimensions first; supports empty
  and grouped shapes, real dtypes, and autograd;
- `torch.linalg.tensorsolve` / `Tensor:tensorsolve(b, dims?)` solves
  `tensordot(A, X, X:dim()) = B` for `X`, optionally moving listed dimensions
  of `A` to the end first; supports any `B` shape with the right number of
  elements, empty systems, and gradients with respect to both operands;
- `torch.linalg.householder_product` / `Tensor:householder_product(tau)`
  reconstructs the first `n` columns of a product of Householder reflectors
  from compact `(A, tau)` data, backed by a minimal
  `at::linalg_householder_product` native entry point; validates rank, batch
  shapes, `k <= n`, `m >= n`, and float32/float64 dtype parity, and supports
  batches, empty shapes, and autograd;
- a new `tests/test_linalg_api.lua` file with seventeen tests covering
  values, reconstruction, grouped shapes, batches, empty inputs,
  central-difference gradients, dtype behavior, and validation errors; the
  suite is now **474 tests**.

### Changed

- `docs/api.md` describes the five new APIs, their shapes, dtype rules,
  defaults, and autograd behavior; the docs test guards all five aliases;
- README status, examples, and the feature table, the roadmap, changelog,
  release notes, and the `0.28.0` rockspec name the release. C++ changes are
  limited to the single `lt_linalg_householder_product` entry point and its
  header/FFI declaration.

## [0.27.0] — 2026-11-22

### Added

- `torch.lu_unpack` / `Tensor:lu_unpack(pivots, opts?)` rebuilds `P`, `L`,
  and `U` with `A = P L U` from the packed `(LU, pivots)` returned by
  `lu_factor`; supports square, rectangular, batched, and empty factors,
  validates int32 1-based pivots, exposes `unpack_data`/`unpack_pivots`
  options, and differentiates through `L`/`U` while keeping `P` detached;
- `torch.diagonal` / `torch.linalg.diagonal` / `Tensor:diagonal(offset?,
  dim1?, dim2?)` extracts a diagonal from any dimension pair, with
  `torch.diagonal`/`Tensor:diagonal` defaulting to dimensions 1 and 2 and
  `torch.linalg.diagonal` defaulting to the last two dimensions; offsets,
  batches, arbitrary dimension pairs, empty shapes, and autograd are covered;
- `torch.vander` / `torch.linalg.vander` / `Tensor:vander(N?, increasing?)`
  builds Vandermonde matrices; `torch.vander` is 1-D and decreasing by
  default, while `torch.linalg.vander` accepts any rank and is increasing by
  default, mirroring PyTorch;
- `torch.cross` / `torch.linalg.cross` / `Tensor:cross(other, dim?)`
  computes real 3-vector cross products along any dimension with broadcast
  batch dimensions and autograd through both inputs;
- `torch.linalg.multi_dot({a, b, ...})` multiplies two or more matrices with
  a dynamic-programming parenthesization, including 1-D first/last vector
  endpoints, with autograd through the chain.

### Changed

- docs describe the new real-valued linalg helpers, defaults, validation, and
  autograd behavior; the API documentation tests guard all new aliases; the
  roadmap records them; the README status, feature table, and examples cover
  the additions.

## [0.26.0] — 2026-11-22

### Added

- `torch.linalg.matrix_exp` / `Tensor:matrix_exp()` backed by
  `at::linalg_matrix_exp`, computing the matrix exponential with scaling and
  squaring for square, batched, and empty matrices; the result keeps the input
  shape and dtype;
- Lua validation rejects sub-2-D, non-square, float16, integer, and bool
  inputs with clear messages; only real float32/float64 are exposed because
  ATen's CPU half kernel is not numerically reliable (small inputs can return
  NaN or large negative values);
- five tests covering nilpotent, diagonal, scalar, and rotation generators,
  the identities `exp(A) exp(-A) = I` and `det(exp(A)) = exp(tr A)`,
  non-contiguous inputs, batches and empty matrices, central-difference
  gradients, the exact gradient at zero, and shape/dtype errors;
- benchmark entries for a 128x128 forward pass, an 8x32x32 batch, and a 64x64
  forward+backward pass.

### Changed

- docs describe the matrix exponential, square/batch/empty shapes, real-dtype
  limits, and autograd; the API documentation test guards the new alias; the
  roadmap records the exponential.

## [0.25.0] — 2026-11-22

### Added

- `torch.linalg.pinv` / `Tensor:pinv(opts?)` backed by `at::linalg_pinv`,
  computing the Moore-Penrose pseudoinverse through the CPU SVD path for
  square, rectangular, rank-deficient, batched, and empty matrices; unlike
  `inverse`, it does not require full rank;
- `opts.atol` / `opts.rtol` set the singular-value cutoff
  `max(atol, sigma_1 * rtol)`, with ATen's `max(m, n) * eps` default and
  PyTorch's rule that a positive `atol` alone sets `rtol` to zero;
- Lua validation rejects non-real dtypes (float16, integer, bool), sub-2-D
  inputs, non-table options, unknown keys, and negative or NaN tolerances
  with clear messages; the result keeps the input dtype and is differentiable
  with respect to the input;
- four tests covering full-rank square/tall/wide inverses, all four
  Moore-Penrose identities on a rank-one matrix, zero and empty matrices,
  batched rectangular inputs, cutoff behavior, central-difference gradients,
  and validation errors;
- benchmark entries for square/tall `pinv` and a forward+backward pass.

### Changed

- docs describe pseudoinverse semantics, cutoff defaults, real-dtype limits,
  batch/empty shapes, and the repeated-singular-value autograd caveat; the
  API documentation test guards the new `torch.linalg.pinv` alias; the
  roadmap records the pseudoinverse.

## [0.24.0] — 2026-11-22

### Added

- `torch.linalg.lu_factor` / `Tensor:lu_factor()` backed by
  `at::linalg_lu_factor_ex` with factorization error checking enabled,
  returning the packed `LU` factor and int32, 1-based `pivots`; supports
  square, rectangular, batched, and empty matrices and rejects non-real
  dtypes with clear Lua errors;
- `torch.linalg.lu_solve` / `Tensor:lu_solve(pivots, b, opts?)` backed by
  `at::linalg_lu_solve`, reusing a compact factor to solve `A X = B` with
  `left = false` for `X A = B` and `adjoint = true` for `A^T X = B`;
  validates pivot dtype/batch shape, square factors, right-hand-side layout,
  and float32/float64 dtype, supports batched factors with broadcast
  right-hand sides, and differentiates through `LU` and `B` while keeping
  the integer pivots detached;
- five tests covering packed square/rectangular factors, batched and empty
  inputs, solves from the factor (multiple right-hand sides, right-side and
  adjoint solves, broadcast batches), gradients through the factor and
  solve, and shape/dtype/option errors;
- benchmark entries for `lu_factor`, `lu_solve`, and a forward+backward
  factor/solve pass.

### Changed

- docs describe the packed representation, 1-based pivots, singular-matrix
  error, solve layouts, dtype restrictions, and autograd behavior; the API
  documentation test guards the new `torch.linalg.lu_factor` and
  `torch.linalg.lu_solve` aliases; the roadmap records the reusable solves.

## [0.23.0] — 2026-11-22

### Added

- `torch.linalg.lu` / `Tensor:lu()` backed by `at::linalg_lu`, returning
  `P`, `L`, and `U` with `A = P L U` under partial pivoting; supports square,
  rectangular, and batched matrices, requires float32/float64 (matching CPU
  LAPACK), keeps the permutation `P` detached, and differentiates through
  `L` and `U`;
- four tests covering known square/rectangular factors, row interchanges,
  batches and empty matrices, central-difference gradients through `L` and
  `U`, and dimension/dtype errors;
- benchmark entries for `lu` forward and forward+backward.

### Changed

- docs and README describe the factorization, output shapes, dtype
  restrictions, and autograd behavior; the API documentation test guards the
  new `torch.linalg.lu` alias; the roadmap records `lu` as implemented.

## [0.22.0] — 2026-11-22

### Added

- `torch.linalg.solve_triangular` / `Tensor:solve_triangular(b, opts)` backed
  by `at::linalg_solve_triangular`; `opts.upper` is required, `left` defaults
  to true, `unitriangular` defaults to false, vector and matrix right-hand
  sides plus broadcast batch dimensions are supported, and float32/float64
  inputs are required because CPU LAPACK has no half-precision triangular
  solve;
- six tests covering lower/upper/unitriangular solves, vector and batched
  right-hand sides, right-side (`left = false`) solves, analytic gradients,
  agreement with full `solve` on the stored triangle, and option/shape/dtype
  errors;
- benchmark entries for `solve_triangular` forward and forward+backward.

### Changed

- docs and README describe the required `upper` option, right-hand-side
  layouts, dtype restrictions, and autograd behavior; the API documentation
  test guards the new `torch.linalg.solve_triangular` alias.

## [0.21.0] — 2026-11-21

### Added

- `torch.linalg.matrix_power` / `Tensor:matrix_power(n)`, a pure-Lua integer
  matrix power with binary exponentiation over `matmul`; supports square and
  batched square matrices, integer dtypes for non-negative exponents, negative
  exponents through `inverse` for floating-point inputs, and zero/one
  exponents that return a fresh identity or clone;
- `torch.trapezoid` / `Tensor:trapezoid(x?, opts?)`, a pure-Lua trapezoidal
  integration along one dimension with uniform `dx` or non-uniform 1-D/same-
  shape sample positions, a 1-based `dim` option defaulting to the last
  dimension, and autograd through both values and floating-point samples;
- ten tests covering matrix powers (positive, negative, zero, batched, integer,
  aliases, gradients, validation) and trapezoid (uniform, non-uniform, short
  dimensions, gradients, validation);
- benchmark entries for `matrix_power` forward and forward+backward and for
  `trapezoid` forward and forward+backward.

### Changed

- docs describe both functions, including dtype restrictions, option shape,
  and autograd behavior; the API documentation test guards
  `torch.linalg.matrix_power` and `torch.trapezoid`;
- README shows `matrix_power` and `trapezoid` examples.

## [0.20.0] — 2026-11-21

### Added

- `torch.linalg.lstsq` / `Tensor:lstsq(b, opts?)`, returning solution,
  residuals, rank, and singular values from `at::linalg_lstsq`; supports the
  `gels`, `gelsy`, `gelsd`, and `gelss` drivers, `rcond` rank truncation,
  batched and multiple right-hand sides, and autograd through the solution;
- six `lstsq` tests covering the normal equations, driver outputs, batched and
  underdetermined systems, `rcond` truncation, gradients, and error paths;
- benchmark entries for `lstsq` forward and forward+backward.

### Changed

- docs describe `lstsq` option, shape, dtype, and driver behavior; the API
  documentation test guards the new `torch.linalg.lstsq` alias.

## [0.19.0] — 2026-11-21

### Added

- `torch.linalg.slogdet` / `Tensor:slogdet()`, returning `sign` and
  `logabsdet` from `at::linalg_slogdet`; supports batches, is differentiable
  through `logabsdet`, and reports non-square inputs through ATen;
- autograd coverage for einsum traces, diagonals, batched ellipses, implicit
  outputs, scalar operands, explicit gradients, gradient accumulation, and
  `no_grad`;
- float16 autograd coverage: half-dtype gradients, cast round-trips, an
  `nn.Linear` forward/backward pass, and manual parameter updates;
- predicate autograd coverage: masks stay detached and compose with `where`
  and boolean indexing without leaking gradients through masked values;
- benchmark entries for einsum forward/backward, batched einsum, float16
  matmul and add, `isfinite`, and `slogdet` (no timing gates).

### Changed

- docs describe float16 autograd support plus the CPU LAPACK and optimizer
  dtype limitations;
- documentation tests check that every documented `torch.linalg` alias exists
  and that integer/bool predicate semantics stay all-true.

### Fixed

- corrected the `isfinite` documentation, which claimed integer and bool
  tensors produce all-false masks; they produce all-true masks, matching
  PyTorch and the implementation.

## [0.18.0] — 2026-11-21

### Added

- `torch.isfinite(t)` and `Tensor:isfinite()`, returning bool masks that are
  true for every value that is neither NaN nor +/-Inf;
- `float16` support in `torch.from_blob`, using raw IEEE-754 binary16 buffers
  (`uint16_t` elements, 2 bytes each) without copying;
- einsum edge coverage for ellipsis-only equations, ellipsis matching zero
  dimensions, output ellipsis without input ellipsis, empty batches, 3-D
  diagonals, repeated labels with ellipsis, and empty/scalar operands in every
  position;
- `tests/test_docs.lua` checks version consistency across the API reference,
  rockspec, changelog, release notes, and README, and checks that rockspec
  modules resolve to source files.

### Changed

- einsum rejects mixed operand dtypes and bool operands in the Lua layer with
  a clear message; ATen previously raised `check_type` or `"bmm" not
  implemented` errors. All operands must share one dtype, matching PyTorch;
- `from_blob` distinguishes pointer cdata from arrays by FFI type instead of
  equating an 8-byte object with a pointer, so arrays such as `float[2]` no
  longer require `opts.nbytes`.

## [0.17.0] — 2026-11-21

### Added

- `torch.einsum(equation, ...)` backed by `at::einsum`, with a Lua-side
  validation pass for operand counts, subscripts, ellipses, and output labels;
- `torch.isnan(t)` / `torch.isinf(t)` and `Tensor:isnan()` / `Tensor:isinf()`,
  returning bool tensors (float16/32/64 are checked; integer and bool inputs
  are always false);
- direct `float16` construction from Lua tables and scalars via
  `torch.tensor(..., {dtype = torch.float16})` and `torch.HalfTensor{...}`;
- tests for einsum equations, errors, and autograd; float16 creation,
  rounding, and printing; and the NaN/Inf predicates.

### Changed

- `float16` tensors are now staged as float32 and converted by ATen, which
  applies IEEE round-to-nearest-even and overflow to `inf`; the previous
  "cannot be created from Lua tables" error is gone.

## [0.16.0] — 2026-11-21

### Added

- `torch.linalg.cond` for 2, 1, inf, and Frobenius condition numbers;
- `torch.linalg.matrix_rank` with an optional singular-value tolerance;
- tests for identity, singular matrices, and rank thresholds.

## [0.15.0] — 2026-11-21

### Added

- `matrix_norm` orders `2` (largest singular value) and `-2` (smallest)
  through the existing SVD path;
- tests for spectral norms and unsupported orders.

## [0.14.0] — 2026-11-21

### Added

- `Tensor:take_along_dim(indices, dim)` with 1-based dims/indices;
- `torch.linalg.vector_norm(a[, ord[, dim[, keepdim]]])`;
- tests for gather-aligned selection and vector norm orders.

## [0.13.0] — 2026-11-21

### Added

- `torch.ger` outer-product alias with 1-D validation;
- `Tensor:quantile(q[, dim[, keepdim]])` with linear interpolation;
- `torch.linalg.matrix_norm` for Frobenius, 1, -1, +inf, and -inf norms;
- tests for quantile, outer products, and matrix norm orders.

## [0.12.0] — 2026-11-21

### Added

- `Tensor:median([dim])` for flattened and dimension medians;
- `torch.bincount(input[, weights[, minlength]])`;
- `torch.histc(input[, bins[, min[, max]]])`;
- tests for weighted counts, histogram edges, median shapes, and empty tensors.

### Fixed

- `Tensor:totable()` on an empty tensor now returns an empty table instead of
  raising on a null data pointer.

## [0.11.0] — 2026-11-21

### Added

- `DataLoader` cooperative Lua coroutine workers (`num_workers`), bounded
  `prefetch`, deterministic loader-local `seed`, explicit
  `iterator:close()`/`loader:close()`, and ordered worker-error propagation;
- runnable `examples/dataloader.lua` covering batching, seeded shuffling,
  prefetch, early close, `drop_last`, and empty datasets;
- `docs/data.md` reference for the dataset protocol, loader options, iterator
  lifecycle, worker model, and limits.

### Changed

- `DataLoader:iter()` now returns a callable iterator object; existing
  `for ... in loader:iter()` and `loader:iter()()` usage is unchanged.

### Fixed

- `shuffle = true` on an empty dataset no longer crashes while building an
  empty permutation;
- with `num_workers = 0` and `prefetch > 0`, a look-ahead error now waits for
  earlier prepared batches and is raised at its own batch position, matching
  worker behavior.

### Documentation

- Document that workers are cooperative coroutines in the current Lua state,
  not OS threads or processes, and that they do not overlap with native ATen
  work.

### Tests

- 311 dependency-free tests, including `num_workers = 0` preparation, empty
  datasets across option combinations, exhausted and closed iterators, repeated
  close, and worker/collate error positions.

## [0.10.0] — 2026-11-19

### Added

- SIMD-friendly polynomial `exp`/`tanh`/`sigmoid` helpers in the fused C
  backend; float32 users trade a small accuracy margin for vectorizable math;
- `#pragma omp parallel for simd` on the elementwise kernel.

### Tests

- 303 tests.

## [0.9.0] — 2026-11-19

### Added

- multi-layer RNN/LSTM stacks with PyTorch-compatible `_lN` parameter names;
- bidirectional RNN/LSTM traversal and concatenated outputs;
- inter-layer dropout, disabled in eval mode;
- explicit hidden/cell state tensors per layer and direction;
- 303 total tests.

## [0.8.0] — 2026-11-17

### Added

- PyTorch-style optimizer parameter groups, per-group hyperparameters, and
  `Optimizer:add_param_group`;
- learning-rate schedulers that update every parameter group;
- class weights, `ignore_index`, and label smoothing for
  `CrossEntropyLoss`/`NLLLoss`;
- single-layer `nn.RNN` and `nn.LSTM` with sequence-first and batch-first
  layouts, optional hidden/cell states, and PyTorch parameter names;
- safetensors state-dict interchange with `Module:save_safetensors` and
  `Module:load_safetensors`, including prefix stripping;
- batched `Tensor:index_select_batch` backed by one native C call;
- fused softmax/log-softmax over arbitrary dimensions via a contiguous layout
  move;
- `luatorch-0.8.0-1.rockspec`, `make install`, and `scripts/install.sh`.

### Changed

- `optimizer.lr` mirrors the first parameter group after each step;
- `nn.Softmax`/`nn.LogSoftmax` documentation now covers arbitrary dimensions.

### Tests

- 295 dependency-free tests.

## [0.7.0] — 2026-11-16

- per-tensor-method profiler and release polish;
- direct `from_blob` and fixed Clang build.
