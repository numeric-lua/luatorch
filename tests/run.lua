--
-- luatorch test runner.
--
--   luajit tests/run.lua            # run everything
--   luajit tests/run.lua basic math # run selected files
--
-- Test files are plain scripts that call test("name", function() ... end).
--
local root = arg and arg[0] and arg[0]:match("^(.*)/tests/[^/]+$") or "."
package.path = root .. "/lua/?.lua;" .. root .. "/lua/?/init.lua;" .. package.path

local torch = require("torch")

local passed, failed = 0, 0
local failures = {}
local current_file = "?"
local show_progress = true

function test(name, fn)
  local ok, err = pcall(fn)
  if ok then
    passed = passed + 1
    if show_progress then
      io.write(".")
      io.flush()
    end
  else
    failed = failed + 1
    failures[#failures + 1] = string.format("[%s] %s\n  %s",
      current_file, name, tostring(err):gsub("\n", "\n  "))
    if show_progress then
      io.write("F")
      io.flush()
    end
  end
end

local function describe(value)
  if type(value) == "table" then
    local parts = {}
    for i = 1, #value do
      parts[i] = describe(value[i])
    end
    return "{" .. table.concat(parts, ", ") .. "}"
  end
  return tostring(value)
end

local function compare(actual, expected, tolerance, path)
  path = path or "value"
  if type(expected) == "table" then
    if type(actual) ~= "table" then
      error(string.format("%s: expected a table, got %s", path, type(actual)), 0)
    end
    local count = 0
    for key, value in pairs(expected) do
      count = count + 1
      compare(actual[key], value, tolerance,
        path .. "[" .. tostring(key) .. "]")
    end
    for key in pairs(actual) do
      if expected[key] == nil then
        error(string.format("%s[%s]: unexpected extra value", path, tostring(key)), 0)
      end
    end
    if count == 0 and next(actual) ~= nil then
      error(path .. ": expected an empty table", 0)
    end
    return
  end
  if type(expected) == "number" and type(actual) == "number" then
    if math.abs(actual - expected) > tolerance then
      error(string.format("%s: expected %.9g, got %.9g (tolerance %.3g)",
        path, expected, actual, tolerance), 0)
    end
    return
  end
  if actual ~= expected then
    error(string.format("%s: expected %s, got %s",
      path, tostring(expected), tostring(actual)), 0)
  end
end

function assert_eq(actual, expected, message)
  local ok, err = pcall(compare, actual, expected, 0, "value")
  if not ok then
    error((message or "assert_eq failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_near(actual, expected, tolerance, message)
  tolerance = tolerance or 1e-5
  local ok, err = pcall(compare, actual, expected, tolerance, "value")
  if not ok then
    error((message or "assert_near failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_true(value, message)
  if not value then
    error(message or "expected a truthy value", 2)
  end
end

function assert_false(value, message)
  if value then
    error(message or "expected a falsy value", 2)
  end
end

function assert_error(fn, substring)
  local ok, err = pcall(fn)
  if ok then
    error("expected an error" ..
      (substring and (" containing '" .. substring .. "'") or ""), 2)
  end
  local message = tostring(err)
  if substring and not message:find(substring, 1, true) then
    error(string.format("error '%s' does not contain '%s'", message, substring), 2)
  end
end

function assert_tensor(actual, expected, tolerance, message)
  assert_true(torch.is_tensor(actual), message or "expected a Tensor")
  local ok, err = pcall(compare, actual:totable(), expected, tolerance or 1e-5, "tensor")
  if not ok then
    error((message or "assert_tensor failed") .. "\n  " .. tostring(err), 2)
  end
end

function assert_shape(tensor, expected, message)
  assert_eq(tensor:sizes(), expected, message or "unexpected tensor shape")
end

function assert_dtype(tensor, expected, message)
  assert_eq(tensor:dtype(), expected, message or "unexpected tensor dtype")
end

-- deterministic random state for the whole suite
torch.manual_seed(1234)

local requested = {}
for i = 1, #arg do
  requested[#requested + 1] = arg[i]
end

local files = {
  "test_basic.lua",
  "test_import_globals.lua",
  "test_repl.lua",
  "test_pretty_print.lua",
  "test_gradcheck.lua",
  "test_autograd_grad.lua",
  "test_autograd_functional.lua",
  "test_autograd_hessian.lua",
  "test_autograd_schedulers.lua",
  "test_autograd_state.lua",
  "test_repl_fuzz.lua",
  "test_math.lua",
  "test_shape.lua",
  "test_reductions.lua",
  "test_tensor_extra.lua",
  "test_tensor_bulk.lua",
  "test_dtype_predicates.lua",
  "test_creation_extra.lua",
  "test_windows.lua",
  "test_api_misc.lua",
  "test_api_compat.lua",
  "test_pytorch_parity.lua",
  "test_blob.lua",
  "test_fuse.lua",
  "test_fusetrain.lua",
  "test_fusereduce.lua",
  "test_linalg.lua",
  "test_fft.lua",
  "test_empty_nan.lua",
  "test_complex.lua",
  "test_forward_ad.lua",
  "test_serialization_complex.lua",
  "test_eig.lua",
  "test_linalg_helpers.lua",
  "test_linalg_api.lua",
  "test_linalg_triangular.lua",
  "test_linalg_build.lua",
  "test_elementwise_extra.lua",
  "test_math_extra.lua",
  "test_unary_extra.lua",
  "test_activations.lua",
  "test_utils_extra.lua",
  "test_sequence_extra.lua",
  "test_split_extra.lua",
  "test_linalg_construction.lua",
  "test_reduce_extra.lua",
  "test_numeric_extra.lua",
  "test_unary_aliases.lua",
  "test_shape_extra.lua",
  "test_dim_ops.lua",
  "test_dim_ops2.lua",
  "test_flip_extra.lua",
  "test_index_ops.lua",
  "test_math_aliases2.lua",
  "test_elementwise_aliases.lua",
  "test_trig_aliases.lua",
  "test_more_math_aliases.lua",
  "test_round_aliases.lua",
  "test_activation_aliases.lua",
  "test_more_aliases2.lua",
  "test_loss_aliases.lua",
  "test_loss_aliases2.lua",
  "test_losses_unfold.lua",
  "test_loss_modules_extra.lua",
  "test_max_unpool.lua",
  "test_misc_aliases.lua",
  "test_compare_aliases.lua",
  "test_compare_ops.lua",
  "test_logical_aliases.lua",
  "test_tensor_meta_aliases.lua",
  "test_layout_autograd_aliases.lua",
  "test_runtime_aliases.lua",
  "test_meta_aliases2.lua",
  "test_arith_aliases.lua",
  "test_inplace_aliases.lua",
  "test_inplace_fill_aliases.lua",
  "test_inplace_unary.lua",
  "test_inplace_exp_aliases.lua",
  "test_inplace_inverse_trig.lua",
  "test_inplace_rounding.lua",
  "test_inplace_special.lua",
  "test_inplace_more.lua",
  "test_inplace_activations.lua",
  "test_inplace_activations2.lua",
  "test_inplace_clamp_aliases.lua",
  "test_inplace_more2.lua",
  "test_stats_extra.lua",
  "test_nan_reduce_extra.lua",
  "test_binary_extra.lua",
  "test_activation2.lua",
  "test_special_extra.lua",
  "test_special2.lua",
  "test_special3.lua",
  "test_special4.lua",
  "test_bessel_extra.lua",
  "test_polynomials_extra.lua",
  "test_polynomials_extra2.lua",
  "test_blas_extra.lua",
  "test_namespace_extra.lua",
  "test_distributions.lua",
  "test_distributions_api.lua",
  "test_distributions_extra.lua",
  "test_distributions_more.lua",
  "test_distributions_continuous.lua",
  "test_distributions_discrete.lua",
  "test_distributions_extra2.lua",
  "test_kl_divergence_more.lua",
  "test_distributions_multivariate.lua",
  "test_distributions_cdf.lua",
  "test_distributions_icdf.lua",
  "test_distributions_icdf2.lua",
  "test_distributions_icdf3.lua",
  "test_distributions_discrete_cdf.lua",
  "test_distributions_moments.lua",
  "test_distributions_moments2.lua",
  "test_backends_flags.lua",
  "test_swa_utils.lua",
  "test_backends_sdp.lua",
  "test_ctc_loss.lua",
  "test_state_hooks_stateless.lua",
  "test_nadam_parametrize.lua",
  "test_padding_extra3d.lua",
  "test_sync_lazy_instance.lua",
  "test_functional_extra4.lua",
  "test_bilinear_shrink.lua",
  "test_relaxed_distributions.lua",
  "test_linalg_aliases_blockdiag.lua",
  "test_legacy_linalg2.lua",
  "test_legacy_linalg3.lua",
  "test_lapack_aliases.lua",
  "test_default_type_flags.lua",
  "test_arc_trapezoid.lua",
  "test_gradient_namespaces.lua",
  "test_gradient_nd.lua",
  "test_data_helpers.lua",
  "test_beta_functions.lua",
  "test_transformed_distribution.lua",
  "test_transforms_more.lua",
  "test_iterable_dataloader.lua",
  "test_mixture_same_family.lua",
  "test_global_module_hooks.lua",
  "test_transforms_extra.lua",
  "test_creation_integer_helpers.lua",
  "test_adaptive_log_softmax.lua",
  "test_lkj_cholesky.lua",
  "test_parametrizations_utils.lua",
  "test_grad_modes_hooks.lua",
  "test_fractional_pooling.lua",
  "test_kl_more.lua",
  "test_state_dict_args.lua",
  "test_multihead_attention_functional.lua",
  "test_dataset_wrappers.lua",
  "test_gumbel_kl_printoptions.lua",
  "test_load_state_dict_assign.lua",
  "test_tensor_math_methods.lua",
  "test_tensor_methods_more.lua",
  "test_logdet_cond_methods.lua",
  "test_toplevel_nn_aliases.lua",
  "test_toplevel_nn_aliases2.lua",
  "test_toplevel_nn_aliases3.lua",
  "test_toplevel_nn_aliases4.lua",
  "test_toplevel_nn_aliases5.lua",
  "test_toplevel_nn_aliases6.lua",
  "test_toplevel_nn_aliases7.lua",
  "test_tensor_utils_more.lua",
  "test_sparse_adam.lua",
  "test_prune.lua",
  "test_autograd_prune_more.lua",
  "test_tensor_special_methods.lua",
  "test_tensor_distances.lua",
  "test_tensor_layout_methods.lua",
  "test_sample_shapes_skip_init.lua",
  "test_distribution_sample_shapes2.lua",
  "test_covariance_sample_shapes.lua",
  "test_tensor_reverse_ops.lua",
  "test_tensor_fft_methods.lua",
  "test_tensor_fft_methods2.lua",
  "test_tensor_hermitian_fft_methods.lua",
  "test_tensor_fft_methods3.lua",
  "test_complex_helpers.lua",
  "test_tensor_misc_methods.lua",
  "test_random_namespace.lua",
  "test_toplevel_nn_aliases8.lua",
  "test_tensor_matmul_methods.lua",
  "test_complex_conj_helpers.lua",
  "test_toplevel_activation_aliases.lua",
  "test_toplevel_pad_aliases.lua",
  "test_pad_functional_aliases.lua",
  "test_toplevel_activation_pad_more.lua",
  "test_init_normal_predicates.lua",
  "test_norm_polar_helpers.lua",
  "test_tensor_real_stft_methods.lua",
  "test_tensor_special_polynomials.lua",
  "test_tensor_chebyshev_polynomials.lua",
  "test_tensor_bessel_methods.lua",
  "test_tensor_special_methods2.lua",
  "test_tensor_arc_methods.lua",
  "test_tensor_arithmetic_aliases.lua",
  "test_tensor_stats_calculus_methods.lua",
  "test_toplevel_arithmetic_aliases.lua",
  "test_modf_bitwise.lua",
  "test_bitwise_more.lua",
  "test_bitwise_inplace.lua",
  "test_toplevel_linalg_col2im.lua",
  "test_toplevel_linalg_more.lua",
  "test_tensor_signal_methods.lua",
  "test_tensor_random_methods.lua",
  "test_tensor_distribution_methods.lua",
  "test_pad_functional_more.lua",
  "test_tensor_random_memory_more.lua",
  "test_global_backward_hooks.lua",
  "test_tensor_module_helpers.lua",
  "test_tensor_predicate_alias_methods.lua",
  "test_rms_pool_aliases.lua",
  "test_aliases_pool_attention_prune.lua",
  "test_transforms_wishart_mixture.lua",
  "test_lowrank_svd_pca.lua",
  "test_qr_lapack_aliases.lua",
  "test_tensor_qr_lu_factor_methods.lua",
  "test_linalg_ex_aliases.lua",
  "test_tensor_matrix_transpose_casts.lua",
  "test_hyperbolic_inverse_methods.lua",
  "test_clip_fix_sgn_truediv.lua",
  "test_tensor_matmul_inplace_methods.lua",
  "test_tensor_more_inplace_ops.lua",
  "test_arc_hyperbolic_hypot_inplace.lua",
  "test_eigh_householder_inv_helpers.lua",
  "test_tensor_more_inplace_unary.lua",
  "test_tensor_more_inplace_unary2.lua",
  "test_tensor_special_inplace_more.lua",
  "test_toplevel_logical_inplace.lua",
  "test_logistic_straight_rmul.lua",
  "test_mha_functional_options.lua",
  "test_searchsorted_scatter_reduce.lua",
  "test_optimizer_step_hooks.lua",
  "test_optimizer_state_hooks.lua",
  "test_rsample_methods.lua",
  "test_rsample_methods_more.lua",
  "test_rsample_methods_more2.lua",
  "test_distribution_shape_fixes.lua",
  "test_rsample_methods_more3.lua",
  "test_categorical_shape_sampling.lua",
  "test_unsafe_split_index_reduce.lua",
  "test_rsample_methods_more4.lua",
  "test_gpd_invgamma_constraints.lua",
  "test_register_kl_constraints_extra.lua",
  "test_constraints_combinators.lua",
  "test_constraints_matrix_checks.lua",
  "test_distribution_expand_methods.lua",
  "test_distribution_expand_methods2.lua",
  "test_distribution_expand_methods3.lua",
  "test_distribution_expand_methods4.lua",
  "test_distribution_expand_methods5.lua",
  "test_distribution_expand_methods6.lua",
  "test_distribution_expand_methods7.lua",
  "test_distribution_support_batch_shape.lua",
  "test_distribution_support_batch_shape2.lua",
  "test_distribution_support_batch_shape3.lua",
  "test_distribution_support_batch_shape4.lua",
  "test_distribution_support_batch_shape5.lua",
  "test_distribution_support_batch_shape6.lua",
  "test_distribution_support_batch_shape7.lua",
  "test_distribution_support_batch_shape8.lua",
  "test_distribution_batch_shape_broadcast.lua",
  "test_transformed_distribution_metadata.lua",
  "test_distribution_enumerate_support.lua",
  "test_distribution_survival_functions.lua",
  "test_distribution_survival_functions2.lua",
  "test_distribution_survival_functions3.lua",
  "test_distribution_survival_functions4.lua",
  "test_distribution_survival_functions5.lua",
  "test_distribution_entropy_stddev_more.lua",
  "test_distribution_variance_stddev_more.lua",
  "test_distribution_more_moments_entropy.lua",
  "test_distribution_stddev_more.lua",
  "test_distribution_stddev_more2.lua",
  "test_distribution_expand_entropy_more.lua",
  "test_tensor_inplace_shape_methods.lua",
  "test_distribution_categorical_moments_rademacher.lua",
  "test_distribution_categorical_cdf_rademacher_wishart.lua",
  "test_tensor_storage_and_dense_methods.lua",
  "test_tensor_storage_wrapper.lua",
  "test_distribution_categorical_batched_cdf_lkj.lua",
  "test_distribution_utils.lua",
  "test_tensor_len_tril_utils.lua",
  "test_functional_adaptive_indices_linear_ce.lua",
  "test_transforms_composed_extra.lua",
  "test_cdf_transform_utils_more.lua",
  "test_distribution_modes.lua",
  "test_distribution_modes2.lua",
  "test_distribution_modes3.lua",
  "test_distribution_modes4.lua",
  "test_distribution_modes5_functional_fractional.lua",
  "test_distribution_mode_mixture_cdf_inverse.lua",
  "test_distribution_modes6_enumerate.lua",
  "test_distribution_icdf_mode_logits.lua",
  "test_distribution_logits_more.lua",
  "test_distribution_logits_uniform_entropy_hook.lua",
  "test_transform_to_combinators_module_compile.lua",
  "test_functional_inplace_activations.lua",
  "test_global_flags.lua",
  "test_backends_extra.lua",
  "test_kl_divergence_extra.lua",
  "test_kl_divergence_extra2.lua",
  "test_random_extra.lua",
  "test_random.lua",
  "test_autograd.lua",
  "test_hooks.lua",
  "test_weight_norm.lua",
  "test_spectral_norm.lua",
  "test_nn.lua",
  "test_nn_extra.lua",
  "test_nn_activation.lua",
  "test_nn_activation2.lua",
  "test_nn_activation3.lua",
  "test_nn_init_extra.lua",
  "test_nn_shape.lua",
  "test_functional_activation.lua",
  "test_functional_extra2.lua",
  "test_nn_padding.lua",
  "test_nn_padding2.lua",
  "test_pad.lua",
  "test_unfold_as_strided.lua",
  "test_interpolate.lua",
  "test_nn_pooling_extra.lua",
  "test_nn_modules_extra.lua",
  "test_nn_utils_containers.lua",
  "test_module_tree.lua",
  "test_module_accessors.lua",
  "test_module_dtypes.lua",
  "test_module_extra.lua",
  "test_lazy_modules.lua",
  "test_conv_nd.lua",
  "test_conv_transpose3d_lazy.lua",
  "test_dropout_extra.lua",
  "test_dropout_functional.lua",
  "test_dropout_aliases.lua",
  "test_pooling_functional.lua",
  "test_functional_norm.lua",
  "test_functional_extra3.lua",
  "test_functional_grid.lua",
  "test_fft_hermitian.lua",
  "test_max_pool_indices.lua",
  "test_maxpool_modules_indices.lua",
  "test_pixel_shuffle_ops.lua",
  "test_pool3d_extra.lua",
  "test_pool3d_ops.lua",
  "test_reduce_aliases2.lua",
  "test_nn_normalization_extra.lua",
  "test_nn_quickwins.lua",
  "test_attention.lua",
  "test_distance_extra.lua",
  "test_loss_extra.lua",
  "test_loss_extra2.lua",
  "test_optim.lua",
  "test_optim_extra.lua",
  "test_amp.lua",
  "test_fold.lua",
  "test_dataloader_checkpoint.lua",
  "test_transforms.lua",
  "test_checkpoint_pt.lua",
  "test_rnn_cells.lua",
  "test_adamax_adadelta.lua",
  "test_rprop.lua",
  "test_module_utils.lua",
  "test_metrics.lua",
  "test_fuse_math.lua",
  "test_fuse_diagnostics.lua",
  "test_concat_dataset.lua",
  "test_embedding_bag.lua",
  "test_linalg_namespace.lua",
  "test_fuse_multi.lua",
  "test_fuse_epilogue.lua",
  "test_perf_controls.lua",
  "test_fft_nd.lua",
  "test_devices.lua",
  "test_signal_windows.lua",
  "test_fftshift.lua",
  "test_rfft2.lua",
  "test_rfftn.lua",
  "test_stft.lua",
  "test_spectrogram.lua",
  "test_onecycle.lua",
  "test_resample.lua",
  "test_asgd.lua",
  "test_polynomial_lr.lua",
  "test_ranking_metrics.lua",
  "test_lbfgs.lua",
  "test_radam.lua",
  "test_fuse_fallback_audit.lua",
  "test_tensor_memory.lua",
  "test_serialization_version.lua",
  "test_serialization_security.lua",
  "test_serialization_fuzz.lua",
  "test_fuse_phase4_close.lua",
  "test_cpu_device_semantics.lua",
  "test_grad_contexts.lua",
  "test_version_metadata.lua",
  "test_griffin_lim.lua",
  "test_optim_large.lua",
  "test_schedulers_extra.lua",
  "test_optim_state_dict.lua",
  "test_data.lua",
  "test_data_samplers.lua",
  "test_luafun.lua",
  "test_io.lua",
  "test_print.lua",
  "test_einsum.lua",
  "test_float16.lua",
  "test_predicates.lua",
  "test_docs.lua",
  "test_profiler.lua",
  "test_errors.lua",
  "test_combinations.lua",
  "test_scatter_index_ops.lua",
  "test_index_fill_masked.lua",
  "test_index_add_nextafter.lua",
  "test_inplace_index_ops.lua",
  "test_index_put.lua",
  "test_index_put_mask.lua",
  "test_scatter_structural.lua",
  "test_put_split.lua",
  "test_reduce_ops.lua",
  "test_complex_api.lua",
  "test_histogram.lua",
  "test_isin_scale.lua",
  "test_compare_edges.lua",
  "test_utils_api.lua",
  "test_unary_wrappers.lua",
  "test_functional_ops.lua",
  "test_special_aliases.lua",
  "test_special_more_aliases.lua",
  "test_special_bessel.lua",
  "test_tensor_parity_slice.lua",
  "test_transformer.lua",
}

print("luatorch " .. torch.version .. " - " .. root)

local started = os.clock()
for _, file in ipairs(files) do
  local short = file:gsub("^test_", ""):gsub("%.lua$", "")
  local selected = #requested == 0
  for _, name in ipairs(requested) do
    if short == name or file == name then
      selected = true
    end
  end
  if selected then
    current_file = file
    if show_progress then
      io.write("\n" .. string.format("%-22s ", short))
      io.flush()
    end
    local path = root .. "/tests/" .. file
    local chunk, load_error = loadfile(path)
    if not chunk then
      failed = failed + 1
      failures[#failures + 1] = file .. ": " .. tostring(load_error)
    else
      local ok, run_error = pcall(chunk)
      if not ok then
        failed = failed + 1
        failures[#failures + 1] = file .. ": " .. tostring(run_error)
      end
    end
  end
end

if show_progress then
  io.write("\n")
end

local elapsed = os.clock() - started
print(string.format("\n%d passed, %d failed in %.2fs", passed, failed, elapsed))

if #failures > 0 then
  print("\nFAILURES")
  for i, failure in ipairs(failures) do
    print(string.format("\n%d) %s", i, failure))
  end
  os.exit(1)
end
