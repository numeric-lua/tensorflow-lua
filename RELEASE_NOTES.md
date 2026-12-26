# tensorflow-lua 3.4.0

Native LuaJIT bindings for the TensorFlow C API.

3.4.0 is an additive feature release over 3.3.0:

- **Top-level aliases.** `tf.bias_add`, `tf.moments`, `tf.lrn`,
  `tf.embedding_lookup`, and `tf.crelu`; `tf.log_sigmoid`,
  `tf.sigmoid_cross_entropy_with_logits`,
  `tf.softmax_cross_entropy_with_logits`,
  `tf.sparse_softmax_cross_entropy_with_logits`, and
  `tf.weighted_cross_entropy_with_logits`; `tf.sigmoid`, `tf.tanh`,
  `tf.leaky_relu`, `tf.softsign`, and `tf.hard_sigmoid`; `tf.avg_pool`,
  `tf.max_pool`, `tf.avg_pool3d`, `tf.max_pool3d`, and
  `tf.max_pool_with_argmax`; `tf.conv1d`, `tf.conv3d`, `tf.separable_conv2d`,
  `tf.ctc_loss`, and `tf.nce_loss`; `tf.avg_pool_grad`, `tf.max_pool_grad`,
  `tf.conv2d_backprop_input`, `tf.conv2d_backprop_filter`, and
  `tf.fused_batch_norm`; `tf.compute_average_loss`, `tf.batch_normalization`,
  `tf.fused_batch_norm_v3`, `tf.fused_batch_norm_grad`, and
  `tf.avg_pool3d_grad`; `tf.depthwise_conv2d_backprop_input`,
  `tf.depthwise_conv2d_backprop_filter`, `tf.max_pool3d_grad`,
  `tf.max_pool_grad_grad`, and `tf.max_pool3d_grad_grad`;
  `tf.ctc_greedy_decoder`, `tf.ctc_beam_search_decoder`,
  `tf.sampled_softmax_loss`, `tf.conv3d_transpose`, and
  `tf.conv3d_backprop_filter`; `tf.hard_swish`, `tf.log_poisson_loss`,
  `tf.max_pool_grad_grad_v2`, `tf.mish`, and `tf.swish`;
- **Metric aliases.** `tf.metrics.binary_cross_entropy`,
  `categorical_cross_entropy`, `sigmoid_cross_entropy`,
  `softmax_cross_entropy`, and `sparse_categorical_cross_entropy`;
  `tf.metrics.binary_focal_cross_entropy`,
  `categorical_focal_cross_entropy`, `sparse_categorical_focal_cross_entropy`,
  `softmax_cross_entropy_with_logits`, and `sparse_softmax_cross_entropy`;
- **Random, sort, and shape ops.** `tf.truncated_normal`,
  `tf.parameterized_truncated_normal`, eager
  `Context:truncated_normal`/`parameterized_truncated_normal`, and
  `tf.layers.truncated_normal`; `tf.searchsorted`, `tf.lower_bound`,
  `tf.upper_bound`, eager counterparts, and `tf.layers.searchsorted`;
  `tf.meshgrid`, `tf.unravel_index`, eager counterparts, and
  `tf.layers.meshgrid`; `tf.count_nonzero`, `tf.zero_fraction`, eager
  counterparts, and `tf.layers.zero_fraction`; `tf.broadcast_args`,
  `tf.broadcast_dynamic_shape`, eager counterparts, and
  `tf.layers.broadcast_args`/`broadcast_dynamic_shape`;
  `tf.stateless_random_get_key_counter`,
  `tf.stateless_random_get_key_counter_alg`, `tf.stateless_random_get_alg`,
  and eager counterparts;
- **Schedules and padding.** `tf.schedules.linear_decay`,
  `triangular_learning_rate`, `triangular2_learning_rate`,
  `warmup_constant`, and `exponential_decay_with_warmup`;
  `tf.pad_constant`, `tf.mirror_pad`, eager counterparts, and
  `tf.layers.pad_constant`/`mirror_pad`;
- **Namespace tables.** `tf.math`, `tf.linalg`, `tf.strings`, `tf.random`, and
  `tf.audio`; `tf.bitwise`, `tf.quantization`, `tf.dtypes`,
  `tf.math.special`, and `tf.random.stateless`;
- **Sparse ops.** `tf.sparse_to_dense`, `tf.sparse_reduce_sum`, eager
  counterparts, and `tf.layers.sparse_to_dense`; `tf.sparse_reduce_max`, eager
  `Context:sparse_reduce_max`, `tf.layers.sparse_reduce_sum`/`sparse_reduce_max`,
  and `tf.sparse` namespace; `tf.sparse_fill_empty_rows`, eager/layer
  counterparts, and `tf.sparse_reduce_sum_sparse`/`sparse_reduce_max_sparse`;
  eager and layer `sparse_reduce_sum_sparse`/`sparse_reduce_max_sparse`
  wrappers and expanded `tf.sparse` namespace; `tf.sparse_softmax`,
  `tf.sparse_reshape`, eager counterparts, `tf.layers.sparse_softmax`, and
  additional `tf.sparse` entries; `tf.sparse_add`, `tf.sparse_reorder`, eager
  counterparts, and `tf.layers.sparse_reorder`; `tf.sparse_dense_cwise_add`,
  `tf.sparse_dense_cwise_mul`, `tf.sparse_slice`, and eager counterparts;
- 702 dependency-free tests.

# tensorflow-lua 3.3.0

Native LuaJIT bindings for the TensorFlow C API.

3.3.0 is an additive feature release over 3.2.0:

- **Math and linalg aliases.** `tf.layers.xlogy`, `xdivy`, `xlog1py`,
  `next_after`, `divide_no_nan`, `matmul`, `tensordot`, `outer`, `trace`,
  `diag`, `matrix_transpose`, `matrix_determinant`, `matrix_inverse`,
  `cholesky`, `qr`, `matrix_solve`, `matrix_solve_ls`, `cholesky_solve`,
  `matrix_triangular_solve`, `matrix_power`, `svd`, `lu`, `eig`, `eigvals`,
  `self_adjoint_eig`, `matrix_rank`, `pinv`, `logdet`, `slogdet`,
  `global_norm`, `matrix_diag_part`, `matrix_set_diag`, `matrix_band_part`,
  `tridiagonal_solve`, `tridiagonal_matmul`, `matrix_diag`,
  `matrix_logarithm`, `matrix_square_root`, `matrix_exponential`,
  `log_matrix_determinant`, `banded_triangular_solve`;
- **Segment and reduction ops.** `tf.layers.segment_sum`, `segment_mean`,
  `segment_min`, `segment_max`, `segment_prod`, `sparse_segment_sum`,
  `sparse_segment_mean`, `sparse_segment_sqrt_n`, `unsorted_segment_sum`,
  `unsorted_segment_prod`, `unsorted_segment_min`, `unsorted_segment_max`,
  `sparse_segment_*_with_num_segments`, `reduce_prod`, `reduce_stddev`,
  `reduce_logsumexp`, `reduce_all`, `reduce_any`, `moments`, `l2_loss`,
  `compute_average_loss`, `lrn`, `embedding_lookup`;
- **Quantization and random.** `tf.layers.quantize`, `dequantize`,
  `fake_quant_with_min_max_args`, `fake_quant_with_min_max_vars`,
  `fake_quant_with_min_max_vars_per_channel`, `random_uniform`, `random_normal`,
  `random_shuffle`, `random_gamma`, `random_poisson`, `stateless_uniform`,
  `stateless_normal`, `stateless_random_uniform_full_int`,
  `stateless_random_gamma`, `stateless_random_poisson`,
  `stateless_random_binomial`, `stateless_truncated_normal`, `stateless_shuffle`,
  `bincount`, `unique_with_counts`;
- **Image ops.** `tf.layers.image_transform`, `image_translate`, `image_scale`,
  `image_rotate`, `scale_and_translate`, `extract_glimpse`, `draw_bounding_boxes`,
  `sample_distorted_bounding_box`, `non_max_suppression_overlaps`,
  `resize_with_pad`, `rot90`, `central_crop`, `flip_left_right`, `flip_up_down`,
  `transpose_image`, `rgb_to_hsv`, `hsv_to_rgb`, `adjust_jpeg_quality`,
  `per_image_standardization`, `encode_jpeg_variable_quality`, `encode_png`,
  `decode_png`, `encode_jpeg`, `decode_jpeg`, `decode_image`,
  `tf.image.decode_gif`, `tf.image.decode_bmp`,
  `tf.image.decode_and_crop_jpeg`, `tf.image.extract_jpeg_shape`,
  `resize_bilinear`, `resize_nearest_neighbor`, `resize_bicubic`, `resize_area`,
  `resize_with_crop_or_pad`, `resize_bilinear_grad`,
  `resize_nearest_neighbor_grad`, `crop_and_resize_grad_image`,
  `crop_and_resize_grad_boxes`, plus eager `Context` counterparts;
- **Windows, IO, and strings.** `tf.layers.hann_window`, `hamming_window`,
  `kaiser_window`, `bartlett_window`, `blackman_window`, `gaussian_window`,
  `bartlett_hann_window`, `bohman_window`, `nuttall_window`, `flat_top_window`,
  `vorbis_window`, `encode_base64`, `decode_base64`, `read_file`, `write_file`,
  `matching_files`, `string_split`, `bytes_split`, `unicode_split`,
  `unicode_transcode`, `string_to_hash_bucket`,
  `tf.io.serialize_tensor`, `tf.io.parse_tensor`, `spectrogram`, `power_to_db`,
  `amplitude_to_db`;
- **Boolean, bitwise, and utility ops.** `tf.layers.is_non_decreasing`,
  `is_strictly_increasing`, `floor_mod`, `reciprocal_no_nan`,
  `cumulative_logsumexp`, `tf.atan2`, `squared_difference`, `rint`,
  `tf.floor_div`, `tf.truncate_div`, `tf.truncate_mod`,
  `tf.bucketize`, `tf.bitcast`, `tf.approximate_equal`, `tf.identity_n`,
  `tf.prevent_gradient`, `tf.bias_add_grad`, `tf.leaky_relu_grad`,
  `tf.selu_grad`, `tf.layers.bias_add`, `log_sigmoid`, `div`, `complex_tensor`,
  `tf.layers.add_n`, `complex_abs`, `conj`, `real`, `imag`, `roll`, `unstack`,
  `ensure_shape`, `nextafter`, `cross`, `argsort`, `invert_permutation`, `norm`,
  `diag_part`, `vecmat`, `batch_matmul`, `matvec`, `broadcast_to`,
  `reverse_sequence`, `tensor_scatter_nd_add`, `tensor_scatter_nd_sub`,
  `tensor_scatter_nd_min`, `tensor_scatter_nd_max`, `batch_to_space_nd`,
  `space_to_batch_nd`, `concat`, `einsum`, `zeros`, `ones`;
- **Losses, metrics, and training ops.** `tf.layers.sigmoid_cross_entropy_with_logits`,
  `softmax_cross_entropy_with_logits`, `sparse_softmax_cross_entropy_with_logits`,
  `log_poisson_loss`, `weighted_cross_entropy_with_logits`,
  `tf.metrics.binary_crossentropy`, `categorical_crossentropy`,
  `sparse_categorical_crossentropy`, `kullback_leibler_divergence`,
  `false_negative_rate`, `positive_predictive_value`, `false_discovery_rate`,
  `true_negative_rate`, `false_omission_rate`, `critical_success_index`,
  `positive_likelihood_ratio`, `negative_likelihood_ratio`,
  `diagnostic_odds_ratio`, `fowlkes_mallows_index`, `prevalence`,
  `true_positives`, `false_positives`, `true_negatives`, `false_negatives`,
  `total`, `binary_focal_crossentropy`, `categorical_focal_crossentropy`,
  `sparse_categorical_focal_crossentropy`, `cosine_distance`,
  `sparse_categorical_hinge`, `softmax_crossentropy`,
  `softmax_crossentropy_with_logits`, `sparse_softmax_crossentropy`,
  `sigmoid_crossentropy`, `kl_divergence`, `quantile_loss`,
  `macro_precision`, `macro_recall`, `macro_f1`, `micro_precision`,
  `micro_recall`, `micro_f1`, plus `tf.losses.quantile_loss`;
- **Gradients, convolutions, pooling, and CTC.** Activation gradients
  (`tf.relu_grad`, `relu6_grad`, `elu_grad`, `softplus_grad`, `tanh_grad`,
  `sigmoid_grad`, `softsign_grad`, `rsqrt_grad`, `sqrt_grad`,
  `reciprocal_grad` with `tf.layers` and eager forms), `tf.layers.avg_pool_grad`,
  `max_pool_grad`, `avg_pool3d_grad`, `max_pool3d_grad`, `max_pool_with_argmax`,
  `conv2d_backprop_input`, `conv2d_backprop_filter`,
  `depthwise_conv2d_backprop_input`, `depthwise_conv2d_backprop_filter`,
  `conv3d_backprop_filter`, `fused_batch_norm`, `fused_batch_norm_v3`,
  `fused_batch_norm_grad`, `conv3d_transpose`, `ctc_loss`, `top_k`, `nce_loss`,
  `sampled_softmax_loss`, `ctc_greedy_decoder`, `ctc_beam_search_decoder`,
  `tf.conv2d_transpose`, `tf.conv2d`, `tf.depthwise_conv2d`,
  `tf.cholesky_grad`;
- **Eager math, reductions, and special ops.** Eager `Context:sin`, `cos`,
  `acos`, `asin`, `atan`, `tan`, `relu_grad`, `relu6_grad`, `elu_grad`,
  `softplus_grad`, `tanh_grad`, `sigmoid_grad`, `softsign_grad`, `rsqrt_grad`,
  `sqrt_grad`, `reciprocal_grad`, `bias_add_grad`, `leaky_relu_grad`,
  `selu_grad`, `floor_div`, `truncate_div`, `truncate_mod`, `squared_difference`,
  `atan2`, `decode_and_crop_jpeg`, `complex_tensor`, `string_to_hash_bucket`,
  `serialize_tensor`, `parse_tensor`, `bitcast`, `approximate_equal`,
  `identity_n`, `prevent_gradient`, `eigh`, `eigvalsh`, `stateless_shuffle`,
  `bucketize`;
- **Eigen, pool gradients, and misc ops.** `tf.eigh`, `tf.eigvalsh`,
  `tf.layers.eigh`, `tf.layers.eigvalsh`, `tf.nn.max_pool_grad_grad`,
  `tf.nn.max_pool_grad_grad_v2`, `tf.nn.max_pool3d_grad_grad`,
  `tf.layers.max_pool_grad_grad`, `tf.layers.max_pool3d_grad_grad`,
  `tf.layers.avg_pool`/`max_pool`, `tf.layers.bitcast`, `approximate_equal`,
  `identity_n`, `prevent_gradient`;
- **Top-level activation aliases.** `tf.softmax`, `tf.log_softmax`, `tf.relu`,
  `tf.relu6`, `tf.elu`, `tf.selu`, `tf.gelu`, `tf.softplus`, `tf.dropout`,
  `tf.l2_loss`;
- 647 dependency-free tests.

# tensorflow-lua 3.2.0

Native LuaJIT bindings for the TensorFlow C API.

3.2.0 is an additive feature release over 3.1.0:

- **Signal processing.** `tf.signal.spectrogram`, `power_to_db`,
  `amplitude_to_db`, `log_mel_spectrogram`, and `mfccs`, plus eager
  `Context` equivalents.
- **Datasets.** `Dataset:filter_map`, `map_batches`, `split_at`, `head`, and
  `tail`; `TensorDataset:repeat_times`, `skip`, `head`, `tail`, and `split`.
- **Metrics and losses.** `tf.metrics.cosine_similarity`,
  `mean_pairwise_squared_error`, `logcosh`, `sigmoid_focal_cross_entropy`, and
  `contrastive_loss`; `tf.losses.categorical_cross_entropy`,
  `binary_focal_cross_entropy`, `sparse_categorical_cross_entropy`,
  `sigmoid_cross_entropy`, and `kl_divergence`.
- **Quantization.** `tf.quantize`, `dequantize`, `fake_quant_with_min_max_args`,
  `fake_quant_with_min_max_vars`, and the per-channel variant, with eager
  equivalents.
- **IO.** `tf.io.read_file`, `write_file`, `matching_files`, `encode_base64`,
  and `decode_base64`, plus eager file and image helpers.
- **Debugging.** `tf.debugging.assert_equal`, `assert_near`, `assert_positive`,
  `assert_non_negative`, `assert_less`, `assert_greater`, `assert_less_equal`,
  `assert_rank`, `assert_shapes`, and `assert_integer`, plus eager forms.
- **Convolutions, pooling, and training ops.** `tf.nn.conv1d`, `conv3d`,
  `conv3d_transpose`, `max_pool3d`, and `avg_pool3d`, plus 2-D/3-D gradient
  ops, `fused_batch_norm`/`_v3`/`_grad`, `ctc_loss`/`ctc_greedy_decoder`/
  `ctc_beam_search_decoder`, and `nce_loss`/`sampled_softmax_loss`.
- **String and shape helpers.** `tf.unicode_script`,
  `unicode_decode_with_offsets`, `unsorted_segment_join`, `tf.rank`,
  `tf.size`, and `tf.ensure_shape`, plus `tf.layers.string_length`, `substr`,
  `string_join`, `regex_replace`, `as_string`, `string_lower`, `string_upper`,
  `string_strip`, `reduce_join`, `ngrams`, `string_format`, `string_to_number`,
  `string_to_hash_bucket_fast`, `unicode_encode`, `unicode_decode`, and
  `regex_full_match`/`string_to_hash_bucket_strong`.
- **Stateless random.** `tf.stateless_random_binomial`,
  `stateless_truncated_normal`, and `stateless_shuffle`.
- **`tf.layers` building blocks.** Activations (`relu`, `relu6`, `leaky_relu`,
  `elu`, `selu`, `softplus`, `swish`, `mish`, `hard_sigmoid`, `hard_swish`),
  normalization (`group_normalization`, `instance_normalization`,
  `local_response_normalization`, `rms_normalization`,
  `weight_normalization`, `spectral_normalization`), regularizers, and
  parameter helpers (`bias`, `scale_parameter`, `center`).
- **`tf.layers` tensor ops.** Reductions, indexing (`argmax`, `argmin`,
  `cumsum`, `cumprod`, `sort`), shape ops (`expand_dims`, `squeeze`,
  `transpose`, `split`, `stack`, `tile`, `gather`, `one_hot`, `pad`,
  `reverse`, `rank`, `size`), constructors (`range`, `linspace`, `eye`,
  `fill`, `zeros_like`, `ones_like`), masking, image geometry (crops, flips,
  adjustments, resizes, non-max suppression), slicing/scatter, and FFT ops.
- **Complex and FFT ops.** `tf.complex_tensor`, `tf.conj`, `tf.complex_abs`,
  eager `Context:complex`/`conj`, and `tf.layers.fft`, `ifft`, `fft2d`,
  `ifft2d`, `fft3d`, `ifft3d`, `irfft`, `irfft2d`, `ifftshift`, and `angle`.
- **Bitwise ops.** `tf.bitwise_and`, `bitwise_or`, `bitwise_xor`,
  `left_shift`, `right_shift`, and `invert`, with eager and `tf.layers`
  equivalents.
- **Math and special functions.** Hyperbolic and inverse-trig wrappers
  (`sinh`, `cosh`, `asinh`, `acosh`, `atanh`), additional trig/rounding
  helpers (`sin`, `cos`, `tan`, `acos`, `asin`, `atan`, `round`, `rsqrt`,
  `reciprocal`, `square`, `log1p`, `expm1`), and special functions (`lbeta`,
  `lgamma`, `digamma`, `erfinv`, `ndtri`, `zeta`, `igamma`, `igammac`,
  `polygamma`, `betainc`, Bessel family).
- 542 dependency-free tests.

# tensorflow-lua 3.1.0

Native LuaJIT bindings for the TensorFlow C API.

3.1.0 is an additive feature release over 3.0.0:

- **1-D convolutions.** `tf.layers.depthwise_conv1d`,
  `tf.layers.separable_conv1d`, `tf.layers.conv1d_transpose`, plus eager
  depthwise/separable `Context` equivalents.
- **Eager math and losses.** `nextafter`, `lbeta`, `monotonic`, `log_sigmoid`,
  moments, NN loss helpers, LRN/lookup/softmax cross-entropy.
- **Images.** JPEG coding, crops, flips, adjustments, random image operations.
- **Datasets.** `padded_batch`, `cardinality`, `unbatch`, `zip`, `window`,
  `from_table`, `shard`, generator/enumerate filters, `skip`, `concatenate`,
  `flat_map`, `cache`, and `prefetch`.
- 462 tests passing.

# tensorflow-lua 3.0.0

Native LuaJIT bindings for the TensorFlow C API.

3.0.0 is the first major release since 2.0.0 and the first release after
v2.8.0. It consolidates the 2.9.0 cycle — 424 commits prepared as 2.9.0 but
never tagged or published — and marks the API-stability milestone for the
documented surface built across the 2.x line. The major number is a
stability/milestone statement, not a breaking API redesign: no documented API
was removed, renamed, or given a new required argument in this release.

## Highlights

- **Graph and eager coverage.** Graph operations and eager `Context`
  equivalents expanded across math, linear algebra, FFT, image, signal,
  string, random, segment, and sparse-segment families, including matrix
  decompositions, PNG/JPEG codecs, audio spectrograms, window functions,
  non-max suppression, and stateless random ops.
- **Training.** Seven optimizers join the trainer (`amsgrad`, `nadam`, `radam`,
  `lion`, `yogi`, `lamb`, `lookahead`), with decoupled `weight_decay` across
  the existing optimizers, exponential moving averages, gradient accumulation,
  precomputed-gradient application, clipping helpers, additional callbacks,
  and native learning-rate schedules.
- **Layers and metrics.** Zero-padding, cropping, upsampling, noise/dropout,
  merge, global-pool, identity, and scale layers arrived alongside more than
  thirty metrics covering error, ranking, classification, and probabilistic
  evaluation.
- **Graph introspection.** `Graph:node_def`/`op_def`, `version_def`,
  `attribute_proto`, `debug_string`, `version_info`, function metadata, and
  `tf.registered_ops` expose graph metadata that previously required C.
- **Checkpointing.** `tf.checkpoint_metadata` reports dtype, shape, and byte
  size per variable; `tf.load_checkpoint` validates portable checkpoint tensor
  shapes; `Saver` exposes metadata and rejects missing or duplicate variable
  names.
- **Losses and ops.** Fifteen loss functions, scalar-tensor attribute decoding,
  `top_k`/`in_top_k`, scatter/boolean-mask/depth-space ops, `batch_dims` for
  gather, and `transpose_a`/`transpose_b` for `tf.matmul`.
- **GraphDef import.** `default_device`, `uniquify_names`, `uniquify_prefix`,
  and the related prefix options control imported graph placement and naming.

The complete addition list is in the
[changelog](https://github.com/numeric-lua/tensorflow-lua/blob/v3.0.0/CHANGELOG.md).

## Why 3.0.0

The 2.9.0 line was prepared but never released: it has no Git tag, GitHub
Release, or LuaRocks artifact. Its planned work ships here as 3.0.0, which also
sets the compatibility baseline for the next major cycle. Treat 3.0.0 as the
successor to 2.8.0, not to an installable 2.9.0.

## Compatibility and migration

- **No documented API removals.** Every function documented for 2.8.0 remains
  documented in 3.0.0. The documented surface is a superset; `tf.matmul` only
  gained an optional trailing `opts` table. Code that uses documented 2.8.0
  APIs should run unchanged after the version pin is updated.
- **No 2.9.0 artifact to migrate from.** Replace any reference to `2.9.0` or
  `tensorflow-lua-2.9.0-1.rockspec` with `3.0.0` and
  `tensorflow-lua-3.0.0-1.rockspec`.
- **Stricter runtime validation.** Two existing paths now reject malformed
  input instead of proceeding: `tf.load_checkpoint` checks portable checkpoint
  tensor shapes, and `Saver` rejects duplicate or missing variable names.
  Code with valid checkpoints is unaffected.
- **Stability policy.** Per
  [docs/stability.md](https://github.com/numeric-lua/tensorflow-lua/blob/v3.0.0/docs/stability.md),
  future 3.x minor releases add APIs without removing documented functions;
  removals require a new major version and a deprecation cycle. The
  experimental `tf.eager` surface remains experimental and may change in minor
  releases.
- **Platform requirements are unchanged.** LuaJIT 2.1 on Linux x86-64 with
  libtensorflow 2.16.2, 2.18.0, or 2.18.1; no new mandatory Lua rocks.

## Verification

- 447 dependency-free tests;
- full suite run against the checkout's libtensorflow 2.18.0;
- `./scripts/lint.sh` reports 0 errors;
- `./scripts/package.sh tensorflow-lua-3.0.0-1.rockspec` installs the versioned
  rock into a fresh tree;
- CI matrix remains Ubuntu 22.04/24.04 with libtensorflow 2.16.2/2.18.0/2.18.1.

## Limits

Linux x86-64 CPU; no GPU placement; no official SavedModel export; composed
Conv3D is slower than a fused kernel. libtensorflow 2.19/2.20 are unsupported
because Google stopped publishing Linux x86-64 C archives after 2.18.

## Install

```sh
./scripts/fetch_libtensorflow.sh
./scripts/test.sh
luarocks --lua-version=5.1 make tensorflow-lua-3.0.0-1.rockspec
```
