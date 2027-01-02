# Changelog

## Unreleased

### Added

- Sparse layer wrappers: `tf.layers.sparse_reshape`, `sparse_add`,
  `sparse_slice`, `sparse_dense_cwise_add`, and `sparse_dense_cwise_mul`.
- `tf.sparse_tensor_dense_matmul`, `tf.sparse_tensor_dense_add`, eager
  counterparts, and `tf.sparse_concat`.
- Eager `Context:sparse_concat`, sparse matmul/add/concat layer wrappers, and
  `tf.sparse_dense_cwise_div` APIs.
- `tf.sparse_matmul`, eager/layer counterparts, `tf.sparse_slice_grad`, and
  eager `Context:sparse_slice_grad`.
- `tf.layers.count_nonzero`, `lower_bound`, `upper_bound`, `unravel_index`,
  and `sparse_slice_grad`.
- `tf.layers.parameterized_truncated_normal`, `max_pool_grad_grad_v2`,
  `stateless_random_get_key_counter`, `stateless_random_get_key_counter_alg`,
  and `stateless_random_get_alg`.
- `Dataset:get`, `first`, `last`, `for_each`, and `reduce`.
- `Dataset:collect`, `any`, `all`, `find`, and `count`.
- `tf.dense_bincount`, `tf.unique_v2`, `tf.unique_with_counts_v2`, eager
  counterparts, and `tf.layers.dense_bincount`.
- Eager `Context:fused_batch_norm_grad`, `tf.layers.unique_v2`/
  `unique_with_counts_v2`, and `tf.schedules.r_sqrt_decay`/`noam_schedule`.
- `tf.histogram_fixed_width`, eager/layer counterparts,
  `tf.schedules.polynomial_decay_with_warmup`, and
  `tf.schedules.exponential_decay_restarts`.
- `tf.metrics.hamming_loss`, `zero_one_loss`, `binary_confusion_matrix`,
  `multiclass_confusion_matrix`, `top_k_categorical_accuracy`, and
  `sparse_top_k_categorical_accuracy`.
- `tf.metrics.weighted_precision`, `weighted_recall`, `weighted_f1`,
  `false_omission_rate`, and `threat_score`.
- `tf.rfft3d`, `tf.irfft3d`, eager counterparts, and `tf.layers.rfft3d`/
  `irfft3d`.
- `tf.fftnd`, `tf.ifftnd`, eager counterparts, and `tf.layers.fftnd`/
  `ifftnd` (implemented by composing per-axis FFTs with transposes, since the
  bundled library has no `FFTND` kernel).
- `tf.stft`, `tf.inverse_stft`, eager counterparts, `tf.layers.stft`/
  `inverse_stft`, and `tf.signal` entries (static rank-2 framing/overlap-add).
- `tf.signal.hz_to_mel`, `mel_to_hz`, `hz_to_mels`, `mels_to_hz`, and
  `window_values`.
- `tf.losses.dice`, `tf.losses.tversky`,
  `tf.losses.categorical_generalized_cross_entropy`, and matching
  `tf.metrics` aliases.
- `tf.static_regex_full_match`, `tf.static_regex_replace`, eager counterparts,
  and layer wrappers.
- `Sequential:layer_count`, `get_layer`, `pop_layer`, `set_learning_rate`,
  and `get_learning_rate`.
- `tf.rgb_to_yiq`, `tf.yiq_to_rgb`, `tf.rgb_to_yuv`, `tf.yuv_to_rgb`,
  eager counterparts, layer wrappers, and `tf.image`/top-level entries.
- `tf.rgba_to_rgb`, `tf.rgb_to_rgba`, `tf.convert_image_dtype`, eager
  counterparts, layer wrappers, and `tf.image`/top-level entries.
- `Tensor:reshape`, `Tensor:flatten`, `Tensor:take`, `Tensor:concat_rows`, and
  `Tensor:equals`.
- `tf.sparse_add_grad`, `tf.sparse_fill_empty_rows_grad`,
  `tf.sparse_segment_sum_grad`, `tf.sparse_segment_mean_grad`,
  `tf.sparse_segment_sqrt_n_grad`, eager counterparts, and `tf.sparse` entries.
- `tf.sparse_segment_sum_grad_v2`, `tf.sparse_segment_mean_grad_v2`,
  `tf.sparse_segment_sqrt_n_grad_v2`, eager/layer counterparts, and
  `tf.sparse` entries.
- `tf.layers.sparse_add_grad`, `sparse_fill_empty_rows_grad`,
  `sparse_segment_sum_grad`, `sparse_segment_mean_grad`, and
  `sparse_segment_sqrt_n_grad`.
- `tf.sparse_bincount`, `tf.sparse_count_sparse_output`, eager counterparts,
  `tf.layers.sparse_bincount`, and `tf.sparse` entries.
- `tf.sparse_sparse_minimum`, `tf.sparse_sparse_maximum`,
  `tf.string_split_v2`, eager/layer counterparts, and namespace entries.
- `tf.dense_count_sparse_output`, `tf.random_index_shuffle`, eager
  counterparts, `tf.layers.dense_count_sparse_output`, and namespace entries.
- `tf.random_uniform_int`, `tf.stateless_random_uniform_int`, eager
  counterparts, `tf.layers.random_uniform_int`, and namespace entries.
- `tf.random_gamma_grad`, `tf.stateless_multinomial`, eager counterparts,
  layer wrappers, and namespace entries.
- `tf.stateless_random_uniform_v2`, `tf.stateless_random_normal_v2`,
  `tf.stateless_random_truncated_normal_v2`,
  `tf.stateless_random_uniform_full_int_v2`, `tf.stateless_random_gamma_v3`,
  eager counterparts, and namespace entries.
- `tf.tensor_strided_slice_update`, `tf.decode_padded_raw`, eager/layer
  counterparts, and `tf.io` entries.
- `tf.resize_bicubic_grad`, `tf.scale_and_translate_grad`, eager/layer
  counterparts, and `tf.image`/top-level entries.
- `tf.layers.random_index_shuffle`, `sparse_count_sparse_output`,
  `stateless_random_uniform_int`, `stateless_random_uniform_v2`,
  `stateless_random_normal_v2`, `stateless_random_truncated_normal_v2`,
  `stateless_random_uniform_full_int_v2`, and `stateless_random_gamma_v3`.
- `tf.mirror_pad_grad`, `tf.inv_grad`, eager/layer counterparts, and namespace
  entries.
- `tf.conjugate_transpose`, `tf.population_count`, `tf.list_diff`,
  `tf.igamma_grad_a`, `tf.dawsn`, and eager/layer counterparts.
- `tf.dynamic_partition`, `tf.dynamic_stitch`, `tf.fingerprint`, eager/layer
  counterparts, and `tf.parallel_concat` (axis-0 concat composition).
- `tf.expint`, `tf.fresnel_cos`, `tf.fresnel_sin`, `tf.spence`, `tf.lrn_grad`,
  and eager/layer counterparts.
- `tf.quantize_and_dequantize_v4`, `tf.quantize_and_dequantize_v4_grad`,
  eager/layer counterparts, and `tf.quantization` entry.
- `tf.quantize_and_dequantize_v3`,
  `tf.fake_quant_with_min_max_args_gradient`,
  `tf.fake_quant_with_min_max_vars_gradient`,
  `tf.fake_quant_with_min_max_vars_per_channel_gradient`, and eager/layer
  counterparts.
- `tf.decode_compressed`, `tf.decode_json_example`, eager/layer counterparts,
  and `tf.io` entries.
- `tf.data_format_dim_map`, `tf.data_format_vec_permute`, `tf.euclidean_norm`,
  `tf.tile_grad`, `tf.check_numerics_v2`, and eager/layer counterparts.
- `tf.accumulate_n_v2`, `tf.mfcc`, eager/layer counterparts, and
  `tf.signal.mfcc` entry.
- `tf.quantize_and_dequantize_v2`, `tf.layers.inv_grad`, and
  `tf.layers.quantize_and_dequantize_v4_grad`.
- `tf.dilation2d`, `tf.dilation2d_backprop_input`,
  `tf.dilation2d_backprop_filter`, and eager/layer counterparts.

### Tests

- 813 dependency-free tests.

## [3.4.0] — 2026-12-26

### Added

- top-level aliases `tf.bias_add`, `tf.moments`, `tf.lrn`,
  `tf.embedding_lookup`, and `tf.crelu`.
- top-level aliases `tf.log_sigmoid`, `tf.sigmoid_cross_entropy_with_logits`,
  `tf.softmax_cross_entropy_with_logits`,
  `tf.sparse_softmax_cross_entropy_with_logits`, and
  `tf.weighted_cross_entropy_with_logits`.
- top-level aliases `tf.sigmoid`, `tf.tanh`, `tf.leaky_relu`, `tf.softsign`,
  and `tf.hard_sigmoid`.
- top-level aliases `tf.avg_pool`, `tf.max_pool`, `tf.avg_pool3d`,
  `tf.max_pool3d`, and `tf.max_pool_with_argmax`.
- top-level aliases `tf.conv1d`, `tf.conv3d`, `tf.separable_conv2d`,
  `tf.ctc_loss`, and `tf.nce_loss`.
- top-level aliases `tf.avg_pool_grad`, `tf.max_pool_grad`,
  `tf.conv2d_backprop_input`, `tf.conv2d_backprop_filter`, and
  `tf.fused_batch_norm`.
- top-level aliases `tf.compute_average_loss`, `tf.batch_normalization`,
  `tf.fused_batch_norm_v3`, `tf.fused_batch_norm_grad`, and
  `tf.avg_pool3d_grad`.
- top-level aliases `tf.depthwise_conv2d_backprop_input`,
  `tf.depthwise_conv2d_backprop_filter`, `tf.max_pool3d_grad`,
  `tf.max_pool_grad_grad`, and `tf.max_pool3d_grad_grad`.
- top-level aliases `tf.ctc_greedy_decoder`, `tf.ctc_beam_search_decoder`,
  `tf.sampled_softmax_loss`, `tf.conv3d_transpose`, and
  `tf.conv3d_backprop_filter`.
- top-level aliases `tf.hard_swish`, `tf.log_poisson_loss`,
  `tf.max_pool_grad_grad_v2`, `tf.mish`, and `tf.swish`.
- `tf.metrics.binary_cross_entropy`, `categorical_cross_entropy`,
  `sigmoid_cross_entropy`, `softmax_cross_entropy`, and
  `sparse_categorical_cross_entropy` aliases.
- `tf.metrics.binary_focal_cross_entropy`,
  `categorical_focal_cross_entropy`,
  `sparse_categorical_focal_cross_entropy`,
  `softmax_cross_entropy_with_logits`, and `sparse_softmax_cross_entropy`.
- `tf.truncated_normal`, `tf.parameterized_truncated_normal`, eager
  `Context:truncated_normal`/`parameterized_truncated_normal`, and
  `tf.layers.truncated_normal`.
- `tf.searchsorted`, `tf.lower_bound`, `tf.upper_bound`, eager counterparts,
  and `tf.layers.searchsorted`.
- `tf.meshgrid`, `tf.unravel_index`, eager counterparts, and
  `tf.layers.meshgrid`.
- `tf.schedules.linear_decay`, `triangular_learning_rate`,
  `triangular2_learning_rate`, `warmup_constant`, and
  `exponential_decay_with_warmup`.
- `tf.count_nonzero`, `tf.zero_fraction`, eager counterparts, and
  `tf.layers.zero_fraction`.
- `tf.broadcast_args`, `tf.broadcast_dynamic_shape`, eager counterparts, and
  `tf.layers.broadcast_args`/`broadcast_dynamic_shape`.
- `tf.stateless_random_get_key_counter`,
  `tf.stateless_random_get_key_counter_alg`, `tf.stateless_random_get_alg`,
  and eager counterparts.
- `tf.pad_constant`, `tf.mirror_pad`, eager counterparts, and
  `tf.layers.pad_constant`/`mirror_pad`.
- `tf.math`, `tf.linalg`, `tf.strings`, `tf.random`, and `tf.audio` namespace
  tables.
- `tf.bitwise`, `tf.quantization`, `tf.dtypes`, `tf.math.special`, and
  `tf.random.stateless` namespace tables.
- `tf.sparse_to_dense`, `tf.sparse_reduce_sum`, eager counterparts, and
  `tf.layers.sparse_to_dense`.
- `tf.sparse_reduce_max`, eager `Context:sparse_reduce_max`,
  `tf.layers.sparse_reduce_sum`/`sparse_reduce_max`, and `tf.sparse` namespace.
- `tf.sparse_fill_empty_rows`, eager/layer counterparts, and
  `tf.sparse_reduce_sum_sparse`/`sparse_reduce_max_sparse`.
- Eager and layer `sparse_reduce_sum_sparse`/`sparse_reduce_max_sparse`
  wrappers and expanded `tf.sparse` namespace.
- `tf.sparse_softmax`, `tf.sparse_reshape`, eager counterparts,
  `tf.layers.sparse_softmax`, and additional `tf.sparse` entries.
- `tf.sparse_add`, `tf.sparse_reorder`, eager counterparts, and
  `tf.layers.sparse_reorder`.
- `tf.sparse_dense_cwise_add`, `tf.sparse_dense_cwise_mul`, `tf.sparse_slice`,
  and eager counterparts.

### Tests

- 702 dependency-free tests.

## [3.3.0] — 2026-12-23

### Added

- `tf.layers.xlogy`, `xdivy`, `xlog1py`, `next_after`, and `divide_no_nan`.
- `tf.layers.matmul`, `tensordot`, `outer`, `trace`, and `diag`.
- `tf.layers.matrix_transpose`, `matrix_determinant`, `matrix_inverse`,
  `cholesky`, and `qr`.
- `tf.layers.matrix_solve`, `matrix_solve_ls`, `cholesky_solve`,
  `matrix_triangular_solve`, and `matrix_power`.
- `tf.layers.svd`, `lu`, `eig`, `eigvals`, and `self_adjoint_eig`.
- `tf.layers.matrix_rank`, `pinv`, `logdet`, `slogdet`, and `global_norm`.
- `tf.layers.matrix_diag_part`, `matrix_set_diag`, `matrix_band_part`,
  `tridiagonal_solve`, and `tridiagonal_matmul`.
- `tf.layers.segment_sum`, `segment_mean`, `segment_min`, `segment_max`, and
  `segment_prod`.
- `tf.layers.sparse_segment_sum`, `sparse_segment_mean`,
  `sparse_segment_sqrt_n`, `unsorted_segment_sum`, and
  `unsorted_segment_prod`.
- `tf.layers.unsorted_segment_min`, `unsorted_segment_max`,
  `sparse_segment_sum_with_num_segments`,
  `sparse_segment_mean_with_num_segments`, and
  `sparse_segment_sqrt_n_with_num_segments`.
- `tf.layers.reduce_prod`, `reduce_stddev`, `reduce_logsumexp`, `reduce_all`,
  and `reduce_any`.
- `tf.layers.quantize`, `dequantize`, `fake_quant_with_min_max_args`,
  `fake_quant_with_min_max_vars`, and
  `fake_quant_with_min_max_vars_per_channel`.
- `tf.layers.random_uniform`, `random_normal`, `random_shuffle`,
  `random_gamma`, and `random_poisson`.
- `tf.layers.stateless_uniform`, `stateless_normal`,
  `stateless_random_uniform_full_int`, `stateless_random_gamma`, and
  `stateless_random_poisson`.
- `tf.layers.image_transform`, `image_translate`, `image_scale`,
  `image_rotate`, and `scale_and_translate`.
- `tf.layers.extract_glimpse`, `draw_bounding_boxes`,
  `sample_distorted_bounding_box`, `non_max_suppression_overlaps`, and
  `resize_with_pad`.
- `tf.layers.rot90`, `central_crop`, `flip_left_right`, `flip_up_down`, and
  `transpose_image`.
- `tf.layers.rgb_to_hsv`, `hsv_to_rgb`, `adjust_jpeg_quality`,
  `per_image_standardization`, and `encode_jpeg_variable_quality`.
- `tf.layers.is_non_decreasing`, `is_strictly_increasing`, `floor_mod`,
  `reciprocal_no_nan`, and `cumulative_logsumexp`.
- `tf.layers.stateless_random_binomial`, `stateless_truncated_normal`,
  `stateless_shuffle`, `bincount`, and `unique_with_counts`.
- `tf.layers.matrix_diag`, `matrix_logarithm`, `matrix_square_root`,
  `matrix_exponential`, and `log_matrix_determinant`.
- `tf.layers.hann_window`, `hamming_window`, `kaiser_window`,
  `bartlett_window`, and `blackman_window`.
- `tf.layers.gaussian_window`, `bartlett_hann_window`, `bohman_window`,
  `nuttall_window`, and `flat_top_window`.
- `tf.layers.encode_base64`, `decode_base64`, `read_file`, `write_file`, and
  `matching_files`.
- `tf.atan2`, eager `Context:atan2`, and `tf.layers.rint`, `squared_difference`,
  `atan2`.
- `tf.layers.encode_png`, `decode_png`, `encode_jpeg`, `decode_jpeg`, and
  `decode_image`.
- `tf.layers.sigmoid_cross_entropy_with_logits`,
  `softmax_cross_entropy_with_logits`,
  `sparse_softmax_cross_entropy_with_logits`, `log_poisson_loss`, and
  `weighted_cross_entropy_with_logits`.
- `tf.layers.spectrogram`, `power_to_db`, `amplitude_to_db`, `vorbis_window`,
  and `string_split`.
- `tf.layers.moments`, `embedding_lookup`, `l2_loss`,
  `compute_average_loss`, and `lrn`.
- `tf.bucketize` and `tf.layers.bytes_split`, `unicode_split`,
  `random_brightness`, `random_contrast`, and `bucketize`.
- `tf.floor_div`, `tf.truncate_div`, `tf.truncate_mod`, and eager
  `Context:floor_div`/`truncate_div`/`truncate_mod`.
- `tf.layers.floor_div`, `truncate_div`, `truncate_mod`, `crelu`, and eager
  `Context:squared_difference`.
- activation gradient ops/layers: `tf.relu_grad`, `tf.relu6_grad`,
  `tf.elu_grad`, `tf.softplus_grad`, `tf.tanh_grad`, and `tf.layers`
  counterparts.
- `tf.sigmoid_grad`, `tf.softsign_grad`, `tf.rsqrt_grad`, `tf.sqrt_grad`,
  `tf.reciprocal_grad`, and `tf.layers` counterparts.
- `tf.layers.avg_pool_grad`, `max_pool_grad`, `avg_pool3d_grad`,
  `max_pool3d_grad`, and `max_pool_with_argmax`.
- `tf.layers.conv2d_backprop_input`, `conv2d_backprop_filter`,
  `depthwise_conv2d_backprop_input`, `depthwise_conv2d_backprop_filter`, and
  `conv3d_backprop_filter`.
- `tf.layers.fused_batch_norm`, `fused_batch_norm_v3`, `fused_batch_norm_grad`,
  `conv3d_transpose`, and `ctc_loss`.
- `tf.layers.top_k`, `nce_loss`, `sampled_softmax_loss`,
  `ctc_greedy_decoder`, and `ctc_beam_search_decoder`.
- eager `Context:relu_grad`, `relu6_grad`, `elu_grad`, `softplus_grad`, and
  `tanh_grad`.
- eager `Context:sigmoid_grad`, `softsign_grad`, `rsqrt_grad`, `sqrt_grad`,
  and `reciprocal_grad`.
- `tf.bias_add_grad`, `tf.leaky_relu_grad`, `tf.selu_grad`, and eager
  `Context:bias_add_grad`/`leaky_relu_grad`/`selu_grad`.
- eager `Context:sin`, `cos`, `acos`, `asin`, and `atan`.
- eager `Context:tan`, `stateless_shuffle`, `bucketize`, and
  `tf.layers.bias_add_grad`/`leaky_relu_grad`.
- `tf.image.decode_gif`, `tf.image.extract_jpeg_shape`, eager
  `Context:decode_gif`/`extract_jpeg_shape`, and `tf.layers.decode_gif`.
- `tf.image.decode_bmp`, `tf.image.decode_and_crop_jpeg`, eager
  `Context:decode_bmp`, and `tf.layers.decode_bmp`/`extract_jpeg_shape`.
- `tf.layers.add_n`, `complex_abs`, `conj`, `real`, and `imag`.
- `tf.layers.roll`, `unstack`, `ensure_shape`, `nextafter`, and `cross`.
- `tf.layers.argsort`, `invert_permutation`, `norm`, `diag_part`, and `vecmat`.
- `tf.layers.batch_matmul`, `matvec`, `broadcast_to`, `reverse_sequence`, and
  `tensor_scatter_nd_add`.
- `tf.layers.batch_to_space_nd`, `space_to_batch_nd`, `tensor_scatter_nd_sub`,
  `tensor_scatter_nd_min`, and `tensor_scatter_nd_max`.
- `tf.layers.concat`, `einsum`, `unicode_transcode`, `zeros`, and `ones`.
- `tf.layers.bias_add`, `log_sigmoid`, `selu_grad`, `div`, and `complex_tensor`.
- `tf.string_to_hash_bucket`, `tf.layers.string_to_hash_bucket`, eager
  `Context:string_to_hash_bucket`/`decode_and_crop_jpeg`/`complex_tensor`.
- `tf.io.serialize_tensor`, `tf.io.parse_tensor`, eager
  `Context:serialize_tensor`/`parse_tensor`, and `tf.layers.serialize_tensor`.
- `tf.bitcast`, `tf.approximate_equal`, `tf.identity_n`,
  `tf.prevent_gradient`, and `tf.layers.parse_tensor`.
- eager `Context:bitcast`, `approximate_equal`, `identity_n`,
  `prevent_gradient`, and `tf.layers.avg_pool`/`max_pool`.
- `tf.metrics.binary_crossentropy`, `categorical_crossentropy`,
  `sparse_categorical_crossentropy`, `kullback_leibler_divergence`, and
  `false_negative_rate`.
- `tf.metrics.positive_predictive_value`, `false_discovery_rate`,
  `true_negative_rate`, `false_omission_rate`, and `critical_success_index`.
- `tf.metrics.positive_likelihood_ratio`, `negative_likelihood_ratio`,
  `diagnostic_odds_ratio`, `fowlkes_mallows_index`, and `prevalence`.
- `tf.metrics.true_positives`, `false_positives`, `true_negatives`,
  `false_negatives`, and `total`.
- `tf.eigh`, `tf.eigvalsh`, eager `Context:eigh`/`eigvalsh`, and
  `tf.layers.eigh`.
- `tf.metrics.binary_focal_crossentropy`, `categorical_focal_crossentropy`,
  `sparse_categorical_focal_crossentropy`, `cosine_distance`, and
  `sparse_categorical_hinge`.
- `tf.metrics.softmax_crossentropy`, `softmax_crossentropy_with_logits`,
  `sparse_softmax_crossentropy`, `sigmoid_crossentropy`, and
  `kl_divergence`.
- `tf.banded_triangular_solve`, eager `Context:banded_triangular_solve`,
  `tf.layers.banded_triangular_solve`, `tf.losses.quantile_loss`, and
  `tf.metrics.quantile_loss`.
- `tf.metrics.macro_precision`, `macro_recall`, `macro_f1`,
  `micro_precision`, `micro_recall`, and `micro_f1`.
- `tf.layers.resize_bilinear`, `resize_nearest_neighbor`, `resize_bicubic`,
  `resize_area`, and `resize_with_crop_or_pad`.
- `tf.image.resize_bilinear_grad`, `tf.image.resize_nearest_neighbor_grad`,
  eager counterparts, and `tf.layers.resize_bilinear_grad`/
  `resize_nearest_neighbor_grad`.
- `tf.image.crop_and_resize_grad_image`, `tf.image.crop_and_resize_grad_boxes`,
  eager counterparts, and `tf.layers.crop_and_resize_grad_image`/
  `crop_and_resize_grad_boxes`.
- `tf.conv2d_transpose`, eager `Context:conv2d_transpose`, and top-level
  `tf.conv2d`/`tf.depthwise_conv2d` aliases.
- `tf.cholesky_grad`, eager `Context:cholesky_grad`,
  `tf.layers.cholesky_grad`, `tf.nn.max_pool_grad_grad`, and eager
  `Context:max_pool_grad_grad`.
- `tf.nn.max_pool_grad_grad_v2`, `tf.nn.max_pool3d_grad_grad`, eager
  counterparts, and `tf.layers.max_pool_grad_grad`/`max_pool3d_grad_grad`.
- top-level activation aliases `tf.softmax`, `tf.log_softmax`, `tf.relu`,
  `tf.relu6`, and `tf.elu`.
- `tf.layers.bitcast`, `approximate_equal`, `eigvalsh`, `identity_n`, and
  `prevent_gradient`.
- top-level aliases `tf.selu`, `tf.gelu`, `tf.softplus`, `tf.dropout`, and
  `tf.l2_loss`.

### Tests

- 647 dependency-free tests.

## [3.2.0] — 2026-12-15

### Added

- `tf.signal.spectrogram`, `tf.signal.power_to_db`,
  `tf.signal.amplitude_to_db`, `tf.signal.log_mel_spectrogram`, and
  `tf.signal.mfccs`, plus eager `Context:spectrogram`, `power_to_db`,
  `amplitude_to_db`, `log_mel_spectrogram`, and `mfccs`.
- `Dataset:filter_map`, `Dataset:map_batches`, `Dataset:split_at`,
  `Dataset:head`, and `Dataset:tail`.
- `tf.metrics.cosine_similarity`, `tf.metrics.mean_pairwise_squared_error`,
  `tf.metrics.logcosh`, `tf.metrics.sigmoid_focal_cross_entropy`, and
  `tf.metrics.contrastive_loss`.
- `tf.quantize`, `tf.dequantize`, `tf.fake_quant_with_min_max_args`,
  `tf.fake_quant_with_min_max_vars`, and
  `tf.fake_quant_with_min_max_vars_per_channel`, plus eager
  `Context:quantize`, `dequantize`, `fake_quant_with_min_max_args`,
  `fake_quant_with_min_max_vars`, and
  `fake_quant_with_min_max_vars_per_channel`.
- `tf.io.read_file`, `tf.io.write_file`, `tf.io.matching_files`,
  `tf.io.encode_base64`, and `tf.io.decode_base64`, plus eager
  `Context:read_file`, `write_file`, `matching_files`, `random_hue`, and
  `random_jpeg_quality`.
- `tf.losses.categorical_cross_entropy`, `binary_focal_cross_entropy`,
  `sparse_categorical_cross_entropy`, `sigmoid_cross_entropy`, and
  `kl_divergence`.
- `tf.debugging.assert_equal`, `assert_near`, `assert_positive`,
  `assert_non_negative`, and `assert_less`.
- `tf.debugging.assert_greater`, `assert_less_equal`, `assert_rank`,
  `assert_shapes`, and `assert_integer`.
- eager `Context:assert_equal`, `assert_near`, `assert_positive`,
  `assert_non_negative`, and `assert_less`, plus eager type-list attributes.
- `tf.nn.conv1d`, `tf.nn.conv3d`, `tf.nn.conv3d_transpose`,
  `tf.nn.max_pool3d`, and `tf.nn.avg_pool3d`, plus eager `Context:conv1d`,
  `conv3d`, `conv3d_transpose`, `max_pool3d`, and `avg_pool3d`.
- `TensorDataset:repeat_times`, `skip`, `head`, `tail`, and `split`.
- `tf.unicode_script`, `tf.unicode_decode_with_offsets`,
  `tf.unsorted_segment_join`, and eager `Context:unicode_script` and
  `unicode_decode_with_offsets`.
- `tf.stateless_random_binomial`, `tf.stateless_truncated_normal`, and
  `tf.stateless_shuffle`, plus eager `Context:stateless_random_binomial` and
  `stateless_truncated_normal`.
- `tf.layers.bias`, `scale_parameter`, `center`, `rms_normalization`, and
  `instance_normalization`.
- `tf.layers.group_normalization`, `local_response_normalization`, `softmax`,
  `log_softmax`, and `gelu`.
- `tf.layers.l1_regularization`, `l2_regularization`, `elastic_net`,
  `orthogonal_regularization`, and `total_variation`.
- `tf.layers.relu`, `relu6`, `leaky_relu`, `elu`, and `selu`.
- `tf.layers.softplus`, `swish`, `mish`, `hard_sigmoid`, and `hard_swish`.
- `tf.nn.conv2d_backprop_input`, `conv2d_backprop_filter`,
  `depthwise_conv2d_backprop_input`, `depthwise_conv2d_backprop_filter`, and
  `max_pool_with_argmax`, plus eager equivalents.
- `tf.nn.conv3d_backprop_filter`, `avg_pool3d_grad`, `max_pool3d_grad`,
  `avg_pool_grad`, and `max_pool_grad`, plus eager equivalents.
- `tf.nn.fused_batch_norm`, `fused_batch_norm_v3`, and `fused_batch_norm_grad`,
  plus eager `Context:fused_batch_norm` and `fused_batch_norm_v3`.
- `tf.layers.weight_normalization`, `spectral_normalization`, and
  `batch_norm`/`layer_norm`/`group_norm` aliases.
- `tf.nn.ctc_loss`, `ctc_greedy_decoder`, `ctc_beam_search_decoder`,
  `nce_loss`, and `sampled_softmax_loss`, plus eager equivalents.
- `tf.layers.reduce_sum`, `reduce_mean`, `reduce_max`, `reduce_min`, and
  `reduce_variance`.
- `tf.layers.argmax`, `argmin`, `cumsum`, `cumprod`, and `sort`.
- `tf.layers.expand_dims`, `squeeze`, `transpose`, `split`, and `stack`.
- `tf.layers.tile`, `gather`, `one_hot`, `pad`, and `reverse`.
- `tf.layers.range`, `linspace`, `eye`, `fill`, and `zeros_like`.
- `tf.layers.ones_like`, `boolean_mask`, `where`, `unique`, and `in_top_k`.
- `tf.layers.sequence_mask`, `pad_to_bounding_box`, `crop_to_bounding_box`,
  `resize_bilinear`, and `resize_nearest_neighbor`.
- `tf.layers.random_crop`, `random_flip_left_right`, `random_flip_up_down`,
  `adjust_brightness`, and `adjust_contrast`.
- `tf.layers.random_hue`, `random_saturation`, `random_jpeg_quality`,
  `rgb_to_grayscale`, and `grayscale_to_rgb`.
- `tf.layers.adjust_gamma`, `adjust_hue`, `adjust_saturation`,
  `resize_bicubic`, and `resize_area`.
- `tf.layers.crop_and_resize`, `non_max_suppression`,
  `non_max_suppression_padded`, `non_max_suppression_with_scores`, and
  `combined_non_max_suppression`.
- `tf.layers.l2_normalize`, `clip_by_value`, `clip_by_norm`,
  `clip_by_global_norm`, and `clip_by_average_norm`.
- `tf.strided_slice` and `tf.layers.slice`, `strided_slice`, `gather_nd`,
  `scatter_nd`, and `tensor_scatter_nd_update`.
- `tf.layers.depth_to_space`, `space_to_depth`, `batch_to_space`,
  `space_to_batch`, and `extract_image_patches`.
- `tf.layers.rfft`, `rfft2d`, `fftshift`, `mfccs`, and `log_mel_spectrogram`.
- `tf.layers.audio_spectrogram`, `linear_to_mel_weight_matrix`,
  `mfccs_from_log_mel_spectrograms`, `encode_wav`, and `decode_wav`.
- `tf.complex_tensor`, `tf.conj`, `tf.complex_abs`, and eager
  `Context:complex`/`conj`.
- `tf.layers.fft`, `ifft`, `fft2d`, `ifft2d`, and `fft3d`.
- `tf.layers.ifft3d`, `irfft`, `irfft2d`, `ifftshift`, and `angle`.
- `tf.layers.lbeta`, `lgamma`, `digamma`, `erfinv`, and `ndtri`.
- `tf.layers.zeta`, `igamma`, `igammac`, `polygamma`, and `betainc`.
- `tf.layers.bessel_i0`, `bessel_i1`, `bessel_j0`, `bessel_j1`, and
  `bessel_y0`.
- `tf.layers.bessel_y1`, `bessel_k0`, `bessel_k1`, `bessel_i0e`, and
  `bessel_i1e`.
- `tf.layers.sigmoid`, `tanh`, `softsign`, `erf`, and `erfc`.
- `tf.layers.cast`, `stop_gradient`, `is_nan`, `is_inf`, and `is_finite`.
- `tf.layers.equal`, `not_equal`, `greater`, `less`, and `logical_and`.
- `tf.layers.greater_equal`, `less_equal`, `logical_or`, `logical_not`, and
  `logical_xor`.
- `tf.layers.divide`, `floor_divide`, `mod`, `pow`, and `negative`.
- `tf.layers.exp`, `log`, `sqrt`, `abs`, and `sign`.
- `tf.sin`, `tf.cos`, `tf.tan`, and `tf.layers.sin`, `cos`, `tan`, `floor`,
  `ceil`.
- `tf.layers.round`, `rsqrt`, `reciprocal`, `square`, and `log1p`.
- `tf.acos`, `tf.asin`, `tf.atan`, and `tf.layers.acos`, `asin`, `atan`,
  `sinh`, `cosh`.
- `tf.layers.asinh`, `acosh`, `atanh`, `expm1`, and `shape`.
- `tf.rank`, `tf.size`, `tf.ensure_shape`, and `tf.layers.rank`/`size`.
- eager `Context:shape`, `rank`, `size`, `ensure_shape`, and `shape_n`.
- `tf.bitwise_and`, `bitwise_or`, `bitwise_xor`, `left_shift`, and `invert`,
  plus eager equivalents and `tf.layers` wrappers.
- `tf.right_shift`, `tf.layers.right_shift`, eager `Context:right_shift`,
  `Context:strided_slice`, and `Context:complex_abs`.
- `tf.layers.bessel_k0e`/`bessel_k1e`, eager `Context:bessel_k0e`/`bessel_k1e`,
  and `Context:encode_jpeg_variable_quality`.
- `tf.layers.string_length`, `substr`, `string_join`, `regex_replace`, and
  `as_string`.
- `tf.layers.string_lower`, `string_upper`, `string_strip`, `reduce_join`, and
  `ngrams`.
- `tf.layers.string_format`, `string_to_number`,
  `string_to_hash_bucket_fast`, `unicode_encode`, and `unicode_decode`.
- `tf.layers.unicode_script`, `unicode_decode_with_offsets`,
  `unsorted_segment_join`, `regex_full_match`, and
  `string_to_hash_bucket_strong`.

### Tests

- 542 dependency-free tests.

## [3.1.0] — 2026-12-07

### Added

- 1-D convolution layers and eager ops: `tf.layers.depthwise_conv1d`,
  `tf.layers.separable_conv1d`, `tf.layers.conv1d_transpose`, and eager
  `Context:depthwise_conv1d`/`Context:separable_conv1d`;
- eager math: `nextafter`, `lbeta`, `monotonic`, `log_sigmoid`, and moments;
- eager NN/image helpers: loss and normalization ops, LRN, lookup, softmax
  cross-entropy, JPEG coding, crops, flips, adjustments, and random image ops;
- dataset composition: `padded_batch`, `cardinality`, `unbatch`, `zip`,
  `window`, `from_table`, `shard`, `while`-style filters, generators,
  `enumerate`, `skip`, `concatenate`, `flat_map`, `cache`, and `prefetch`;
- API docs and examples for the new convolution, math, image and data helpers.

## 3.0.0 — 2026-12-05

- decode scalar tensor attributes through `Graph:attribute` and include them in
  `Graph:attributes`;
- add `Graph:node_def`/`Graph:op_def` for exporting operation NodeDef and OpDef
  bytes, add `Graph:version_def`, `Graph:attribute_proto`, and
  `Graph:operation_device`/`Graph:all_inputs`;
- add `Graph:debug_string` for human-readable graph dumps, `Graph:version_info`
  for decoded version metadata, and decode reference dtypes in
  `Graph:operation_info`;
- add `tf.losses.log_loss`, `tf.losses.poisson`,
  `tf.losses.kullback_leibler_divergence`, `tf.losses.squared_hinge`, and
  `tf.losses.cosine_distance`;
- add `tf.losses.mean_pairwise_squared_error`, `tf.losses.logcosh`,
  `tf.losses.sigmoid_focal_cross_entropy`, `tf.losses.contrastive_loss`, and
  `tf.losses.sparse_categorical_hinge`;
- add `tf.losses.mean_absolute_percentage_error`,
  `tf.losses.mean_squared_logarithmic_error`,
  `tf.losses.categorical_focal_cross_entropy`,
  `tf.losses.sparse_categorical_focal_cross_entropy`, and
  `tf.losses.cosine_similarity`;
- add `tf.metrics.mean_absolute_error`, `tf.metrics.mean_squared_error`,
  `tf.metrics.top_k_accuracy`, `tf.metrics.binary_iou`, and
  `tf.metrics.cosine_proximity`;
- add `tf.metrics.true_positive_rate`, `tf.metrics.false_positive_rate`,
  `tf.metrics.specificity`, `tf.metrics.negative_predictive_value`, and
  `tf.metrics.mean_iou`;
- add `tf.metrics.mean_absolute_percentage_error`,
  `tf.metrics.mean_squared_logarithmic_error`, `tf.metrics.precision_at_k`,
  `tf.metrics.recall_at_k`, and `tf.metrics.cohen_kappa`;
- add `tf.metrics.categorical_accuracy`,
  `tf.metrics.sparse_categorical_accuracy`, `tf.metrics.sparse_top_k_accuracy`,
  `tf.metrics.mean_prediction`, and `tf.metrics.mean_label`;
- add `tf.metrics.root_mean_squared_error`, `tf.metrics.r2_score`,
  `tf.metrics.explained_variance`, `tf.metrics.median_absolute_error`, and
  `tf.metrics.max_error`;
- add `tf.metrics.balanced_accuracy`, `tf.metrics.matthews_corrcoef`,
  `tf.metrics.jaccard_score`, `tf.metrics.brier_score`, and
  `tf.metrics.log_loss`;
- add `tf.metrics.huber`, `tf.metrics.hinge`, `tf.metrics.squared_hinge`,
  `tf.metrics.categorical_hinge`, and `tf.metrics.poisson`;
- add `tf.layers.zero_padding1d`, `tf.layers.cropping1d`,
  `tf.layers.upsampling1d`, `tf.layers.cropping2d`, and
  `tf.layers.zero_padding3d`;
- add `tf.layers.gaussian_noise`, `tf.layers.gaussian_dropout`,
  `tf.layers.spatial_dropout1d`, `tf.layers.spatial_dropout2d`,
  `tf.layers.spatial_dropout3d`, and `tf.layers.alpha_dropout`;
- add `tf.layers.depthwise_conv1d`, `tf.layers.separable_conv1d`,
  `tf.layers.conv1d_transpose`, and eager `Context:depthwise_conv1d` and
  `Context:separable_conv1d`;
- add `Dataset:skip`, `Dataset:cache`, `Dataset:prefetch`,
  `Dataset:concatenate`, and `Dataset:flat_map`;
- add `Dataset:shard`, `Dataset:take_while`, `Dataset:skip_while`,
  `Dataset.from_generator`, and `Dataset:enumerate`;
- add `Dataset:unbatch`, `Dataset:zip`, `Dataset:window`, and
  `Dataset.from_table`, plus eager `Context:moments`;
- add `Dataset:padded_batch`, `Dataset:cardinality`,
  `Dataset:assert_cardinality`, `Dataset:prepend`, and `Dataset:interleave`;
- add eager `Context:lrn`, `embedding_lookup`,
  `softmax_cross_entropy_with_logits`, `adjust_jpeg_quality`, and
  `random_crop`;
- add `tf.nextafter`, `tf.lbeta`, `tf.is_non_decreasing`,
  `tf.is_strictly_increasing`, and `tf.nn.log_sigmoid`;
- add eager `Context:nextafter`, `lbeta`, `is_non_decreasing`,
  `is_strictly_increasing`, and `log_sigmoid`;
- add `tf.layers.add`, `tf.layers.subtract`, `tf.layers.multiply`,
  `tf.layers.average`, and `tf.layers.concatenate`;
- add `tf.layers.maximum`, `tf.layers.minimum`, `tf.layers.dot`,
  `tf.layers.cosine_similarity`, and `tf.layers.cropping3d`;
- add `tf.layers.global_sum_pool1d`, `tf.layers.global_sum_pool2d`,
  `tf.layers.global_sum_pool3d`, `tf.layers.identity`, and `tf.layers.scale`;
- add graph `tf.norm`, `tf.matrix_diag`, `tf.matrix_diag_part`,
  `tf.matrix_band_part`, `tf.matrix_set_diag`, `tf.matrix_inverse`,
  `tf.matrix_determinant`, `tf.matrix_solve`, `tf.matrix_solve_ls`,
  `tf.cholesky`, `tf.cholesky_solve`, `tf.matrix_triangular_solve`, `tf.qr`,
  `tf.self_adjoint_eig`, `tf.svd`, `tf.pinv`, `tf.bincount`, `tf.broadcast_to`,
  `tf.roll`, `tf.zeros`, `tf.ones`,
  `tf.random_uniform`, `tf.random_normal`, `tf.random_shuffle`, `tf.cumsum`,
  `tf.cumprod`, `tf.real`, `tf.imag`, `tf.fft`, `tf.ifft`,
  `tf.l2_normalize`, `tf.string_length`, `tf.substr`, `tf.string_to_number`,
  `tf.string_lower`, `tf.string_upper`, `tf.regex_replace`, `tf.string_join`,
  `tf.as_string`, `tf.string_strip`, `tf.string_to_hash_bucket_fast`,
  `tf.string_to_hash_bucket_strong`, `tf.string_format`, `tf.string_split`,
  `tf.unicode_decode`, `tf.unicode_split`, `tf.unicode_encode`,
  `tf.unicode_transcode`,
  `tf.reduce_join`, `tf.ngrams`, `tf.bytes_split`, `tf.lu`,
  `tf.regex_full_match`, `tf.cross`,
  `tf.einsum`, `tf.sinh`, `tf.cosh`,
  `tf.asinh`, `tf.acosh`, `tf.atanh`, `tf.log1p`, `tf.expm1`, `tf.lgamma`,
  `tf.digamma`,
  `tf.erfinv`, `tf.ndtri`, `tf.rint`, `tf.angle`, `tf.zeta`, `tf.igamma`,
  `tf.igammac`, `tf.polygamma`,
  `tf.betainc`, `tf.random_poisson`, `tf.random_gamma`, `tf.eye`, `tf.fft2d`,
  `tf.ifft2d`, `tf.fft3d`, `tf.ifft3d`, `tf.rfft`, `tf.irfft`, `tf.rfft2d`,
  `tf.irfft2d`, `tf.signal.audio_spectrogram`, `tf.signal.encode_wav`,
  `tf.signal.decode_wav`, `tf.signal.mfccs_from_log_mel_spectrograms`,
  `tf.sort`, `tf.argsort`,
  `tf.fftshift`, `tf.ifftshift`, `tf.image.resize_bilinear`,
  `tf.image.resize_nearest_neighbor`, `tf.image.resize_bicubic`,
  `tf.image.scale_and_translate`, `tf.image.image_transform`,
  `tf.image.image_translate`, `tf.image.image_scale`, `tf.image.image_rotate`,
  `tf.image.encode_png`, `tf.image.decode_png`,
  `tf.image.encode_jpeg`, `tf.image.decode_jpeg`, `tf.image.decode_image`,
  `tf.image.resize_area`, `tf.image.resize_with_crop_or_pad`,
  `tf.image.resize_with_pad`, `tf.image.rot90`,
  `tf.image.crop_and_resize`, `tf.image.central_crop`,
  `tf.image.pad_to_bounding_box`, `tf.image.flip_left_right`,
  `tf.image.flip_up_down`, `tf.image.transpose_image`,
  `tf.image.adjust_saturation`, `tf.image.adjust_hue`,
  `tf.image.adjust_contrast`, `tf.image.rgb_to_hsv`, `tf.image.hsv_to_rgb`,
  `tf.image.random_flip_left_right`, `tf.image.random_flip_up_down`,
  `tf.image.random_brightness`, `tf.image.random_contrast`,
  `tf.image.random_saturation`, `tf.image.random_hue`,
  `tf.image.encode_jpeg_variable_quality`, `tf.image.adjust_jpeg_quality`,
  `tf.image.random_jpeg_quality`, `tf.image.random_crop`,
  `tf.image.extract_image_patches`, `tf.image.extract_glimpse`,
  `tf.image.draw_bounding_boxes`, `tf.image.crop_to_bounding_box`,
  `tf.image.rgb_to_grayscale`, `tf.image.grayscale_to_rgb`,
  `tf.image.non_max_suppression`,
  `tf.image.non_max_suppression_with_scores`,
  `tf.image.non_max_suppression_overlaps`,
  `tf.image.non_max_suppression_padded`,
  `tf.image.sample_distorted_bounding_box`,
  `tf.image.combined_non_max_suppression`, `tf.stateless_uniform`,
  `tf.stateless_normal`, `tf.stateless_random_uniform_full_int`,
  `tf.stateless_random_gamma`, `tf.stateless_random_poisson`,
  `tf.segment_sum`, `tf.segment_mean`, `tf.segment_min`,
  `tf.segment_max`, `tf.segment_prod`, `tf.unsorted_segment_sum`,
  `tf.unsorted_segment_min`, `tf.unsorted_segment_max`,
  `tf.unsorted_segment_prod`, `tf.unsorted_segment_join`,
  `tf.sparse_segment_sum`, `tf.sparse_segment_mean`,
  `tf.sparse_segment_sqrt_n`, `tf.sparse_segment_sum_with_num_segments`,
  `tf.sparse_segment_mean_with_num_segments`,
  `tf.sparse_segment_sqrt_n_with_num_segments`,
  `tf.log_matrix_determinant`, `tf.logdet`,
  `tf.trace`, `tf.eig`, `tf.encode_base64`, `tf.decode_base64`,
  `tf.tridiagonal_matmul`, `tf.tridiagonal_solve`, `tf.signal.hann_window`,
  `tf.signal.hamming_window`, `tf.signal.kaiser_window`,
  `tf.signal.bartlett_window`, `tf.signal.blackman_window`,
  `tf.signal.gaussian_window`, `tf.signal.bartlett_hann_window`,
  `tf.signal.bohman_window`, `tf.signal.nuttall_window`,
  `tf.signal.flat_top_window`, `tf.signal.vorbis_window`,
  `tf.image.per_image_standardization`, `tf.image.adjust_gamma`,
  `tf.image.adjust_brightness`, `tf.pow`, `tf.debugging.check_numerics`,
  `tf.eigvals`, `tf.slogdet`, `tf.matrix_square_root`,
  `tf.matrix_logarithm`, `tf.matrix_rank`, `tf.bessel_i0`, `tf.bessel_i1`,
  `tf.bessel_j0`, `tf.bessel_y0`, `tf.bessel_k0`, `tf.bessel_j1`,
  `tf.bessel_y1`, `tf.bessel_k1`, `tf.bessel_i0e`, `tf.bessel_i1e`,
  `tf.bessel_k0e`, `tf.bessel_k1e`, `tf.matrix_power`,
  `tf.matrix_exponential`, `tf.signal.linear_to_mel_weight_matrix`,
  `tf.global_norm`,
  `tf.xlogy`, `tf.xdivy`, `tf.xlog1py`, `tf.cumulative_logsumexp`,
  `tf.matvec`, `tf.vecmat`, `tf.outer`, `tf.tensordot`,
  `tf.matrix_transpose`, `tf.next_after`, `tf.floor_mod`, and
  `tf.divide_no_nan`, `tf.reciprocal_no_nan`, plus eager equivalents;
- add `transpose_a`/`transpose_b` options to `tf.matmul` and
  `Context:matmul`;
- add `weight_decay` options to `tf.train.lion`, `tf.train.yogi`,
  `tf.train.nadam`, `tf.train.radam`, and `tf.train.amsgrad`;
- add `batch_dims` options to `tf.gather` and `Context:gather`;
- add `Graph:function_count`, `Graph:function_names`, and `Graph:function_def`
  for registered graph functions;
- add `tf.registered_ops` for exporting TensorFlow's serialized OpList;
- add `rmsprop` `centered` option routing to centered RMSProp;
- add `tf.train.amsgrad` with momentum, variance, and max-variance state;
- add `tf.train.nadam` with bias-corrected Nesterov Adam updates;
- add `tf.train.radam` with rectified Adam updates;
- add `tf.train.lion` with sign-based momentum updates;
- add `tf.train.yogi` with adaptive variance updates;
- add `tf.train.lamb` with layerwise trust-ratio updates;
- add `tf.train.lookahead` for interpolating fast and slow variables;
- add `tf.callbacks.TerminateOnNaN`, `tf.callbacks.LambdaCallback`,
  `tf.callbacks.CSVLogger`, and `tf.callbacks.LearningRateScheduler`, and fire
  `on_epoch_begin` during `fit`;
- add `tf.callbacks.StopAtStep`, `tf.callbacks.TimeStopping`,
  `tf.callbacks.ProgbarLogger`, and `tf.callbacks.BackupAndRestore`;
- add `tf.schedules.inverse_time_decay`, `tf.schedules.natural_exp_decay`,
  `tf.schedules.cosine_decay_restarts`, `tf.schedules.linear_cosine_decay`, and
  `tf.schedules.cosine_decay_with_warmup`;
- add `tf.schedules.step_decay`, `tf.schedules.multi_step_decay`,
  `tf.schedules.cyclic_learning_rate`, `tf.schedules.one_cycle`, and
  `tf.schedules.warmup_linear`;
- add `tf.train.clip_by_value`, `tf.train.clip_by_average_norm`,
  `tf.train.global_norm`, `tf.train.compute_gradients`, and
  `tf.train.average_gradients`;
- add `tf.train.exponential_moving_average` with synced shadow variables and
  update targets;
- add `tf.train.gradient_accumulation` for accumulator, reset, and averaged
  gradient targets;
- add `tf.train.apply_gradients` for applying precomputed gradients through a
  named optimizer;
- add `Saver:metadata`, `Saver:has`, `Saver:entry`, and `Saver:variable` for
  reusable checkpoint metadata and lookup, plus `Saver.exists` for checkpoint
  prefix checks;
- add `tf.train.sgd` and `tf.train.optimizer` for option-table and named
  optimizer construction, with `tf.train.sgd` routing momentum/nesterov options
  through the momentum optimizer;
- add GraphDef import `default_device`, `uniquify_names`, `uniquify_prefix`,
  and `return_operations` options;
- add graph `tf.top_k`, `tf.in_top_k`, `tf.space_to_batch_nd`, and
  `tf.batch_to_space_nd`;
- add eager `Context:top_k`, `in_top_k`, `space_to_batch_nd`, and
  `batch_to_space_nd`;
- validate portable checkpoint tensor shapes during `tf.load_checkpoint`;
- add graph `tf.tensor_scatter_nd_sub`, `tf.tensor_scatter_nd_min`,
  `tf.tensor_scatter_nd_max`, and `tf.sequence_mask`;
- add eager `Context:tensor_scatter_nd_sub`, `tensor_scatter_nd_min`,
  `tensor_scatter_nd_max`, and `sequence_mask`;
- add `tf.checkpoint_metadata` for portable checkpoint dtype/shape/byte
  metadata;
- add graph `tf.boolean_mask`, `tf.depth_to_space`, and `tf.space_to_depth`;
- add eager `Context:boolean_mask`, `depth_to_space`, and `space_to_depth`;
- add `tf.train.Saver:size` and reject missing or duplicate Saver variable
  names;
- add graph `tf.nn.softsign`, `tf.nn.selu`, `tf.invert_permutation`, and
  `tf.reverse_sequence`;
- add graph `tf.nn.gelu`, `tf.nn.swish`, `tf.nn.mish`,
  `tf.nn.hard_sigmoid`, and `tf.nn.hard_swish`;
- add graph `tf.nn.bias_add`, `tf.nn.l2_loss`, `tf.nn.crelu`, `tf.nn.dropout`,
  and `tf.nn.weighted_cross_entropy_with_logits`;
- add graph `tf.nn.l2_normalize`, `tf.nn.moments`, `tf.nn.lrn`,
  `tf.nn.embedding_lookup`, and `tf.nn.softmax_cross_entropy_with_logits`;
- add graph `tf.nn.conv2d`, `tf.nn.depthwise_conv2d`,
  `tf.nn.separable_conv2d`, `tf.nn.avg_pool`, and `tf.nn.max_pool`;
- add graph `tf.nn.sigmoid_cross_entropy_with_logits`,
  `tf.nn.sparse_softmax_cross_entropy_with_logits`, `tf.nn.log_poisson_loss`,
  `tf.nn.compute_average_loss`, and `tf.nn.batch_normalization`;
- add eager `Context:softsign`, `selu`, `invert_permutation`, and
  `reverse_sequence`;
- add eager `Context:gelu`, `swish`, `mish`, `hard_sigmoid`, and
  `hard_swish`;
- add eager `Context:bias_add`, `l2_loss`, `crelu`, `dropout`, and
  `weighted_cross_entropy_with_logits`;
- add eager `Context:conv2d`, `depthwise_conv2d`, `separable_conv2d`,
  `avg_pool`, and `max_pool`;
- add eager `Context:sigmoid_cross_entropy_with_logits`,
  `sparse_softmax_cross_entropy_with_logits`, `log_poisson_loss`,
  `compute_average_loss`, and `batch_normalization`;
- add eager `Context:adjust_hue`, `adjust_contrast`, and `adjust_saturation`,
  and make eager flips rank-aware;
- add eager `Context:random_flip_left_right`, `random_flip_up_down`,
  `random_brightness`, `random_contrast`, and `random_saturation`;
- add graph `tf.gather_nd`, `tf.scatter_nd`, `tf.tensor_scatter_nd_update`,
  `tf.tensor_scatter_nd_add`, `tf.unique`, `tf.unique_with_counts`, `tf.diag`,
  and `tf.diag_part`;
- add eager `Context:gather_nd`, `scatter_nd`, `tensor_scatter_nd_update`,
  `tensor_scatter_nd_add`, `unique`, `unique_with_counts`, `diag`, and
  `diag_part`;
- add decoupled `weight_decay`/`wd` support to `tf.train.gradient_descent`,
  `tf.train.momentum`, `tf.train.adamax`, `tf.train.rmsprop`,
  `tf.train.centered_rmsprop`, `tf.train.adagrad`, `tf.train.adadelta`,
  `tf.train.proximal_adagrad`, and `tf.train.ftrl`;
- 462 dependency-free tests.

## 2.8.0

- add `Graph:input_list_length` and `Graph:output_list_length` for operations
  with list-valued inputs or outputs;
- add graph `tf.zeros_like`, `tf.ones_like`, `tf.identity`,
  `tf.stop_gradient`, `tf.erf`, `tf.erfc`, `tf.is_nan`, `tf.is_inf`, and
  `tf.is_finite`;
- add eager `Context:zeros_like`, `ones_like`, `identity`, `stop_gradient`,
  `erf`, `erfc`, `is_nan`, `is_inf`, and `is_finite`;
- add `CheckpointReader:dtype`, `CheckpointReader:shape`, and
  `CheckpointReader:info` for checkpoint variable metadata;
- 229 dependency-free tests.

## 2.7.0

- add `Graph:attributes` for returning decoded operation attribute tables;
- add graph `tf.floor`, `tf.ceil`, `tf.round`, `tf.sign`, `tf.rsqrt`,
  `tf.reciprocal`, `tf.reduce_variance`, and `tf.reduce_stddev`;
- add eager `Context:floor`, `ceil`, `round`, `sign`, `rsqrt`, `reciprocal`,
  `reduce_variance`, and `reduce_stddev`;
- add `clipvalue`/`clip_value` gradient clipping to RMSProp,
  CenteredRMSProp, Adagrad, Adadelta, ProximalAdagrad, and Ftrl;
- 224 dependency-free tests.

## 2.6.0

- add `Graph:set_shape` for merging refined tensor dimensions into a graph;
- add graph `tf.batch_matmul` with `adj_x`/`adj_y` support, `tf.nn.log_softmax`,
  and `tf.fill`/`tf.range`/`tf.linspace`;
- add eager `Context:batch_matmul`, `log_softmax`, `fill`, `range`, and
  `linspace`;
- add Adam Nesterov momentum (`nesterov = true`) and validate `clipvalue`;
- 219 dependency-free tests.

## 2.5.0

- add `Graph:attribute_names` for enumerating an operation's attribute names;
- add graph `tf.argmin`, `tf.nn.relu6`, `tf.add_n`, and numerically stable
  `tf.reduce_logsumexp` with `keep_dims` support;
- add eager `Context:argmin`, `Context:relu6`, `Context:add_n`, and
  `Context:reduce_logsumexp`;
- add Nesterov momentum (`nesterov = true`) and `clipvalue` gradient clipping
  to `tf.train.momentum`;
- validate integer axes in graph and eager `argmax`/`argmin`;
- 214 dependency-free tests.

## 2.4.0

- add `Graph:attribute_info` and `Graph:attribute` for typed operation
  attribute metadata and scalar/list values, including string, int, float,
  bool, type, and shape attributes;
- add graph `tf.equal`/`not_equal`/`greater`/`greater_equal`/`less`/
  `less_equal`, `tf.logical_and`/`logical_or`/`logical_xor`/`logical_not`,
  `tf.squared_difference`, `tf.reduce_prod`, and `tf.reduce_all`/`reduce_any`;
- add eager `stack`, `unstack`, `one_hot`, `clip_by_value`, comparisons,
  logical operations, boolean reductions, and `maximum`/`minimum`;
- add reusable `tf.train.clip_by_norm` and `tf.train.clip_by_global_norm`
  gradient clipping helpers, and route optimizer `clipnorm` through them;
- 209 dependency-free tests.

## 2.3.0

- add `return_elements` to `Graph:import_graph_def`/`import_file`, returning
  selected imported outputs with dtype and inferred shape;
- add `Graph:consumers`, `Graph:control_inputs`, and `Graph:control_outputs`,
  and expose consumer operations plus control edges in `operation_info`;
- expand eager execution with `concat`, `gather`, `slice`, `pad`, `tile`,
  `where`, `reverse`, and `split`, including string and multi-output op
  attributes;
- add the `tf.train.adamax` optimizer with first-moment, infinity-norm, and
  beta1-power state;
- add graph `tf.stack`, `tf.unstack`, `tf.slice`, and `tf.reverse` ops;
- 203 dependency-free tests.

## 2.2.0

- map imported GraphDef inputs to existing graph outputs through
  `Graph:import_graph_def`/`import_file` `input_map` options;
- add `Graph:operations`, `Graph:shape`, and `Graph:operation_info` for
  operation, consumer, dtype, and inferred-shape introspection;
- expand eager execution with mean/max/min/prod reductions, keep-dims support,
  `exp`, `log`, `sqrt`, `abs`, `tanh`, `softplus`, `softmax`, `elu`, and
  `leaky_relu`;
- add graph `tf.split` (Split/SplitV), `tf.pad` (Pad/MirrorPad), `tf.tile`, and
  `tf.where` (SelectV2) ops;
- support custom upstream seeds through `tf.gradients(..., grad_ys)` and sum
  gradients from multiple outputs;
- 196 dependency-free tests.

## 2.1.0

- prefix-aware `Graph:import_graph_def`/`import_file` options for importing a
  GraphDef into a namespace more than once;
- eager tensor `destroy()`, finalizer release counters, and context deletion
  deferred until all live eager handles drain;
- eager `div`, `cast`, `transpose`, `expand_dims`, `squeeze`, `reduce_sum`,
  and `argmax`, plus integer-list attributes;
- `tf.train.gradient_descent` exposes `clipnorm`, `clipvalue`, and precomputed
  gradients through an options table;
- graph `tf.transpose`, `tf.expand_dims`, `tf.squeeze`, and `tf.gather` ops;
- include `tensorflow.bundle` in the SCM and versioned rockspecs so installed
  packages load successfully;
- verify the full suite against libtensorflow 2.16.2, 2.18.0, and 2.18.1;
- pin Linux x86-64 archive checksums for 2.16.2 and 2.18.1 and reject a
  destination containing a different libtensorflow version;
- report libtensorflow 2.19/2.20 as unavailable with a clear diagnostic
  instead of attempting archives that Google never published;
- add a compatibility matrix with operation coverage for separable
  convolution, pooling, and checkpoints;
- extend CI to 2.18.1 and add fetch-script version regression tests;
- 187 dependency-free tests.

## 2.0.0

- portable deployment bundles: GraphDef + native V2 checkpoint + manifest;
- `tf.save_bundle`/`tf.load_bundle` and Sequential/Functional
  `save_bundle` methods;
- bundle loading restores variables by name and returns a runnable
  graph/session;
- 175 dependency-free tests.

## 1.0.0

- public API stability policy and documented public surface;
- semantic-versioning and deprecation rules;
- platform limits documented explicitly;
- 174 dependency-free tests.

## 0.20.0

- unrolled LSTM and GRU layers for fixed-length `[batch, time, input]`
  sequences, with trainable kernels/recurrent/bias parameters;
- 174 dependency-free tests.

## 0.19.0

- trainable UpSampling3D for NDHWC volumes using reshape/tile/reshape;
- Sequential 3-D upsampling shape tracking and summaries;
- 173 dependency-free tests.

## 0.18.0

- tensor-backed `Dataset.from_tensor`, byte-level batching, shuffle, and
  `each` iteration;
- `Sequential:fit_dataset`/`evaluate_dataset`/`predict_dataset` integration,
  plus `predict_tensor`;
- 171 dependency-free tests.

## 0.17.0

- sinusoidal positional encoding;
- pre-norm transformer block with multi-head attention, residual connections,
  layer normalization, and a feed-forward sublayer;
- 170 dependency-free tests.

## 0.16.0

- scaled dot-product attention and multi-head attention layers with optional
  causal masking and per-head weights;
- 169 dependency-free tests.

## 0.15.0

- trainable Conv3D composed from depth slices and Conv2D kernels, supporting
  SAME/VALID padding, strides, and dilation;
- 166 dependency-free tests.

## 0.14.0

- Conv3D, MaxPool3D, AvgPool3D, GlobalAvgPool3D, and GlobalMaxPool3D layers;
- NDHWC shape tracking and summaries for 3-D Sequential stacks;
- `optimizer = "none"` for inference-only Sequential models;
- 165 dependency-free tests.

## 0.13.0

- `tf.Functional` native checkpoint save/load, weight get/set, GraphDef
  export, summaries, callbacks, validation loss, and per-output loss weights;
- 163 dependency-free tests.

## 0.12.0

- graph-level SGD/Adam/... gradient accumulation via
  `gradient_accumulation_steps`;
- macro multiclass precision/recall/F1 for sparse and one-hot labels;
- binary ROC AUC computed with a pairwise comparison matrix;
- Sequential metric integration for AUC and macro metrics;
- 162 dependency-free tests.

## 0.11.0

- tensor-backed mini-batch `fit_tensor`/`evaluate_tensor` with slicing and
  shuffled row selection;
- `tf.Functional` multi-input/multi-output graph model with custom losses and
  optimizers;
- MaxPool1D, AvgPool1D, GlobalAvgPool1D, SeparableConv2D,
  LayerNormalization, and Embedding `padding_idx`;
- Huber, hinge, and categorical hinge losses; dense class weights;
- precision, recall, and F1 metrics;
- exponential, cosine, polynomial, piecewise, and constant learning-rate
  schedules;
- Conv2DTranspose layer support in the layer API and Sequential models,
  including NHWC/NCHW graph construction, optional output shapes, training,
  and summaries.

## 0.10.0

- `Sequential:fit_tensor` and `evaluate_tensor` for full-batch Tensor feeds;
- tensor training avoids Lua-table conversion while retaining callbacks and
  BatchNorm updates.

## 0.9.0

- Sequential architecture configuration (`get_config`, `save_config`,
  `load_config`, `from_config`);
- Lua-literal model configuration serializer with cycle/function rejection.

## 0.8.0

- Reshape, Permute, UpSampling2D, ZeroPadding2D, DepthwiseConv2D, and
  GlobalMaxPool1D layers;
- depthwise convolution support in Sequential;
- global-norm gradient clipping for every optimizer.

## 0.7.0

- feedable learning rates and `ReduceLROnPlateau`;
- training-state `ModelCheckpoint` support.

## 0.6.0

- Conv1D, AveragePool2D, GlobalAveragePool2D, GlobalMaxPool2D, and Activation
  layers;
- rank-3 BatchNormalization and Conv1D+BatchNorm stack coverage;
- average-pooling stacks in Sequential;
- top-k accuracy metrics;
- per-sample weights for dense losses.

## 0.5.0

- Conv2D, MaxPool2D, and BatchNormalization layers;
- Conv2D/MaxPool/BatchNorm stacks in Sequential;
- label smoothing and per-sample weights for sparse classification losses;
- resumable BatchNorm moving statistics;
- CI coverage for libtensorflow 2.16.2/2.18.0 on Ubuntu 22.04/24.04;
- Conv2D + BatchNorm + Dense stack coverage;
- integer-list graph attributes.

## 0.4.0

- stabilized public API with an explicit surface regression test;
- CI LuaRocks installation and load check;
- pinned libtensorflow 2.18 archive checksum;
- `predict_proba`, class-weighted sparse losses, Flatten/Embedding stacks,
  weight snapshots, and parameter summaries;
- Dataset `map`, `filter`, `drop_last`, `repeat_times`, and `take`;
- CenteredRMSProp, Adadelta, Ftrl, ProximalAdagrad, and Adam clipping/weight
  decay;
- in-memory EarlyStopping restoration, resumable optimizer/epoch training
  state, runtime train/eval Dropout in Sequential, and broader leak/GC stress
  coverage;
- published `0.4.0-1` to LuaRocks;
- README and API navigation refresh;
- Sequential inference/training benchmarks and Ubuntu 22.04/24.04 CI.

## 0.3.0

- experimental eager execution (`tf.eager.Context`);
- Dense, Sequential, loss, metric, OneHot, cast, concat, and reduction
  helpers;
- sparse-label softmax cross-entropy and training, mean absolute error, and
  binary accuracy;
- EarlyStopping and ModelCheckpoint callbacks;
- reusable native V2 `Saver` and Dataset batching/`fit_dataset`;
- Saver, dataset, callback, and benchmark tooling;
- leaky ReLU and ELU activations;
- AdamW decoupled weight decay, Adam clipvalue, clip_by_value, Adadelta, and
  Ftrl;
- Embedding, Flatten, and Dropout layers;
- Sequential parameter counts, summaries, `predict_classes`, and
  `validation_split`;
- Dataset `repeat_times`, `take`, `drop_last`, `map`, and `filter`;
- Sequential `get_weights` / `set_weights`, `predict_proba`, Flatten layers,
  and Embedding/integer-input stacks with automatic int32 inputs;
- class-weighted sparse classification losses;
- fixed Dense biases to have one element per output unit;
- GC/leak stress coverage across tensors, graphs, sessions, and readers;
- public API surface test and CI LuaRocks installation job;
- pinned libtensorflow 2.18 archive checksum;
- Sequential `fit`, `evaluate`, `predict`, validation loss, callbacks, save,
  load, and GraphDef export;
- string, complex64/128, float16, bfloat16, and quantized tensors;
- TensorFlow V2 checkpoint save/restore via `SaveV2`/`RestoreV2`;
- finalizer, malformed-input, multi-output SavedModel, and dtype coverage.

## 0.2.0

- generic graph builder with typed attributes and control inputs;
- symbolic gradients, variables, initializers, and constants;
- gradient descent, Adam, RMSProp, Adagrad, and momentum optimizers;
- portable checkpoints and official `CheckpointReader`;
- native TensorFlow checkpoints;
- typed ops and `tf.nn` activations;
- LuaRocks packaging and architecture-aware libtensorflow bootstrap.

## 0.1.0

- LuaJIT FFI binding to the TensorFlow C API;
- dense tensors, GraphDef import/export, sessions, feeds/fetches/targets;
- SavedModel loading and signature decoding;
- multi-output SavedModel support.
