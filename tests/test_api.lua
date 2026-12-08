local tf = require("tensorflow")

test("exposes the public API surface", function()
  local names = {
    "VERSION", "Tensor", "Graph", "Session", "CheckpointReader",
    "Sequential", "tensor", "complex", "placeholder", "constant", "variable",
    "gradients", "reshape", "transpose", "expand_dims", "squeeze", "split",
    "pad", "tile", "broadcast_to", "roll", "fftshift", "ifftshift", "where",
    "stack", "unstack",
    "slice", "reverse", "gather",
    "invert_permutation", "reverse_sequence", "boolean_mask",
    "depth_to_space", "space_to_depth", "space_to_batch_nd",
    "batch_to_space_nd", "gather_nd", "scatter_nd",
    "tensor_scatter_nd_update", "tensor_scatter_nd_add",
    "tensor_scatter_nd_sub", "tensor_scatter_nd_min",
    "tensor_scatter_nd_max", "unique", "unique_with_counts", "sequence_mask",
    "registered_ops",
    "cast", "concat", "clip_by_value", "add_n", "zeros_like", "ones_like",
    "identity", "stop_gradient", "real", "imag", "angle", "fft", "ifft",
    "fft2d",
    "ifft2d", "fft3d", "ifft3d", "rfft", "irfft", "rfft2d", "irfft2d", "eye",
    "diag",
    "diag_part", "matrix_diag",
    "matrix_diag_part", "matrix_band_part", "matrix_set_diag",
    "matrix_inverse", "matrix_determinant", "matrix_solve", "matrix_solve_ls",
    "cholesky", "cholesky_solve", "matrix_triangular_solve", "qr", "lu",
    "self_adjoint_eig",
    "svd", "pinv",
    "batch_matmul", "einsum", "tensordot", "matrix_transpose", "fill",
    "zeros", "ones",
    "random_uniform",
    "random_normal", "random_shuffle", "random_poisson", "random_gamma",
    "cumsum", "cumprod", "cumulative_logsumexp",
    "range",
    "linspace", "reduce_mean",
    "reduce_sum", "reduce_logsumexp", "reduce_prod", "reduce_max",
    "reduce_min", "reduce_variance", "reduce_stddev", "norm", "l2_normalize",
    "global_norm",
    "reduce_all",
    "reduce_any", "argmax", "argmin", "top_k", "sort", "argsort", "in_top_k",
    "one_hot",
    "bincount", "string_length", "substr", "string_to_number", "string_lower",
    "string_upper", "regex_replace", "regex_full_match", "string_join",
    "reduce_join", "ngrams", "as_string",
    "string_strip", "string_to_hash_bucket_fast",
    "string_to_hash_bucket_strong", "string_format", "string_split",
    "bytes_split", "unicode_decode", "unicode_split", "unicode_encode",
    "unicode_transcode", "cross", "exp",
    "equal", "not_equal",
    "greater",
    "greater_equal", "less", "less_equal", "logical_and", "logical_or",
    "logical_xor", "logical_not", "squared_difference", "divide_no_nan",
    "reciprocal_no_nan",
    "log", "log1p", "expm1", "sqrt", "sinh", "cosh", "asinh", "acosh",
    "atanh", "erf", "erfc", "erfinv", "lgamma", "digamma", "zeta",
    "igamma", "igammac", "polygamma", "betainc", "is_nan", "is_inf",
    "is_finite", "floor",
    "ceil", "round", "sign", "rsqrt", "reciprocal",
    "save_v2", "restore_v2", "save_checkpoint", "checkpoint_metadata",
    "load_checkpoint", "load_saved_model", "version", "train", "nn", "image",
    "signal", "debugging", "layers",
    "losses", "metrics", "callbacks", "data", "eager", "schedules",
    "Functional",
  }
  for _, name in ipairs(names) do
    assert_true(tf[name] ~= nil, "missing tf." .. name)
  end
  local train_functions = {
    "gradient_descent", "sgd", "optimizer", "adam", "adamw", "amsgrad",
    "nadam", "radam", "lion", "yogi", "adamax",
    "rmsprop", "centered_rmsprop",
    "adagrad", "adadelta", "clip_by_norm", "clip_by_global_norm",
    "ftrl", "proximal_adagrad", "momentum", "exponential_moving_average",
    "gradient_accumulation", "apply_gradients", "Saver",
    "clip_by_value", "clip_by_average_norm", "global_norm",
    "compute_gradients", "average_gradients",
  }
  for _, name in ipairs(train_functions) do
    assert_true(tf.train[name] ~= nil, "missing tf.train." .. name)
  end
  local nn_functions = {
    "relu", "relu6", "leaky_relu", "elu", "softsign", "selu", "sigmoid",
    "tanh", "softmax", "log_softmax", "softplus",
    "gelu", "swish", "mish", "hard_sigmoid", "hard_swish",
    "bias_add", "l2_loss", "crelu", "dropout",
    "weighted_cross_entropy_with_logits",
    "l2_normalize", "moments", "lrn", "embedding_lookup",
    "softmax_cross_entropy_with_logits",
    "conv2d", "depthwise_conv2d", "separable_conv2d", "avg_pool", "max_pool",
    "sigmoid_cross_entropy_with_logits",
    "sparse_softmax_cross_entropy_with_logits", "log_poisson_loss",
    "compute_average_loss", "batch_normalization",
  }
  for _, name in ipairs(nn_functions) do
    assert_true(tf.nn[name] ~= nil, "missing tf.nn." .. name)
  end
  assert_true(tf.data.Dataset ~= nil)
  assert_true(tf.data.Dataset.from_tensor ~= nil)
  assert_true(tf.save_bundle ~= nil and tf.load_bundle ~= nil)
  assert_true(tf.callbacks.EarlyStopping ~= nil)
  assert_true(tf.callbacks.ModelCheckpoint ~= nil)
  assert_true(tf.callbacks.TerminateOnNaN ~= nil and
    tf.callbacks.LambdaCallback ~= nil)
  assert_true(tf.callbacks.CSVLogger ~= nil and
    tf.callbacks.LearningRateScheduler ~= nil)
  assert_true(tf.callbacks.StopAtStep ~= nil and
    tf.callbacks.TimeStopping ~= nil)
  assert_true(tf.callbacks.ProgbarLogger ~= nil and
    tf.callbacks.BackupAndRestore ~= nil)
  local sequential_methods = {
    "new", "add", "compile", "fit", "fit_dataset", "evaluate",
    "evaluate_dataset", "predict", "predict_dataset", "predict_classes",
    "predict_proba", "get_weights", "set_weights", "count_params", "summary",
    "save", "load", "save_native", "load_native", "export", "close",
  }
  for _, name in ipairs(sequential_methods) do
    assert_true(type(tf.Sequential[name]) == "function",
      "missing Sequential." .. name)
  end
  assert_true(tf.eager.Context ~= nil)
  local eager_methods = {
    "stack", "unstack", "one_hot", "clip_by_value", "equal", "not_equal",
    "greater", "greater_equal", "less", "less_equal", "logical_and",
    "logical_or", "logical_xor", "logical_not", "reduce_all", "reduce_any",
    "reduce_logsumexp", "argmin", "relu6", "add_n", "batch_matmul", "einsum",
    "tensordot", "matrix_transpose", "fill",
    "range", "linspace", "log_softmax", "floor", "ceil", "round", "sign",
    "rsqrt", "reciprocal", "zeros_like", "ones_like", "identity",
    "stop_gradient", "diag", "diag_part", "invert_permutation",
    "reverse_sequence", "softsign", "selu", "gather_nd", "scatter_nd",
    "tensor_scatter_nd_update", "tensor_scatter_nd_add",
    "tensor_scatter_nd_sub", "tensor_scatter_nd_min", "tensor_scatter_nd_max",
    "sequence_mask", "top_k", "sort", "argsort", "in_top_k",
    "space_to_batch_nd",
    "batch_to_space_nd", "unique", "unique_with_counts", "sinh", "cosh",
    "asinh", "acosh", "atanh", "log1p", "expm1", "erf", "erfc", "erfinv",
    "ndtri", "rint", "bessel_i0", "bessel_i1",
    "bessel_j0",
    "bessel_y0",
    "bessel_k0", "bessel_j1", "bessel_y1", "bessel_k1", "bessel_i0e",
    "bessel_i1e", "bessel_k0e", "bessel_k1e", "lgamma", "digamma", "zeta",
    "igamma", "igammac",
    "polygamma", "xlogy", "xdivy", "xlog1py", "next_after", "floor_mod",
    "divide_no_nan", "reciprocal_no_nan", "betainc", "is_nan", "is_inf",
    "is_finite",
    "reduce_variance", "reduce_stddev", "norm", "l2_normalize", "global_norm",
    "matrix_diag",
    "matrix_diag_part", "trace", "eye", "hann_window", "hamming_window",
    "kaiser_window", "bartlett_window", "blackman_window", "gaussian_window",
    "bartlett_hann_window", "bohman_window", "nuttall_window",
    "flat_top_window", "vorbis_window", "audio_spectrogram",
    "mfccs_from_log_mel_spectrograms", "linear_to_mel_weight_matrix",
    "encode_wav", "decode_wav", "resize_bilinear",
    "per_image_standardization",
    "adjust_gamma", "adjust_brightness", "rgb_to_hsv", "hsv_to_rgb",
    "extract_image_patches",
    "extract_glimpse", "draw_bounding_boxes", "crop_to_bounding_box",
    "resize_with_crop_or_pad", "resize_with_pad", "rot90",
    "rgb_to_grayscale", "grayscale_to_rgb", "pow", "check_numerics",
    "resize_nearest_neighbor", "resize_bicubic", "resize_area",
    "image_transform", "image_translate", "image_scale", "image_rotate",
    "scale_and_translate", "crop_and_resize", "encode_png", "decode_png",
    "encode_jpeg", "decode_jpeg", "decode_image", "central_crop",
    "pad_to_bounding_box",
    "flip_left_right", "flip_up_down", "transpose_image", "adjust_saturation",
    "adjust_hue", "adjust_contrast", "non_max_suppression",
    "non_max_suppression_with_scores", "non_max_suppression_overlaps",
    "non_max_suppression_padded", "sample_distorted_bounding_box",
    "combined_non_max_suppression", "matrix_band_part", "matrix_set_diag",
    "matrix_inverse", "matrix_square_root", "matrix_logarithm", "matrix_power",
    "matrix_exponential", "matmul", "matvec", "vecmat", "outer", "matrix_rank",
    "matrix_determinant",
    "log_matrix_determinant",
    "logdet", "slogdet", "matrix_solve", "matrix_solve_ls", "cholesky",
    "cholesky_solve",
    "matrix_triangular_solve", "tridiagonal_matmul", "tridiagonal_solve",
    "qr", "lu",
    "self_adjoint_eig", "eig", "eigvals", "svd", "pinv",
    "random_uniform", "random_normal", "random_shuffle", "random_poisson",
    "random_gamma", "stateless_uniform", "stateless_normal",
    "stateless_random_uniform_full_int", "stateless_random_gamma",
    "stateless_random_poisson", "bincount",
    "segment_sum", "segment_mean", "segment_min", "segment_max",
    "segment_prod", "sparse_segment_sum", "sparse_segment_mean",
    "sparse_segment_sqrt_n", "sparse_segment_sum_with_num_segments",
    "sparse_segment_mean_with_num_segments",
    "sparse_segment_sqrt_n_with_num_segments", "unsorted_segment_sum",
    "unsorted_segment_min",
    "unsorted_segment_max", "unsorted_segment_prod",
    "unsorted_segment_join", "string_length", "substr", "string_to_number",
    "encode_base64", "decode_base64", "string_lower",
    "string_upper", "regex_replace", "regex_full_match", "string_join",
    "reduce_join", "ngrams", "as_string",
    "string_strip", "string_to_hash_bucket_fast",
    "string_to_hash_bucket_strong", "string_format", "string_split",
    "bytes_split", "unicode_decode", "unicode_split", "unicode_encode",
    "unicode_transcode", "cross", "cumsum",
    "cumprod", "cumulative_logsumexp",
    "real", "imag", "angle", "fft", "ifft", "fft2d", "ifft2d", "fft3d",
    "ifft3d", "rfft", "irfft", "rfft2d", "irfft2d", "fftshift", "ifftshift",
    "zeros", "ones",
    "broadcast_to", "roll", "maximum", "minimum",
  }
  for _, name in ipairs(eager_methods) do
    assert_true(type(tf.eager.Context[name]) == "function",
      "missing eager Context." .. name)
  end
  assert_true(tf.layers.dense ~= nil and tf.layers.embedding ~= nil)
  assert_true(tf.layers.conv2d ~= nil and tf.layers.max_pool2d ~= nil)
  assert_true(tf.layers.conv2d_transpose ~= nil)
  assert_true(tf.layers.max_pool1d ~= nil and tf.layers.avg_pool1d ~= nil)
  assert_true(tf.layers.global_avg_pool1d ~= nil)
  assert_true(tf.layers.separable_conv2d ~= nil)
  assert_true(tf.layers.layer_normalization ~= nil)
  assert_true(tf.layers.conv3d ~= nil and tf.layers.max_pool3d ~= nil)
  assert_true(tf.layers.global_avg_pool3d ~= nil)
  assert_true(tf.layers.upsampling3d ~= nil)
  assert_true(tf.layers.zero_padding1d ~= nil and
    tf.layers.cropping1d ~= nil)
  assert_true(tf.layers.upsampling1d ~= nil and tf.layers.cropping2d ~= nil)
  assert_true(tf.layers.zero_padding3d ~= nil)
  assert_true(tf.layers.gaussian_noise ~= nil and
    tf.layers.gaussian_dropout ~= nil)
  assert_true(tf.layers.spatial_dropout1d ~= nil and
    tf.layers.spatial_dropout2d ~= nil)
  assert_true(tf.layers.alpha_dropout ~= nil)
  assert_true(tf.layers.add ~= nil and tf.layers.subtract ~= nil)
  assert_true(tf.layers.multiply ~= nil and tf.layers.average ~= nil)
  assert_true(tf.layers.concatenate ~= nil)
  assert_true(tf.layers.maximum ~= nil and tf.layers.minimum ~= nil)
  assert_true(tf.layers.dot ~= nil and tf.layers.cosine_similarity ~= nil)
  assert_true(tf.layers.cropping3d ~= nil)
  assert_true(tf.layers.global_sum_pool1d ~= nil and
    tf.layers.global_sum_pool2d ~= nil)
  assert_true(tf.layers.global_sum_pool3d ~= nil and
    tf.layers.identity ~= nil)
  assert_true(tf.layers.scale ~= nil)
  assert_true(tf.layers.spatial_dropout3d ~= nil)
  assert_true(tf.layers.lstm ~= nil and tf.layers.gru ~= nil)
  assert_true(tf.layers.attention ~= nil)
  assert_true(tf.layers.multi_head_attention ~= nil)
  assert_true(tf.layers.transformer_block ~= nil)
  assert_true(tf.layers.positional_encoding ~= nil)
  assert_true(tf.layers.batch_normalization ~= nil)
  assert_true(tf.losses.mean_squared_error ~= nil)
  assert_true(tf.losses.huber ~= nil and tf.losses.hinge ~= nil)
  assert_true(tf.losses.categorical_hinge ~= nil)
  assert_true(tf.losses.log_loss ~= nil and tf.losses.poisson ~= nil)
  assert_true(tf.losses.kullback_leibler_divergence ~= nil)
  assert_true(tf.losses.squared_hinge ~= nil and
    tf.losses.cosine_distance ~= nil)
  assert_true(tf.losses.mean_pairwise_squared_error ~= nil and
    tf.losses.logcosh ~= nil)
  assert_true(tf.losses.sigmoid_focal_cross_entropy ~= nil and
    tf.losses.contrastive_loss ~= nil)
  assert_true(tf.losses.sparse_categorical_hinge ~= nil)
  assert_true(tf.losses.mean_absolute_percentage_error ~= nil and
    tf.losses.mean_squared_logarithmic_error ~= nil)
  assert_true(tf.losses.categorical_focal_cross_entropy ~= nil and
    tf.losses.sparse_categorical_focal_cross_entropy ~= nil)
  assert_true(tf.losses.cosine_similarity ~= nil)
  assert_true(tf.losses.categorical_cross_entropy ~= nil and
    tf.losses.binary_focal_cross_entropy ~= nil)
  assert_true(tf.losses.sparse_categorical_cross_entropy ~= nil and
    tf.losses.sigmoid_cross_entropy ~= nil)
  assert_true(tf.losses.kl_divergence ~= nil)
  assert_true(tf.metrics.binary_accuracy ~= nil)
  assert_true(tf.metrics.precision ~= nil and tf.metrics.recall ~= nil)
  assert_true(tf.metrics.f1 ~= nil)
  assert_true(tf.metrics.auc ~= nil and tf.metrics.multiclass_prf ~= nil)
  assert_true(tf.metrics.mean_absolute_error ~= nil and
    tf.metrics.mean_squared_error ~= nil)
  assert_true(tf.metrics.top_k_accuracy ~= nil and
    tf.metrics.binary_iou ~= nil)
  assert_true(tf.metrics.cosine_proximity ~= nil)
  assert_true(tf.metrics.true_positive_rate ~= nil and
    tf.metrics.false_positive_rate ~= nil)
  assert_true(tf.metrics.specificity ~= nil and
    tf.metrics.negative_predictive_value ~= nil)
  assert_true(tf.metrics.mean_iou ~= nil)
  assert_true(tf.metrics.mean_absolute_percentage_error ~= nil and
    tf.metrics.mean_squared_logarithmic_error ~= nil)
  assert_true(tf.metrics.precision_at_k ~= nil and
    tf.metrics.recall_at_k ~= nil)
  assert_true(tf.metrics.cohen_kappa ~= nil)
  assert_true(tf.metrics.categorical_accuracy ~= nil and
    tf.metrics.sparse_categorical_accuracy ~= nil)
  assert_true(tf.metrics.sparse_top_k_accuracy ~= nil)
  assert_true(tf.metrics.mean_prediction ~= nil and
    tf.metrics.mean_label ~= nil)
  assert_true(tf.metrics.root_mean_squared_error ~= nil and
    tf.metrics.r2_score ~= nil)
  assert_true(tf.metrics.explained_variance ~= nil and
    tf.metrics.median_absolute_error ~= nil)
  assert_true(tf.metrics.max_error ~= nil)
  assert_true(tf.metrics.balanced_accuracy ~= nil and
    tf.metrics.matthews_corrcoef ~= nil)
  assert_true(tf.metrics.jaccard_score ~= nil and
    tf.metrics.brier_score ~= nil)
  assert_true(tf.metrics.log_loss ~= nil)
  assert_true(tf.metrics.huber ~= nil and tf.metrics.hinge ~= nil)
  assert_true(tf.metrics.squared_hinge ~= nil and
    tf.metrics.categorical_hinge ~= nil)
  assert_true(tf.metrics.poisson ~= nil)
  assert_true(tf.metrics.cosine_similarity ~= nil and
    tf.metrics.mean_pairwise_squared_error ~= nil)
  assert_true(tf.metrics.logcosh ~= nil and
    tf.metrics.sigmoid_focal_cross_entropy ~= nil)
  assert_true(tf.metrics.contrastive_loss ~= nil)
  assert_eq(tf.VERSION, "3.1.0")
end)
