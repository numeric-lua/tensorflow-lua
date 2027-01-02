--
-- LuaJIT TensorFlow C API runtime.
--
local capi = require("tensorflow.capi")
local Tensor = require("tensorflow.tensor")
local Graph = require("tensorflow.graph")
local Session = require("tensorflow.session")
local GraphBuilder = require("tensorflow.graph_builder")
local Train = require("tensorflow.train")
local Checkpoint = require("tensorflow.checkpoint")
local CheckpointReader = require("tensorflow.checkpoint_reader")
local Ops = require("tensorflow.ops")
local Eager = require("tensorflow.eager")
local Layers = require("tensorflow.layers")
local Losses = require("tensorflow.losses")
local Metrics = require("tensorflow.metrics")
local Schedules = require("tensorflow.schedules")
local Functional = require("tensorflow.functional")
local Bundle = require("tensorflow.bundle")
local Sequential = require("tensorflow.model")
local Saver = require("tensorflow.saver")
local Data = require("tensorflow.data")
local Callbacks = require("tensorflow.callbacks")
local Signal = require("tensorflow.signal")

local tf = {
  VERSION = "3.4.0",
  Tensor = Tensor,
  Graph = Graph,
  Session = Session,
  tensor = Tensor.new,
  complex = Tensor.complex,
}

function tf.placeholder(graph, dtype, shape, name)
  return GraphBuilder.placeholder(graph, dtype, shape, name)
end

function tf.constant(graph, value, name, dtype)
  return Train.constant(graph, value, name, dtype)
end

function tf.variable(graph, initial, name, options)
  return Train.variable(graph, initial, name, options)
end

tf.CheckpointReader = CheckpointReader

function tf.save_checkpoint(session, path, variables)
  return Checkpoint.save(session, path, variables)
end

function tf.save_v2(graph, prefix, variables, name)
  return Train.save_v2(graph, prefix, variables, name)
end

function tf.restore_v2(graph, prefix, variables, name)
  return Train.restore_v2(graph, prefix, variables, name)
end

function tf.load_checkpoint(graph, path, variables)
  return Checkpoint.load(graph, path, variables)
end

function tf.checkpoint_metadata(path)
  return Checkpoint.metadata(path)
end

tf.train = {
  Saver = Saver,
  gradient_descent = function(graph, loss, variables, lr, name, options)
    return Train.gradient_descent(graph, loss, variables, lr, name, options)
  end,
  sgd = function(graph, loss, variables, options)
    return Train.sgd(graph, loss, variables, options)
  end,
  optimizer = function(kind, graph, loss, variables, options)
    return Train.optimizer(kind, graph, loss, variables, options)
  end,
  exponential_moving_average = function(graph, variables, decay, options)
    return Train.exponential_moving_average(graph, variables, decay, options)
  end,
  gradient_accumulation = function(graph, variables, gradients, steps, options)
    return Train.gradient_accumulation(graph, variables, gradients, steps,
      options)
  end,
  apply_gradients = function(kind, graph, variables, gradients, options)
    return Train.apply_gradients(kind, graph, variables, gradients, options)
  end,
  adam = function(graph, loss, variables, options)
    return Train.adam(graph, loss, variables, options)
  end,
  adamw = function(graph, loss, variables, options)
    return Train.adamw(graph, loss, variables, options)
  end,
  amsgrad = function(graph, loss, variables, options)
    return Train.amsgrad(graph, loss, variables, options)
  end,
  nadam = function(graph, loss, variables, options)
    return Train.nadam(graph, loss, variables, options)
  end,
  radam = function(graph, loss, variables, options)
    return Train.radam(graph, loss, variables, options)
  end,
  lion = function(graph, loss, variables, options)
    return Train.lion(graph, loss, variables, options)
  end,
  yogi = function(graph, loss, variables, options)
    return Train.yogi(graph, loss, variables, options)
  end,
  lamb = function(graph, loss, variables, options)
    return Train.lamb(graph, loss, variables, options)
  end,
  lookahead = function(graph, fast, slow, alpha, name)
    return Train.lookahead(graph, fast, slow, alpha, name)
  end,
  adamax = function(graph, loss, variables, options)
    return Train.adamax(graph, loss, variables, options)
  end,
  rmsprop = function(graph, loss, variables, options)
    return Train.rmsprop(graph, loss, variables, options)
  end,
  centered_rmsprop = function(graph, loss, variables, options)
    return Train.centered_rmsprop(graph, loss, variables, options)
  end,
  adagrad = function(graph, loss, variables, options)
    return Train.adagrad(graph, loss, variables, options)
  end,
  adadelta = function(graph, loss, variables, options)
    return Train.adadelta(graph, loss, variables, options)
  end,
  ftrl = function(graph, loss, variables, options)
    return Train.ftrl(graph, loss, variables, options)
  end,
  proximal_adagrad = function(graph, loss, variables, options)
    return Train.proximal_adagrad(graph, loss, variables, options)
  end,
  momentum = function(graph, loss, variables, options)
    return Train.momentum(graph, loss, variables, options)
  end,
  clip_by_norm = function(graph, gradient, clip_norm, name, dtype)
    return Train.clip_by_norm(graph, gradient, clip_norm, name, dtype)
  end,
  clip_by_global_norm = function(graph, gradients, clip_norm, name, dtype)
    return Train.clip_by_global_norm(graph, gradients, clip_norm, name, dtype)
  end,
  clip_by_value = function(graph, gradient, clip_min, clip_max, name, dtype)
    return Train.clip_by_value(graph, gradient, clip_min, clip_max, name, dtype)
  end,
  clip_by_average_norm = function(graph, gradient, clip_norm, name, dtype)
    return Train.clip_by_average_norm(graph, gradient, clip_norm, name, dtype)
  end,
  global_norm = function(graph, gradients, name, dtype)
    return Train.global_norm(graph, gradients, name, dtype)
  end,
  compute_gradients = function(graph, loss, variables, name)
    return Train.compute_gradients(graph, loss, variables, name)
  end,
  average_gradients = function(graph, gradient_sets, name, dtype)
    return Train.average_gradients(graph, gradient_sets, name, dtype)
  end,
}

function tf.gradients(graph, outputs, inputs, grad_ys)
  return GraphBuilder.gradients(graph, outputs, inputs, grad_ys)
end

function tf.add(graph, a, b, name, dtype)
  return GraphBuilder.add(graph, a, b, name, dtype)
end

function tf.matmul(graph, a, b, name, dtype, options)
  if options == nil or
      (options.transpose_a ~= true and options.transpose_b ~= true) then
    return GraphBuilder.matmul(graph, a, b, name, dtype)
  end
  name = name or "MatMul"
  local value_dtype = dtype or (type(a) == "table" and a.dtype) or "float32"
  local desc = GraphBuilder.new_operation(graph, "MatMul", name)
  desc:add_input(a)
  desc:add_input(b)
  desc:set_type("T", value_dtype)
  desc:set_bool("transpose_a", options.transpose_a == true)
  desc:set_bool("transpose_b", options.transpose_b == true)
  local output = desc:finish()
  output.dtype = value_dtype
  return output
end

function tf.sub(graph, a, b, name, dtype)
  return GraphBuilder.sub(graph, a, b, name, dtype)
end

function tf.mul(graph, a, b, name, dtype)
  return GraphBuilder.mul(graph, a, b, name, dtype)
end

function tf.square(graph, a, name, dtype)
  return GraphBuilder.square(graph, a, name, dtype)
end

tf.nn = {
  relu = Ops.relu,
  relu6 = Ops.relu6,
  leaky_relu = Ops.leaky_relu,
  elu = Ops.elu,
  softsign = Ops.softsign,
  selu = Ops.selu,
  sigmoid = Ops.sigmoid,
  tanh = Ops.tanh,
  softmax = Ops.softmax,
  log_softmax = Ops.log_softmax,
  softplus = Ops.softplus,
  gelu = Ops.gelu,
  swish = Ops.swish,
  mish = Ops.mish,
  hard_sigmoid = Ops.hard_sigmoid,
  hard_swish = Ops.hard_swish,
  bias_add = Ops.bias_add,
  l2_loss = Ops.l2_loss,
  crelu = Ops.crelu,
  dropout = Ops.dropout,
  weighted_cross_entropy_with_logits = Ops.weighted_cross_entropy_with_logits,
  l2_normalize = Ops.l2_normalize,
  moments = Ops.moments,
  lrn = Ops.lrn, lrn_grad = Ops.lrn_grad,
  embedding_lookup = Ops.embedding_lookup,
  softmax_cross_entropy_with_logits = Ops.softmax_cross_entropy_with_logits,
  conv2d = Ops.conv2d,
  depthwise_conv2d = Ops.depthwise_conv2d,
  separable_conv2d = Ops.separable_conv2d,
  avg_pool = Ops.avg_pool,
  max_pool = Ops.max_pool,
  sigmoid_cross_entropy_with_logits = Ops.sigmoid_cross_entropy_with_logits,
  sparse_softmax_cross_entropy_with_logits =
    Ops.sparse_softmax_cross_entropy_with_logits,
  log_poisson_loss = Ops.log_poisson_loss,
  compute_average_loss = Ops.compute_average_loss,
  batch_normalization = Ops.batch_normalization,
  fused_batch_norm = Ops.fused_batch_norm,
  fused_batch_norm_v3 = Ops.fused_batch_norm_v3,
  fused_batch_norm_grad = Ops.fused_batch_norm_grad,
  ctc_loss = Ops.ctc_loss,
  ctc_greedy_decoder = Ops.ctc_greedy_decoder,
  ctc_beam_search_decoder = Ops.ctc_beam_search_decoder,
  nce_loss = Ops.nce_loss,
  sampled_softmax_loss = Ops.sampled_softmax_loss,
  log_sigmoid = Ops.log_sigmoid,
  conv1d = Ops.conv1d,
  conv3d = Ops.conv3d,
  conv3d_transpose = Ops.conv3d_transpose,
  max_pool3d = Ops.max_pool3d,
  avg_pool3d = Ops.avg_pool3d,
  conv2d_backprop_input = Ops.conv2d_backprop_input,
  conv2d_backprop_filter = Ops.conv2d_backprop_filter,
  depthwise_conv2d_backprop_input = Ops.depthwise_conv2d_backprop_input,
  depthwise_conv2d_backprop_filter = Ops.depthwise_conv2d_backprop_filter,
  max_pool_with_argmax = Ops.max_pool_with_argmax,
  conv3d_backprop_filter = Ops.conv3d_backprop_filter,
  avg_pool3d_grad = Ops.avg_pool3d_grad,
  max_pool3d_grad = Ops.max_pool3d_grad,
  avg_pool_grad = Ops.avg_pool_grad,
  max_pool_grad = Ops.max_pool_grad,
  max_pool_grad_grad_v2 = Ops.max_pool_grad_grad_v2,
  max_pool3d_grad_grad = Ops.max_pool3d_grad_grad,
  max_pool_grad_grad = Ops.max_pool_grad_grad,
}

tf.image = {
  resize_bilinear = Ops.resize_bilinear,
  resize_nearest_neighbor = Ops.resize_nearest_neighbor,
  resize_bicubic = Ops.resize_bicubic,
  resize_area = Ops.resize_area,
  resize_bilinear_grad = Ops.resize_bilinear_grad,
  resize_bicubic_grad = Ops.resize_bicubic_grad,
  scale_and_translate_grad = Ops.scale_and_translate_grad,
  resize_nearest_neighbor_grad = Ops.resize_nearest_neighbor_grad,
  image_transform = Ops.image_transform,
  image_translate = Ops.image_translate,
  image_scale = Ops.image_scale,
  image_rotate = Ops.image_rotate,
  scale_and_translate = Ops.scale_and_translate,
  crop_and_resize = Ops.crop_and_resize,
  crop_and_resize_grad_image = Ops.crop_and_resize_grad_image,
  crop_and_resize_grad_boxes = Ops.crop_and_resize_grad_boxes,
  encode_png = Ops.encode_png,
  decode_png = Ops.decode_png,
  encode_jpeg = Ops.encode_jpeg,
  decode_jpeg = Ops.decode_jpeg,
  decode_image = Ops.decode_image,
  decode_bmp = Ops.decode_bmp,
  decode_and_crop_jpeg = Ops.decode_and_crop_jpeg,
  decode_gif = Ops.decode_gif,
  extract_jpeg_shape = Ops.extract_jpeg_shape,
  central_crop = Ops.central_crop,
  pad_to_bounding_box = Ops.pad_to_bounding_box,
  flip_left_right = Ops.flip_left_right,
  flip_up_down = Ops.flip_up_down,
  adjust_saturation = Ops.adjust_saturation,
  adjust_hue = Ops.adjust_hue,
  adjust_contrast = Ops.adjust_contrast,
  transpose_image = Ops.transpose_image,
  rgb_to_yiq = Ops.rgb_to_yiq,
  yiq_to_rgb = Ops.yiq_to_rgb,
  rgb_to_yuv = Ops.rgb_to_yuv,
  rgba_to_rgb = Ops.rgba_to_rgb,
  rgb_to_rgba = Ops.rgb_to_rgba,
  convert_image_dtype = Ops.convert_image_dtype,
  yuv_to_rgb = Ops.yuv_to_rgb,
  non_max_suppression = Ops.non_max_suppression,
  non_max_suppression_with_scores = Ops.non_max_suppression_with_scores,
  non_max_suppression_overlaps = Ops.non_max_suppression_overlaps,
  non_max_suppression_padded = Ops.non_max_suppression_padded,
  sample_distorted_bounding_box = Ops.sample_distorted_bounding_box,
  combined_non_max_suppression = Ops.combined_non_max_suppression,
  per_image_standardization = Ops.per_image_standardization,
  adjust_gamma = Ops.adjust_gamma,
  adjust_brightness = Ops.adjust_brightness,
  random_flip_left_right = Ops.random_flip_left_right,
  random_flip_up_down = Ops.random_flip_up_down,
  random_brightness = Ops.random_brightness,
  random_contrast = Ops.random_contrast,
  random_saturation = Ops.random_saturation,
  random_hue = Ops.random_hue,
  encode_jpeg_variable_quality = Ops.encode_jpeg_variable_quality,
  adjust_jpeg_quality = Ops.adjust_jpeg_quality,
  random_jpeg_quality = Ops.random_jpeg_quality,
  random_crop = Ops.random_crop,
  rgb_to_hsv = Ops.rgb_to_hsv,
  hsv_to_rgb = Ops.hsv_to_rgb,
  extract_image_patches = Ops.extract_image_patches,
  extract_glimpse = Ops.extract_glimpse,
  draw_bounding_boxes = Ops.draw_bounding_boxes,
  crop_to_bounding_box = Ops.crop_to_bounding_box,
  resize_with_crop_or_pad = Ops.resize_with_crop_or_pad,
  resize_with_pad = Ops.resize_with_pad,
  rot90 = Ops.rot90,
  rgb_to_grayscale = Ops.rgb_to_grayscale,
  grayscale_to_rgb = Ops.grayscale_to_rgb,
}

tf.debugging = {
  check_numerics = Ops.check_numerics,
  check_numerics_v2 = Ops.check_numerics_v2,
  assert_equal = Ops.assert_equal,
  assert_near = Ops.assert_near,
  assert_positive = Ops.assert_positive,
  assert_non_negative = Ops.assert_non_negative,
  assert_less = Ops.assert_less,
  assert_greater = Ops.assert_greater,
  assert_less_equal = Ops.assert_less_equal,
  assert_rank = Ops.assert_rank,
  assert_shapes = Ops.assert_shapes,
  assert_integer = Ops.assert_integer,
}

tf.signal = {
  hz_to_mel = Signal.hz_to_mel,
  mel_to_hz = Signal.mel_to_hz,
  hz_to_mels = Signal.hz_to_mels,
  mels_to_hz = Signal.mels_to_hz,
  window_values = Signal.window_values,
  stft = Ops.stft,
  inverse_stft = Ops.inverse_stft,
  hann_window = Ops.hann_window,
  hamming_window = Ops.hamming_window,
  kaiser_window = Ops.kaiser_window,
  bartlett_window = Ops.bartlett_window,
  blackman_window = Ops.blackman_window,
  gaussian_window = Ops.gaussian_window,
  bartlett_hann_window = Ops.bartlett_hann_window,
  bohman_window = Ops.bohman_window,
  nuttall_window = Ops.nuttall_window,
  flat_top_window = Ops.flat_top_window,
  vorbis_window = Ops.vorbis_window,
  audio_spectrogram = Ops.audio_spectrogram,
  spectrogram = Ops.spectrogram,
  power_to_db = Ops.power_to_db,
  amplitude_to_db = Ops.amplitude_to_db,
  log_mel_spectrogram = Ops.log_mel_spectrogram,
  mfccs = Ops.mfccs, mfcc = Ops.mfcc,
  mfccs_from_log_mel_spectrograms = Ops.mfccs_from_log_mel_spectrograms,
  linear_to_mel_weight_matrix = Ops.linear_to_mel_weight_matrix,
  encode_wav = Ops.encode_wav,
  decode_wav = Ops.decode_wav,
}

tf.eager = Eager
tf.layers = Layers
tf.losses = Losses
tf.metrics = Metrics
tf.schedules = Schedules
tf.Functional = Functional
tf.save_bundle = Bundle.save
tf.load_bundle = Bundle.load
tf.Sequential = Sequential
tf.callbacks = Callbacks
tf.io = {
  read_file = Ops.read_file,
  write_file = Ops.write_file,
  matching_files = Ops.matching_files,
  serialize_tensor = Ops.serialize_tensor,
  parse_tensor = Ops.parse_tensor,
  encode_base64 = Ops.encode_base64,
  decode_base64 = Ops.decode_base64,
}
tf.data = Data
tf.depth_to_space = Ops.depth_to_space
tf.space_to_depth = Ops.space_to_depth
tf.space_to_batch_nd = Ops.space_to_batch_nd
tf.batch_to_space_nd = Ops.batch_to_space_nd
tf.reshape = Ops.reshape
tf.transpose = Ops.transpose
tf.expand_dims = Ops.expand_dims
tf.squeeze = Ops.squeeze
tf.split = Ops.split
tf.pad = Ops.pad
tf.tile = Ops.tile
tf.broadcast_to = Ops.broadcast_to
tf.roll = Ops.roll
tf.fftshift = Ops.fftshift
tf.rgba_to_rgb = Ops.rgba_to_rgb
tf.rgb_to_rgba = Ops.rgb_to_rgba
tf.convert_image_dtype = Ops.convert_image_dtype
tf.resize_bicubic_grad = Ops.resize_bicubic_grad
tf.scale_and_translate_grad = Ops.scale_and_translate_grad
tf.rgb_to_yiq = Ops.rgb_to_yiq
tf.yiq_to_rgb = Ops.yiq_to_rgb
tf.rgb_to_yuv = Ops.rgb_to_yuv
tf.yuv_to_rgb = Ops.yuv_to_rgb
tf.ifftshift = Ops.ifftshift
tf.where = Ops.where
tf.stack = Ops.stack
tf.unstack = Ops.unstack
tf.slice = Ops.slice
tf.strided_slice = Ops.strided_slice
tf.reverse = Ops.reverse
tf.invert_permutation = Ops.invert_permutation
tf.reverse_sequence = Ops.reverse_sequence
tf.gather = Ops.gather
tf.boolean_mask = Ops.boolean_mask
tf.gather_nd = Ops.gather_nd
tf.scatter_nd = Ops.scatter_nd
tf.tensor_strided_slice_update = Ops.tensor_strided_slice_update
tf.tensor_scatter_nd_update = Ops.tensor_scatter_nd_update
tf.tensor_scatter_nd_add = Ops.tensor_scatter_nd_add
tf.tensor_scatter_nd_sub = Ops.tensor_scatter_nd_sub
tf.tensor_scatter_nd_min = Ops.tensor_scatter_nd_min
tf.tensor_scatter_nd_max = Ops.tensor_scatter_nd_max
tf.unique = Ops.unique
tf.unique_with_counts = Ops.unique_with_counts
tf.sequence_mask = Ops.sequence_mask
tf.cast = Ops.cast
tf.clip_by_value = Ops.clip_by_value
tf.maximum = Ops.maximum
tf.minimum = Ops.minimum
tf.squared_difference = Ops.squared_difference
tf.histogram_fixed_width = Ops.histogram_fixed_width
tf.dense_bincount = Ops.dense_bincount
tf.unique_v2 = Ops.unique_v2
tf.unique_with_counts_v2 = Ops.unique_with_counts_v2

tf.sparse_softmax = Ops.sparse_softmax
tf.sparse_reshape = Ops.sparse_reshape
tf.sparse_add = Ops.sparse_add
tf.sparse_reorder = Ops.sparse_reorder
tf.sparse_sparse_minimum = Ops.sparse_sparse_minimum
tf.sparse_sparse_maximum = Ops.sparse_sparse_maximum
tf.dense_count_sparse_output = Ops.dense_count_sparse_output
tf.random_index_shuffle = Ops.random_index_shuffle
tf.sparse_bincount = Ops.sparse_bincount
tf.sparse_count_sparse_output = Ops.sparse_count_sparse_output
tf.sparse_add_grad = Ops.sparse_add_grad
tf.sparse_fill_empty_rows_grad = Ops.sparse_fill_empty_rows_grad
tf.sparse_segment_sum_grad_v2 = Ops.sparse_segment_sum_grad_v2
tf.sparse_segment_mean_grad_v2 = Ops.sparse_segment_mean_grad_v2
tf.sparse_segment_sqrt_n_grad_v2 = Ops.sparse_segment_sqrt_n_grad_v2
tf.sparse_segment_sum_grad = Ops.sparse_segment_sum_grad
tf.sparse_segment_mean_grad = Ops.sparse_segment_mean_grad
tf.sparse_segment_sqrt_n_grad = Ops.sparse_segment_sqrt_n_grad
tf.sparse_to_dense = Ops.sparse_to_dense
tf.sparse_matmul = Ops.sparse_matmul
tf.sparse_slice_grad = Ops.sparse_slice_grad

tf.sparse_tensor_dense_matmul = Ops.sparse_tensor_dense_matmul
tf.sparse_tensor_dense_add = Ops.sparse_tensor_dense_add
tf.sparse_concat = Ops.sparse_concat

tf.sparse_dense_cwise_add = Ops.sparse_dense_cwise_add
tf.sparse_dense_cwise_mul = Ops.sparse_dense_cwise_mul
tf.sparse_dense_cwise_div = Ops.sparse_dense_cwise_div
tf.sparse_slice = Ops.sparse_slice

tf.sparse_fill_empty_rows = Ops.sparse_fill_empty_rows
tf.sparse_reduce_sum_sparse = Ops.sparse_reduce_sum_sparse
tf.sparse_reduce_max_sparse = Ops.sparse_reduce_max_sparse

tf.sparse_reduce_sum = Ops.sparse_reduce_sum
tf.sparse_reduce_max = Ops.sparse_reduce_max

tf.pad_constant = Ops.pad_constant
tf.mirror_pad = Ops.mirror_pad
tf.mirror_pad_grad = Ops.mirror_pad_grad
tf.conjugate_transpose = Ops.conjugate_transpose
tf.population_count = Ops.population_count
tf.list_diff = Ops.list_diff
tf.igamma_grad_a = Ops.igamma_grad_a
tf.dawsn = Ops.dawsn
tf.dynamic_partition = Ops.dynamic_partition
tf.dynamic_stitch = Ops.dynamic_stitch
tf.parallel_concat = Ops.parallel_concat
tf.quantize_and_dequantize_v2 = Ops.quantize_and_dequantize_v2
tf.quantize_and_dequantize_v3 = Ops.quantize_and_dequantize_v3
tf.fake_quant_with_min_max_args_gradient = Ops.fake_quant_with_min_max_args_gradient
tf.fake_quant_with_min_max_vars_gradient = Ops.fake_quant_with_min_max_vars_gradient
tf.fake_quant_with_min_max_vars_per_channel_gradient = Ops.fake_quant_with_min_max_vars_per_channel_gradient
tf.quantize_and_dequantize_v4 = Ops.quantize_and_dequantize_v4
tf.quantize_and_dequantize_v4_grad = Ops.quantize_and_dequantize_v4_grad
tf.expint = Ops.expint
tf.fresnel_cos = Ops.fresnel_cos
tf.fresnel_sin = Ops.fresnel_sin
tf.spence = Ops.spence
tf.lrn_grad = Ops.lrn_grad
tf.fingerprint = Ops.fingerprint
tf.inv_grad = Ops.inv_grad

tf.stateless_random_get_key_counter = Ops.stateless_random_get_key_counter
tf.stateless_random_get_key_counter_alg =
  Ops.stateless_random_get_key_counter_alg
tf.stateless_random_get_alg = Ops.stateless_random_get_alg

tf.broadcast_args = Ops.broadcast_args
tf.broadcast_dynamic_shape = Ops.broadcast_dynamic_shape

tf.count_nonzero = Ops.count_nonzero
tf.zero_fraction = Ops.zero_fraction

tf.meshgrid = Ops.meshgrid
tf.unravel_index = Ops.unravel_index

tf.lower_bound = Ops.lower_bound
tf.upper_bound = Ops.upper_bound
tf.searchsorted = Ops.searchsorted

tf.hard_swish = Ops.hard_swish
tf.log_poisson_loss = Ops.log_poisson_loss
tf.max_pool_grad_grad_v2 = Ops.max_pool_grad_grad_v2
tf.mish = Ops.mish
tf.swish = Ops.swish

tf.ctc_greedy_decoder = Ops.ctc_greedy_decoder
tf.ctc_beam_search_decoder = Ops.ctc_beam_search_decoder
tf.sampled_softmax_loss = Ops.sampled_softmax_loss
tf.conv3d_transpose = Ops.conv3d_transpose
tf.conv3d_backprop_filter = Ops.conv3d_backprop_filter

tf.depthwise_conv2d_backprop_input = Ops.depthwise_conv2d_backprop_input
tf.depthwise_conv2d_backprop_filter = Ops.depthwise_conv2d_backprop_filter
tf.max_pool3d_grad = Ops.max_pool3d_grad
tf.max_pool_grad_grad = Ops.max_pool_grad_grad
tf.max_pool3d_grad_grad = Ops.max_pool3d_grad_grad

tf.compute_average_loss = Ops.compute_average_loss
tf.batch_normalization = Ops.batch_normalization
tf.fused_batch_norm_v3 = Ops.fused_batch_norm_v3
tf.fused_batch_norm_grad = Ops.fused_batch_norm_grad
tf.avg_pool3d_grad = Ops.avg_pool3d_grad

tf.avg_pool_grad = Ops.avg_pool_grad
tf.max_pool_grad = Ops.max_pool_grad
tf.conv2d_backprop_input = Ops.conv2d_backprop_input
tf.conv2d_backprop_filter = Ops.conv2d_backprop_filter
tf.fused_batch_norm = Ops.fused_batch_norm

tf.conv1d = Ops.conv1d
tf.conv3d = Ops.conv3d
tf.separable_conv2d = Ops.separable_conv2d
tf.ctc_loss = Ops.ctc_loss
tf.nce_loss = Ops.nce_loss

tf.avg_pool = Ops.avg_pool
tf.max_pool = Ops.max_pool
tf.avg_pool3d = Ops.avg_pool3d
tf.max_pool3d = Ops.max_pool3d
tf.max_pool_with_argmax = Ops.max_pool_with_argmax

tf.sigmoid = Ops.sigmoid
tf.tanh = Ops.tanh
tf.leaky_relu = Ops.leaky_relu
tf.softsign = Ops.softsign
tf.hard_sigmoid = Ops.hard_sigmoid

tf.log_sigmoid = Ops.log_sigmoid
tf.sigmoid_cross_entropy_with_logits =
  Ops.sigmoid_cross_entropy_with_logits
tf.softmax_cross_entropy_with_logits =
  Ops.softmax_cross_entropy_with_logits
tf.sparse_softmax_cross_entropy_with_logits =
  Ops.sparse_softmax_cross_entropy_with_logits
tf.weighted_cross_entropy_with_logits =
  Ops.weighted_cross_entropy_with_logits

tf.bias_add = Ops.bias_add
tf.moments = Ops.moments
tf.lrn = Ops.lrn
tf.embedding_lookup = Ops.embedding_lookup
tf.crelu = Ops.crelu

tf.selu = Ops.selu
tf.gelu = Ops.gelu
tf.softplus = Ops.softplus
tf.dropout = Ops.dropout
tf.l2_loss = Ops.l2_loss

tf.softmax = Ops.softmax
tf.log_softmax = Ops.log_softmax
tf.relu = Ops.relu
tf.relu6 = Ops.relu6
tf.elu = Ops.elu

tf.bitcast = Ops.bitcast
tf.approximate_equal = Ops.approximate_equal
tf.identity_n = Ops.identity_n
tf.prevent_gradient = Ops.prevent_gradient
tf.bias_add_grad = Ops.bias_add_grad
tf.leaky_relu_grad = Ops.leaky_relu_grad
tf.selu_grad = Ops.selu_grad
tf.relu_grad = Ops.relu_grad
tf.relu6_grad = Ops.relu6_grad
tf.elu_grad = Ops.elu_grad
tf.softplus_grad = Ops.softplus_grad
tf.tanh_grad = Ops.tanh_grad
tf.sigmoid_grad = Ops.sigmoid_grad
tf.softsign_grad = Ops.softsign_grad
tf.rsqrt_grad = Ops.rsqrt_grad
tf.sqrt_grad = Ops.sqrt_grad
tf.reciprocal_grad = Ops.reciprocal_grad
tf.equal = Ops.equal
tf.not_equal = Ops.not_equal
tf.greater = Ops.greater
tf.greater_equal = Ops.greater_equal
tf.less = Ops.less
tf.less_equal = Ops.less_equal
tf.logical_and = Ops.logical_and
tf.logical_or = Ops.logical_or
tf.logical_xor = Ops.logical_xor
tf.logical_not = Ops.logical_not
tf.shape = Ops.shape
tf.rank = Ops.rank
tf.size = Ops.size
tf.ensure_shape = Ops.ensure_shape
tf.div = Ops.div
tf.pow = Ops.pow
tf.atan2 = Ops.atan2
tf.bitwise_and = Ops.bitwise_and
tf.bitwise_or = Ops.bitwise_or
tf.bitwise_xor = Ops.bitwise_xor
tf.left_shift = Ops.left_shift
tf.right_shift = Ops.right_shift
tf.invert = Ops.invert
tf.concat = Ops.concat
tf.abs = Ops.abs
tf.add_n = Ops.add_n
tf.zeros_like = Ops.zeros_like
tf.ones_like = Ops.ones_like
tf.diag = Ops.diag
tf.diag_part = Ops.diag_part
tf.matrix_diag = Ops.matrix_diag
tf.matrix_diag_part = Ops.matrix_diag_part
tf.trace = Ops.trace
tf.eye = Ops.eye
tf.matrix_band_part = Ops.matrix_band_part
tf.matrix_set_diag = Ops.matrix_set_diag
tf.matrix_inverse = Ops.matrix_inverse
tf.matrix_square_root = Ops.matrix_square_root
tf.matrix_logarithm = Ops.matrix_logarithm
tf.matrix_power = Ops.matrix_power
tf.matrix_exponential = Ops.matrix_exponential
tf.matvec = Ops.matvec
tf.vecmat = Ops.vecmat
tf.outer = Ops.outer
tf.tensordot = Ops.tensordot
tf.matrix_transpose = Ops.matrix_transpose
tf.matrix_rank = Ops.matrix_rank
tf.matrix_determinant = Ops.matrix_determinant
tf.eigh = Ops.eigh
tf.eigvalsh = Ops.eigvalsh
tf.log_matrix_determinant = Ops.log_matrix_determinant
tf.logdet = Ops.logdet
tf.slogdet = Ops.slogdet
tf.matrix_solve = Ops.matrix_solve
tf.matrix_solve_ls = Ops.matrix_solve_ls
tf.cholesky = Ops.cholesky
tf.cholesky_grad = Ops.cholesky_grad
tf.cholesky_solve = Ops.cholesky_solve
tf.matrix_triangular_solve = Ops.matrix_triangular_solve
tf.banded_triangular_solve = Ops.banded_triangular_solve
tf.tridiagonal_matmul = Ops.tridiagonal_matmul
tf.tridiagonal_solve = Ops.tridiagonal_solve
tf.qr = Ops.qr
tf.lu = Ops.lu
tf.self_adjoint_eig = Ops.self_adjoint_eig
tf.eig = Ops.eig
tf.eigvals = Ops.eigvals
tf.svd = Ops.svd
tf.pinv = Ops.pinv
tf.identity = Ops.identity
tf.complex_tensor = Ops.complex
tf.complex = Tensor.complex
tf.conj = Ops.conj
tf.complex_abs = Ops.complex_abs
tf.real = Ops.real
tf.imag = Ops.imag
tf.fft = Ops.fft
tf.ifft = Ops.ifft
tf.fft2d = Ops.fft2d
tf.ifft2d = Ops.ifft2d
tf.fft3d = Ops.fft3d
tf.stft = Ops.stft
tf.inverse_stft = Ops.inverse_stft
tf.fftnd = Ops.fftnd
tf.ifftnd = Ops.ifftnd
tf.ifft3d = Ops.ifft3d
tf.rfft = Ops.rfft
tf.irfft = Ops.irfft
tf.rfft2d = Ops.rfft2d
tf.rfft3d = Ops.rfft3d
tf.irfft3d = Ops.irfft3d
tf.irfft2d = Ops.irfft2d
tf.stop_gradient = Ops.stop_gradient
tf.batch_matmul = Ops.batch_matmul
tf.einsum = Ops.einsum
tf.registered_ops = Ops.registered_ops
tf.fill = Ops.fill
tf.zeros = Ops.zeros
tf.ones = Ops.ones
tf.random_uniform = Ops.random_uniform
tf.random_uniform_int = Ops.random_uniform_int
tf.stateless_random_uniform_v2 = Ops.stateless_random_uniform_v2
tf.stateless_random_normal_v2 = Ops.stateless_random_normal_v2
tf.stateless_random_truncated_normal_v2 = Ops.stateless_random_truncated_normal_v2
tf.stateless_random_uniform_full_int_v2 = Ops.stateless_random_uniform_full_int_v2
tf.stateless_random_gamma_v3 = Ops.stateless_random_gamma_v3
tf.stateless_random_uniform_int = Ops.stateless_random_uniform_int
tf.random_gamma_grad = Ops.random_gamma_grad
tf.stateless_multinomial = Ops.stateless_multinomial
tf.random_normal = Ops.random_normal
tf.truncated_normal = Ops.truncated_normal
tf.parameterized_truncated_normal = Ops.parameterized_truncated_normal
tf.random_shuffle = Ops.random_shuffle
tf.random_poisson = Ops.random_poisson
tf.random_gamma = Ops.random_gamma
tf.stateless_uniform = Ops.stateless_uniform
tf.stateless_normal = Ops.stateless_normal
tf.stateless_random_binomial = Ops.stateless_random_binomial
tf.stateless_truncated_normal = Ops.stateless_truncated_normal
tf.stateless_shuffle = Ops.stateless_shuffle
tf.stateless_random_uniform_full_int =
  Ops.stateless_random_uniform_full_int
tf.stateless_random_gamma = Ops.stateless_random_gamma
tf.stateless_random_poisson = Ops.stateless_random_poisson
tf.cumsum = Ops.cumsum
tf.cumprod = Ops.cumprod
tf.cumulative_logsumexp = Ops.cumulative_logsumexp
tf.range = Ops.range
tf.linspace = Ops.linspace
tf.reduce_mean = Ops.reduce_mean
tf.reduce_sum = Ops.reduce_sum
tf.reduce_logsumexp = Ops.reduce_logsumexp
tf.reduce_prod = Ops.reduce_prod
tf.reduce_max = Ops.reduce_max
tf.reduce_min = Ops.reduce_min
tf.reduce_variance = Ops.reduce_variance
tf.reduce_stddev = Ops.reduce_stddev
tf.norm = Ops.norm
tf.l2_normalize = Ops.l2_normalize
tf.global_norm = Ops.global_norm
tf.reduce_all = Ops.reduce_all
tf.reduce_any = Ops.reduce_any
tf.argmax = Ops.argmax
tf.argmin = Ops.argmin
tf.top_k = Ops.top_k
tf.sort = Ops.sort
tf.argsort = Ops.argsort
tf.in_top_k = Ops.in_top_k
tf.bincount = Ops.bincount
tf.segment_sum = Ops.segment_sum
tf.segment_mean = Ops.segment_mean
tf.segment_min = Ops.segment_min
tf.segment_max = Ops.segment_max
tf.segment_prod = Ops.segment_prod
tf.sparse_segment_sum = Ops.sparse_segment_sum
tf.sparse_segment_mean = Ops.sparse_segment_mean
tf.sparse_segment_sqrt_n = Ops.sparse_segment_sqrt_n
tf.sparse_segment_sum_with_num_segments =
  Ops.sparse_segment_sum_with_num_segments
tf.sparse_segment_mean_with_num_segments =
  Ops.sparse_segment_mean_with_num_segments
tf.sparse_segment_sqrt_n_with_num_segments =
  Ops.sparse_segment_sqrt_n_with_num_segments
tf.unsorted_segment_sum = Ops.unsorted_segment_sum
tf.unsorted_segment_min = Ops.unsorted_segment_min
tf.unsorted_segment_max = Ops.unsorted_segment_max
tf.unsorted_segment_prod = Ops.unsorted_segment_prod
tf.unsorted_segment_join = Ops.unsorted_segment_join
tf.string_length = Ops.string_length
tf.substr = Ops.substr
tf.string_to_number = Ops.string_to_number
tf.encode_base64 = Ops.encode_base64
tf.bucketize = Ops.bucketize
tf.decode_base64 = Ops.decode_base64
tf.dilation2d = Ops.dilation2d
tf.dilation2d_backprop_input = Ops.dilation2d_backprop_input
tf.dilation2d_backprop_filter = Ops.dilation2d_backprop_filter
tf.accumulate_n_v2 = Ops.accumulate_n_v2
tf.mfcc = Ops.mfcc
tf.data_format_dim_map = Ops.data_format_dim_map
tf.data_format_vec_permute = Ops.data_format_vec_permute
tf.euclidean_norm = Ops.euclidean_norm
tf.tile_grad = Ops.tile_grad
tf.check_numerics_v2 = Ops.check_numerics_v2
tf.decode_compressed = Ops.decode_compressed
tf.decode_json_example = Ops.decode_json_example
tf.decode_padded_raw = Ops.decode_padded_raw
tf.string_lower = Ops.string_lower
tf.string_upper = Ops.string_upper
tf.regex_replace = Ops.regex_replace
tf.regex_full_match = Ops.regex_full_match
tf.static_regex_full_match = Ops.static_regex_full_match
tf.static_regex_replace = Ops.static_regex_replace
tf.string_join = Ops.string_join
tf.reduce_join = Ops.reduce_join
tf.ngrams = Ops.ngrams
tf.string_format = Ops.string_format
tf.string_split = Ops.string_split
tf.string_split_v2 = Ops.string_split_v2
tf.bytes_split = Ops.bytes_split
tf.unicode_decode = Ops.unicode_decode
tf.unicode_script = Ops.unicode_script
tf.unicode_decode_with_offsets = Ops.unicode_decode_with_offsets
tf.unsorted_segment_join = Ops.unsorted_segment_join
tf.unicode_split = Ops.unicode_split
tf.unicode_encode = Ops.unicode_encode
tf.unicode_transcode = Ops.unicode_transcode
tf.as_string = Ops.as_string
tf.string_strip = Ops.string_strip
tf.string_to_hash_bucket = Ops.string_to_hash_bucket
tf.string_to_hash_bucket_fast = Ops.string_to_hash_bucket_fast
tf.string_to_hash_bucket_strong = Ops.string_to_hash_bucket_strong
tf.conv2d_transpose = Ops.conv2d_transpose
tf.conv2d = Ops.conv2d
tf.depthwise_conv2d = Ops.depthwise_conv2d
tf.cross = Ops.cross
tf.one_hot = Ops.one_hot
tf.exp = Ops.exp
tf.sin = Ops.sin
tf.cos = Ops.cos
tf.tan = Ops.tan
tf.acos = Ops.acos
tf.asin = Ops.asin
tf.atan = Ops.atan
tf.sinh = Ops.sinh
tf.cosh = Ops.cosh
tf.asinh = Ops.asinh
tf.acosh = Ops.acosh
tf.atanh = Ops.atanh
tf.log1p = Ops.log1p
tf.expm1 = Ops.expm1
tf.log = Ops.log
tf.sqrt = Ops.sqrt
tf.erf = Ops.erf
tf.erfc = Ops.erfc
tf.lgamma = Ops.lgamma
tf.digamma = Ops.digamma
tf.erfinv = Ops.erfinv
tf.ndtri = Ops.ndtri
tf.rint = Ops.rint
tf.angle = Ops.angle
tf.bessel_i0 = Ops.bessel_i0
tf.bessel_i1 = Ops.bessel_i1
tf.bessel_j0 = Ops.bessel_j0
tf.bessel_y0 = Ops.bessel_y0
tf.bessel_k0 = Ops.bessel_k0
tf.bessel_j1 = Ops.bessel_j1
tf.bessel_y1 = Ops.bessel_y1
tf.bessel_k1 = Ops.bessel_k1
tf.bessel_i0e = Ops.bessel_i0e
tf.bessel_i1e = Ops.bessel_i1e
tf.bessel_k0e = Ops.bessel_k0e
tf.bessel_k1e = Ops.bessel_k1e
tf.zeta = Ops.zeta
tf.igamma = Ops.igamma
tf.igammac = Ops.igammac
tf.polygamma = Ops.polygamma
tf.xlogy = Ops.xlogy
tf.nextafter = Ops.next_after
tf.lbeta = Ops.lbeta
tf.quantize = Ops.quantize
tf.dequantize = Ops.dequantize
tf.fake_quant_with_min_max_args = Ops.fake_quant_with_min_max_args
tf.fake_quant_with_min_max_vars = Ops.fake_quant_with_min_max_vars
tf.fake_quant_with_min_max_vars_per_channel =
  Ops.fake_quant_with_min_max_vars_per_channel
tf.is_non_decreasing = Ops.is_non_decreasing
tf.is_strictly_increasing = Ops.is_strictly_increasing
tf.xdivy = Ops.xdivy
tf.xlog1py = Ops.xlog1py
tf.next_after = Ops.next_after
tf.floor_mod = Ops.floor_mod
tf.floor_div = Ops.floor_div
tf.truncate_div = Ops.truncate_div
tf.truncate_mod = Ops.truncate_mod
tf.divide_no_nan = Ops.divide_no_nan
tf.reciprocal_no_nan = Ops.reciprocal_no_nan
tf.betainc = Ops.betainc
tf.is_nan = Ops.is_nan
tf.is_inf = Ops.is_inf
tf.is_finite = Ops.is_finite
tf.floor = Ops.floor
tf.ceil = Ops.ceil
tf.round = Ops.round
tf.sign = Ops.sign
tf.rsqrt = Ops.rsqrt
tf.reciprocal = Ops.reciprocal

tf.math = {
  add = tf.add, sub = tf.sub, mul = tf.mul, div = tf.div, pow = tf.pow,
  abs = tf.abs, square = tf.square, sqrt = tf.sqrt, rsqrt = tf.rsqrt,
  exp = tf.exp, log = tf.log, log1p = tf.log1p, expm1 = tf.expm1,
  sin = tf.sin, cos = tf.cos, tan = tf.tan, asin = tf.asin, acos = tf.acos,
  atan = tf.atan, atan2 = tf.atan2, sinh = tf.sinh, cosh = tf.cosh,
  tanh = tf.tanh, asinh = tf.asinh, acosh = tf.acosh, atanh = tf.atanh,
  sigmoid = tf.sigmoid, relu = tf.relu, relu6 = tf.relu6, elu = tf.elu,
  selu = tf.selu, softplus = tf.softplus, softsign = tf.softsign,
  leaky_relu = tf.leaky_relu, gelu = tf.gelu, swish = tf.swish, mish = tf.mish,
  hard_sigmoid = tf.hard_sigmoid, hard_swish = tf.hard_swish,
  softmax = tf.softmax, log_softmax = tf.log_softmax,
  maximum = tf.maximum, minimum = tf.minimum, sign = tf.sign, round = tf.round,
  floor = tf.floor, ceil = tf.ceil, rint = tf.rint, is_nan = tf.is_nan,
  is_inf = tf.is_inf, is_finite = tf.is_finite, equal = tf.equal,
  reduce_sum = tf.reduce_sum, reduce_mean = tf.reduce_mean,
  reduce_max = tf.reduce_max, reduce_min = tf.reduce_min,
  argmax = tf.argmax, argmin = tf.argmin, cumsum = tf.cumsum,
  cumprod = tf.cumprod,
}

tf.math.special = {
  bessel_i0 = tf.bessel_i0, bessel_i1 = tf.bessel_i1,
  bessel_k0 = tf.bessel_k0, bessel_k1 = tf.bessel_k1,
  bessel_i0e = tf.bessel_i0e, bessel_i1e = tf.bessel_i1e,
  bessel_k0e = tf.bessel_k0e, bessel_k1e = tf.bessel_k1e,
  erf = tf.erf, erfc = tf.erfc, erfinv = tf.erfinv, ndtri = tf.ndtri,
  lgamma = tf.lgamma, digamma = tf.digamma, polygamma = tf.polygamma,
  zeta = tf.zeta, igamma = tf.igamma, igammac = tf.igammac,
  betainc = tf.betainc, lbeta = tf.lbeta, xlogy = tf.xlogy,
  xlog1py = tf.xlog1py, xdivy = tf.xdivy,
}

tf.bitwise = {
  bitwise_and = tf.bitwise_and, bitwise_or = tf.bitwise_or,
  bitwise_xor = tf.bitwise_xor, invert = tf.invert,
  left_shift = tf.left_shift, right_shift = tf.right_shift,
}

tf.quantization = {
  quantize = tf.quantize, dequantize = tf.dequantize,
  quantize_and_dequantize_v4 = tf.quantize_and_dequantize_v4,
  quantize_and_dequantize_v3 = tf.quantize_and_dequantize_v3,
  quantize_and_dequantize_v2 = tf.quantize_and_dequantize_v2,
  fake_quant_with_min_max_args = tf.fake_quant_with_min_max_args,
  fake_quant_with_min_max_vars = tf.fake_quant_with_min_max_vars,
  fake_quant_with_min_max_vars_per_channel =
    tf.fake_quant_with_min_max_vars_per_channel,
}

tf.dtypes = {
  cast = tf.cast, complex = tf.complex,
  complex_tensor = tf.complex_tensor,
  string_to_number = tf.string_to_number, as_string = tf.as_string,
  complex_abs = tf.complex_abs,
}

tf.linalg = {
  inv = tf.matrix_inverse, determinant = tf.matrix_determinant,
  det = tf.matrix_determinant,
  matrix_inverse = tf.matrix_inverse,
  matrix_determinant = tf.matrix_determinant,
  matrix_solve = tf.matrix_solve, solve = tf.matrix_solve,
  matrix_solve_ls = tf.matrix_solve_ls, cholesky = tf.cholesky,
  cholesky_solve = tf.cholesky_solve, cholesky_grad = tf.cholesky_grad,
  qr = tf.qr, lu = tf.lu, eig = tf.eig, eigvals = tf.eigvals,
  self_adjoint_eig = tf.self_adjoint_eig, eigh = tf.eigh,
  eigvalsh = tf.eigvalsh, svd = tf.svd, pinv = tf.pinv,
  matrix_rank = tf.matrix_rank, logdet = tf.logdet, slogdet = tf.slogdet,
  matrix_diag = tf.matrix_diag, matrix_diag_part = tf.matrix_diag_part,
  matrix_set_diag = tf.matrix_set_diag, matrix_band_part = tf.matrix_band_part,
  matrix_transpose = tf.matrix_transpose,
  conjugate_transpose = tf.conjugate_transpose, matvec = tf.matvec,
  vecmat = tf.vecmat, outer = tf.outer, tensordot = tf.tensordot,
  trace = tf.trace, diag = tf.diag, diag_part = tf.diag_part,
  banded_triangular_solve = tf.banded_triangular_solve,
  tridiagonal_solve = tf.tridiagonal_solve,
  tridiagonal_matmul = tf.tridiagonal_matmul,
  matrix_triangular_solve = tf.matrix_triangular_solve,
  eye = tf.eye, matrix_power = tf.matrix_power,
  log_matrix_determinant = tf.log_matrix_determinant,
  matrix_logarithm = tf.matrix_logarithm,
  matrix_exponential = tf.matrix_exponential,
  matrix_square_root = tf.matrix_square_root,
}

tf.strings = {
  as_string = tf.as_string, format = tf.string_format, join = tf.string_join,
  length = tf.string_length, split = tf.string_split,
  split_v2 = tf.string_split_v2,
  bytes_split = tf.bytes_split, substr = tf.substr,
  to_number = tf.string_to_number, lower = tf.string_lower,
  upper = tf.string_upper, strip = tf.string_strip,
  regex_replace = tf.regex_replace, regex_full_match = tf.regex_full_match,
  static_regex_replace = tf.static_regex_replace,
  static_regex_full_match = tf.static_regex_full_match,
  reduce_join = tf.reduce_join, ngrams = tf.ngrams,
  unicode_decode = tf.unicode_decode, unicode_decode_with_offsets =
    tf.unicode_decode_with_offsets,
  unicode_encode = tf.unicode_encode, unicode_script = tf.unicode_script,
  unicode_split = tf.unicode_split, unicode_transcode = tf.unicode_transcode,
  to_hash_bucket = tf.string_to_hash_bucket,
  to_hash_bucket_fast = tf.string_to_hash_bucket_fast,
  to_hash_bucket_strong = tf.string_to_hash_bucket_strong,
  encode_base64 = tf.encode_base64, decode_base64 = tf.decode_base64,
}

tf.random = {
  uniform = tf.random_uniform, uniform_int = tf.random_uniform_int,
  normal = tf.random_normal,
  truncated_normal = tf.truncated_normal,
  parameterized_truncated_normal = tf.parameterized_truncated_normal,
  shuffle = tf.random_shuffle, gamma = tf.random_gamma,
  gamma_grad = tf.random_gamma_grad,
  poisson = tf.random_poisson, stateless_uniform = tf.stateless_uniform,
  stateless_normal = tf.stateless_normal,
  stateless_truncated_normal = tf.stateless_truncated_normal,
  stateless_random_uniform_full_int = tf.stateless_random_uniform_full_int,
  stateless_random_uniform_int = tf.stateless_random_uniform_int,
  stateless_multinomial = tf.stateless_multinomial,
  stateless_uniform_v2 = tf.stateless_random_uniform_v2,
  stateless_normal_v2 = tf.stateless_random_normal_v2,
  stateless_truncated_normal_v2 = tf.stateless_random_truncated_normal_v2,
  stateless_random_uniform_full_int_v2 = tf.stateless_random_uniform_full_int_v2,
  stateless_random_gamma_v3 = tf.stateless_random_gamma_v3,
  stateless_random_gamma = tf.stateless_random_gamma,
  stateless_random_poisson = tf.stateless_random_poisson,
  stateless_random_binomial = tf.stateless_random_binomial,
  stateless_shuffle = tf.stateless_shuffle,
  stateless_random_get_key_counter = tf.stateless_random_get_key_counter,
  stateless_random_get_key_counter_alg =
    tf.stateless_random_get_key_counter_alg,
  stateless_random_get_alg = tf.stateless_random_get_alg,
}

tf.random.stateless = {
  uniform = tf.stateless_uniform, normal = tf.stateless_normal,
  truncated_normal = tf.stateless_truncated_normal,
  random_uniform_full_int = tf.stateless_random_uniform_full_int,
  uniform_int = tf.stateless_random_uniform_int,
  multinomial = tf.stateless_multinomial,
  uniform_v2 = tf.stateless_random_uniform_v2,
  normal_v2 = tf.stateless_random_normal_v2,
  truncated_normal_v2 = tf.stateless_random_truncated_normal_v2,
  random_uniform_full_int_v2 = tf.stateless_random_uniform_full_int_v2,
  gamma_v3 = tf.stateless_random_gamma_v3,
  gamma = tf.stateless_random_gamma, poisson = tf.stateless_random_poisson,
  binomial = tf.stateless_random_binomial, shuffle = tf.stateless_shuffle,
  get_key_counter = tf.stateless_random_get_key_counter,
  get_key_counter_alg = tf.stateless_random_get_key_counter_alg,
  get_alg = tf.stateless_random_get_alg,
  index_shuffle = tf.random_index_shuffle,
}

tf.audio = {
  encode_wav = Ops.encode_wav,
  decode_wav = Ops.decode_wav,
  audio_spectrogram = Ops.audio_spectrogram,
}

tf.sparse = {
  to_dense = tf.sparse_to_dense,
  fill_empty_rows = tf.sparse_fill_empty_rows,
  reduce_sum = tf.sparse_reduce_sum,
  reduce_max = tf.sparse_reduce_max,
  reduce_sum_sparse = tf.sparse_reduce_sum_sparse,
  reduce_max_sparse = tf.sparse_reduce_max_sparse,
  softmax = tf.sparse_softmax,
  reshape = tf.sparse_reshape,
  add = tf.sparse_add,
  reorder = tf.sparse_reorder,
  dense_cwise_add = tf.sparse_dense_cwise_add,
  dense_cwise_mul = tf.sparse_dense_cwise_mul,
  dense_cwise_div = tf.sparse_dense_cwise_div,
  slice = tf.sparse_slice,
  tensor_dense_matmul = tf.sparse_tensor_dense_matmul,
  tensor_dense_add = tf.sparse_tensor_dense_add,
  concat = tf.sparse_concat,
  matmul = tf.sparse_matmul,
  slice_grad = tf.sparse_slice_grad,
  add_grad = tf.sparse_add_grad,
  fill_empty_rows_grad = tf.sparse_fill_empty_rows_grad,
  segment_sum_grad = tf.sparse_segment_sum_grad,
  segment_mean_grad = tf.sparse_segment_mean_grad,
  segment_sqrt_n_grad = tf.sparse_segment_sqrt_n_grad,
  segment_sum_grad_v2 = tf.sparse_segment_sum_grad_v2,
  segment_mean_grad_v2 = tf.sparse_segment_mean_grad_v2,
  segment_sqrt_n_grad_v2 = tf.sparse_segment_sqrt_n_grad_v2,
  bincount = tf.sparse_bincount,
  dense_count_sparse_output = tf.dense_count_sparse_output,
  count_sparse_output = tf.sparse_count_sparse_output,
  sparse_minimum = tf.sparse_sparse_minimum,
  sparse_maximum = tf.sparse_sparse_maximum,
}

function tf.version()
  capi.load()
  return capi.version
end

function tf.load_saved_model(path, tags, options)
  return Session.load_saved_model(path, tags, options)
end

return tf
