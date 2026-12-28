--
-- Common graph-mode loss builders.
--
local Losses = {}

local function tf()
  return require("tensorflow")
end

function Losses.mean_squared_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local error = tf().sub(graph, predictions, targets,
    (options.name or "mse") .. "/error", dtype)
  local squared = tf().square(graph, error,
    (options.name or "mse") .. "/square", dtype)
  return tf().reduce_mean(graph, squared, options.axes or { 0 },
    (options.name or "mse") .. "/mean", dtype, options.keep_dims)
end

function Losses.softmax_cross_entropy(graph, logits, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "softmax_cross_entropy"
  local desc = graph:new_operation("SoftmaxCrossEntropyWithLogits",
    prefix .. "/loss")
  desc:add_input(logits)
  desc:add_input(labels)
  desc:set_type("T", dtype)
  local loss = desc:finish()
  if options.per_example then return loss end
  if options.class_weights ~= nil then
    local weights = options.class_weights
    if type(weights) ~= "table" then
      error("softmax_cross_entropy class_weights must be a table", 3)
    end
    local classes = 0
    for key in pairs(weights) do
      if type(key) ~= "number" then
        error("softmax_cross_entropy class_weights keys must be numeric", 3)
      end
      classes = math.max(classes, key + 1)
    end
    local values = {}
    for index = 0, classes - 1 do values[#values + 1] = weights[index] or 1 end
    local vector = tf().constant(graph, values, prefix .. "/class_weights",
      dtype)
    local per_class = tf().mul(graph, labels, vector,
      prefix .. "/class_weighted_labels", dtype)
    local per_example = tf().reduce_sum(graph, per_class, { 1 },
      prefix .. "/class_weight", dtype, false)
    local weighted = tf().mul(graph, loss, per_example,
      prefix .. "/weighted", dtype)
    local total = tf().reduce_sum(graph, per_example, { 0 },
      prefix .. "/weight_total", dtype, false)
    local epsilon = tf().constant(graph, 1e-8, prefix .. "/epsilon", dtype)
    return tf().div(graph, tf().reduce_sum(graph, weighted, options.axes or { 0 },
      prefix .. "/weighted_sum", dtype, options.keep_dims), tf().maximum(graph,
      total, epsilon, prefix .. "/safe_total", dtype), prefix .. "/mean", dtype)
  end
  return tf().reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.huber(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "huber"
  local tf = require("tensorflow")
  local delta = options.delta or 1
  local error = tf.sub(graph, predictions, targets, prefix .. "/error", dtype)
  local absolute = tf.abs(graph, error, prefix .. "/abs", dtype)
  local delta_tensor = tf.constant(graph, delta, prefix .. "/delta", dtype)
  local clipped = tf.minimum(graph, absolute, delta_tensor,
    prefix .. "/clipped", dtype)
  local quadratic = tf.mul(graph, tf.square(graph, clipped,
    prefix .. "/square", dtype), tf.constant(graph, 0.5, prefix .. "/half",
    dtype), prefix .. "/quadratic", dtype)
  local excess = tf.nn.relu(graph, tf.sub(graph, absolute, delta_tensor,
    prefix .. "/excess", dtype), prefix .. "/excess_relu", dtype)
  local linear = tf.mul(graph, excess, delta_tensor, prefix .. "/linear",
    dtype)
  local loss = tf.add(graph, quadratic, linear, prefix .. "/loss", dtype)
  return tf.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.hinge(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "hinge"
  local tf = require("tensorflow")
  local margin = tf.constant(graph, options.margin or 1, prefix .. "/margin",
    dtype)
  local product = tf.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local loss = tf.nn.relu(graph, tf.sub(graph, margin, product,
    prefix .. "/violation", dtype), prefix .. "/loss", dtype)
  return tf.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.categorical_hinge(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "categorical_hinge"
  local tf = require("tensorflow")
  local product = tf.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local correct = tf.reduce_sum(graph, product, { 1 }, prefix .. "/correct",
    dtype, false)
  local inverted = tf.sub(graph, tf.constant(graph, 1, prefix .. "/one", dtype),
    targets, prefix .. "/inverted", dtype)
  local wrong = tf.mul(graph, predictions, inverted, prefix .. "/wrong", dtype)
  local max_wrong = tf.reduce_max(graph, wrong, { 1 }, prefix .. "/max_wrong",
    dtype, false)
  local margin_correct = tf.sub(graph, tf.constant(graph, 1,
    prefix .. "/margin", dtype), correct, prefix .. "/margin_correct", dtype)
  local violation = tf.add(graph, margin_correct, max_wrong,
    prefix .. "/violation", dtype)
  local loss = tf.nn.relu(graph, violation, prefix .. "/loss", dtype)
  if options.per_example then return loss end
  return tf.reduce_mean(graph, loss, { 0 }, prefix .. "/mean", dtype,
    options.keep_dims)
end

function Losses.mean_absolute_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mae"
  local tensorflow = require("tensorflow")
  local error = tensorflow.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local absolute = tensorflow.abs(graph, error, prefix .. "/abs", dtype)
  return tensorflow.reduce_mean(graph, absolute, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.binary_cross_entropy(graph, logits, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "binary_cross_entropy"
  local tensorflow = require("tensorflow")
  local negative = tensorflow.mul(graph, logits, tensorflow.constant(graph, -1,
    prefix .. "/negative", dtype), prefix .. "/negate", dtype)
  local relu = tensorflow.nn.relu(graph, logits, prefix .. "/relu", dtype)
  local product = tensorflow.mul(graph, logits, labels, prefix .. "/product",
    dtype)
  local softplus = tensorflow.nn.softplus(graph, negative,
    prefix .. "/softplus", dtype)
  local loss = tensorflow.add(graph, tensorflow.sub(graph, relu, product,
    prefix .. "/sub", dtype), softplus, prefix .. "/loss", dtype)
  return tensorflow.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.sparse_softmax_cross_entropy(graph, logits, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local labels_dtype = options.labels_dtype or "int32"
  local prefix = options.name or "sparse_softmax_cross_entropy"
  local desc = graph:new_operation("SparseSoftmaxCrossEntropyWithLogits",
    prefix .. "/loss")
  desc:add_input(logits)
  desc:add_input(labels)
  desc:set_type("T", dtype)
  desc:set_type("Tlabels", labels_dtype)
  local loss = desc:finish()
  if options.per_example then return loss end
  if options.class_weights ~= nil then
    local weights = options.class_weights
    if type(weights) ~= "table" then
      error("softmax_cross_entropy class_weights must be a table", 3)
    end
    local classes = 0
    for key in pairs(weights) do
      if type(key) ~= "number" then
        error("softmax_cross_entropy class_weights keys must be numeric", 3)
      end
      classes = math.max(classes, key + 1)
    end
    local values = {}
    for index = 0, classes - 1 do values[#values + 1] = weights[index] or 1 end
    local vector = tf().constant(graph, values, prefix .. "/class_weights",
      dtype)
    local per_class = tf().mul(graph, labels, vector,
      prefix .. "/class_weighted_labels", dtype)
    local per_example = tf().reduce_sum(graph, per_class, { 1 },
      prefix .. "/class_weight", dtype, false)
    local weighted = tf().mul(graph, loss, per_example,
      prefix .. "/weighted", dtype)
    local total = tf().reduce_sum(graph, per_example, { 0 },
      prefix .. "/weight_total", dtype, false)
    local epsilon = tf().constant(graph, 1e-8, prefix .. "/epsilon", dtype)
    return tf().div(graph, tf().reduce_sum(graph, weighted, options.axes or { 0 },
      prefix .. "/weighted_sum", dtype, options.keep_dims), tf().maximum(graph,
      total, epsilon, prefix .. "/safe_total", dtype), prefix .. "/mean", dtype)
  end
  return tf().reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.softmax_cross_entropy_with_logits(graph, logits, labels,
    options)
  return Losses.softmax_cross_entropy(graph, logits, labels, options)
end

function Losses.log_loss(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "log_loss"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local low = api.constant(graph, epsilon, prefix .. "/low", dtype)
  local high = api.constant(graph, 1 - epsilon, prefix .. "/high", dtype)
  local probabilities = api.maximum(graph, api.minimum(graph, predictions, high,
    prefix .. "/high_clip", dtype), low, prefix .. "/probabilities", dtype)
  local log_p = api.log(graph, probabilities, prefix .. "/log_p", dtype)
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  local inverse = api.sub(graph, one, probabilities, prefix .. "/inverse",
    dtype)
  local log_q = api.log(graph, inverse, prefix .. "/log_q", dtype)
  local positive = api.mul(graph, targets, log_p, prefix .. "/positive",
    dtype)
  local negative = api.mul(graph, api.sub(graph, one, targets,
    prefix .. "/inverse_target", dtype), log_q, prefix .. "/negative", dtype)
  local total = api.add(graph, positive, negative, prefix .. "/sum", dtype)
  local loss = api.sub(graph, api.constant(graph, 0, prefix .. "/zero", dtype),
    total, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.poisson(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "poisson"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local low = api.constant(graph, epsilon, prefix .. "/low", dtype)
  local rate = api.maximum(graph, predictions, low, prefix .. "/rate", dtype)
  local log_rate = api.log(graph, rate, prefix .. "/log_rate", dtype)
  local weighted = api.mul(graph, targets, log_rate,
    prefix .. "/weighted", dtype)
  local loss = api.sub(graph, rate, weighted, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.kullback_leibler_divergence(graph, predictions, targets,
    options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "kullback_leibler_divergence"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local low = api.constant(graph, epsilon, prefix .. "/low", dtype)
  local probabilities = api.maximum(graph, predictions, low,
    prefix .. "/probabilities", dtype)
  local ratio = api.div(graph, targets, probabilities, prefix .. "/ratio",
    dtype)
  local loss = api.xlogy(graph, targets, ratio, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.squared_hinge(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "squared_hinge"
  local api = require("tensorflow")
  local margin = api.constant(graph, options.margin or 1, prefix .. "/margin",
    dtype)
  local product = api.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local violation = api.sub(graph, margin, product, prefix .. "/violation",
    dtype)
  local clipped = api.nn.relu(graph, violation, prefix .. "/clipped", dtype)
  local loss = api.square(graph, clipped, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.cosine_distance(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cosine_distance"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local product = api.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local dot = api.reduce_sum(graph, product, { 1 }, prefix .. "/dot", dtype,
    false)
  local norm_a = api.norm(graph, predictions, { 1 }, "l2",
    prefix .. "/norm_a", dtype)
  local norm_b = api.norm(graph, targets, { 1 }, "l2",
    prefix .. "/norm_b", dtype)
  local denominator = api.maximum(graph, api.mul(graph, norm_a, norm_b,
    prefix .. "/norms", dtype), api.constant(graph, epsilon,
    prefix .. "/epsilon", dtype), prefix .. "/denominator", dtype)
  local similarity = api.div(graph, dot, denominator,
    prefix .. "/similarity", dtype)
  local loss = api.sub(graph, api.constant(graph, 1, prefix .. "/one", dtype),
    similarity, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.mean_pairwise_squared_error(graph, predictions, targets,
    options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_pairwise_squared_error"
  local api = require("tensorflow")
  local shape = graph:shape(predictions)
  if shape == nil or #shape < 1 then
    error("mean_pairwise_squared_error needs a ranked tensor", 3)
  end
  local rank = #shape
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local left = api.expand_dims(graph, error, rank - 1, prefix .. "/left",
    dtype)
  local right = api.expand_dims(graph, error, rank, prefix .. "/right",
    dtype)
  local difference = api.sub(graph, left, right, prefix .. "/difference",
    dtype)
  local squared = api.square(graph, difference, prefix .. "/squared", dtype)
  local axes = {}
  for axis = 0, rank do axes[#axes + 1] = axis end
  local mean = api.reduce_mean(graph, squared, axes, prefix .. "/mean", dtype,
    options.keep_dims)
  local width = shape[rank]
  if width > 1 then
    mean = api.mul(graph, mean, api.constant(graph, width / (width - 1),
      prefix .. "/pair_count", dtype), prefix .. "/corrected", dtype)
  end
  return mean
end

function Losses.logcosh(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "logcosh"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local absolute = api.abs(graph, error, prefix .. "/abs", dtype)
  local negative_twice = api.mul(graph, absolute,
    api.constant(graph, -2, prefix .. "/minus_two", dtype),
    prefix .. "/negative_twice", dtype)
  local exponential = api.exp(graph, negative_twice, prefix .. "/exp", dtype)
  local correction = api.log1p(graph, exponential, prefix .. "/log1p", dtype)
  local log_two = api.constant(graph, math.log(2), prefix .. "/log_two", dtype)
  local loss = api.sub(graph, api.add(graph, absolute, correction,
    prefix .. "/sum", dtype), log_two, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.sigmoid_focal_cross_entropy(graph, logits, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "sigmoid_focal_cross_entropy"
  local api = require("tensorflow")
  local alpha = options.alpha or 0.25
  local gamma = options.gamma or 2
  local probabilities = api.nn.sigmoid(graph, logits, prefix .. "/sigmoid",
    dtype)
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  local positive = api.mul(graph, labels, probabilities,
    prefix .. "/positive", dtype)
  local negative = api.mul(graph, api.sub(graph, one, labels,
    prefix .. "/inverse_labels", dtype), api.sub(graph, one, probabilities,
    prefix .. "/inverse_probabilities", dtype), prefix .. "/negative", dtype)
  local probability = api.add(graph, positive, negative,
    prefix .. "/probability", dtype)
  local cross_entropy = api.sub(graph, api.nn.relu(graph, logits,
    prefix .. "/relu", dtype), api.mul(graph, logits, labels,
    prefix .. "/weighted_logits", dtype), prefix .. "/cross_entropy", dtype)
  cross_entropy = api.add(graph, cross_entropy,
    api.nn.softplus(graph, api.mul(graph, logits,
      api.constant(graph, -1, prefix .. "/minus_one", dtype),
      prefix .. "/negative_logits", dtype), prefix .. "/softplus", dtype),
    prefix .. "/stable_cross_entropy", dtype)
  local alpha_t = api.add(graph, api.mul(graph, labels,
    api.constant(graph, alpha, prefix .. "/alpha", dtype),
    prefix .. "/alpha_positive", dtype), api.mul(graph,
    api.sub(graph, one, labels, prefix .. "/inverse_labels_2", dtype), api.constant(graph, 1 - alpha,
      prefix .. "/one_minus_alpha", dtype), prefix .. "/alpha_negative",
    dtype), prefix .. "/alpha_t", dtype)
  local modulation = api.pow(graph, api.sub(graph, one, probability,
    prefix .. "/one_minus_probability", dtype),
    api.constant(graph, gamma, prefix .. "/gamma", dtype),
    prefix .. "/modulation", dtype)
  local loss = api.mul(graph, api.mul(graph, alpha_t, modulation,
    prefix .. "/weight", dtype), cross_entropy, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.contrastive_loss(graph, predictions, targets, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "contrastive_loss"
  local api = require("tensorflow")
  local margin = options.margin or 1
  local epsilon = options.epsilon or 1e-12
  local difference = api.sub(graph, predictions, targets, prefix .. "/diff",
    dtype)
  local squared = api.square(graph, difference, prefix .. "/squared", dtype)
  local distance_squared = api.reduce_sum(graph, squared, { -1 },
    prefix .. "/distance_squared", dtype, false)
  local distance = api.sqrt(graph, api.add(graph, distance_squared,
    api.constant(graph, epsilon, prefix .. "/epsilon", dtype),
    prefix .. "/safe_distance_squared", dtype), prefix .. "/distance", dtype)
  local positive = api.square(graph, distance, prefix .. "/positive", dtype)
  local margin_tensor = api.constant(graph, margin, prefix .. "/margin", dtype)
  local negative_distance = api.nn.relu(graph, api.sub(graph, margin_tensor,
    distance, prefix .. "/margin_distance", dtype), prefix .. "/hinge", dtype)
  local negative = api.square(graph, negative_distance, prefix .. "/negative",
    dtype)
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  local loss = api.add(graph, api.mul(graph, labels, positive,
    prefix .. "/positive_weighted", dtype), api.mul(graph,
    api.sub(graph, one, labels, prefix .. "/inverse_labels_2", dtype), negative, prefix .. "/negative_weighted",
    dtype), prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.sparse_categorical_hinge(graph, logits, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "sparse_categorical_hinge"
  local api = require("tensorflow")
  local margin = options.margin or 1
  if type(labels) ~= "table" or labels.dtype ~= "int32" then
    error("sparse_categorical_hinge labels must be int32", 3)
  end
  local shape = graph:shape(logits)
  if shape == nil or #shape ~= 2 then
    error("sparse_categorical_hinge expects 2-D logits", 3)
  end
  local classes = shape[2]
  local one_hot = api.one_hot(graph, labels, classes, { dtype = dtype })
  local masked = api.add(graph, logits, api.mul(graph, one_hot,
    api.constant(graph, -1e9, prefix .. "/mask", dtype),
    prefix .. "/masked_logits", dtype), prefix .. "/masked", dtype)
  local incorrect = api.reduce_max(graph, masked, { 1 },
    prefix .. "/incorrect", dtype, false)
  local correct = api.reduce_sum(graph, api.mul(graph, logits, one_hot,
    prefix .. "/correct_scores", dtype), { 1 }, prefix .. "/correct", dtype,
    false)
  local violation = api.add(graph, api.sub(graph, incorrect, correct,
    prefix .. "/gap", dtype), api.constant(graph, margin, prefix .. "/margin",
    dtype), prefix .. "/violation", dtype)
  local loss = api.nn.relu(graph, violation, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.mean_absolute_percentage_error(graph, predictions, targets,
    options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_absolute_percentage_error"
  local api = require("tensorflow")
  local epsilon = api.constant(graph, options.epsilon or 1e-7,
    prefix .. "/epsilon", dtype)
  local difference = api.sub(graph, targets, predictions, prefix .. "/diff",
    dtype)
  local absolute = api.abs(graph, difference, prefix .. "/abs", dtype)
  local denominator = api.maximum(graph, api.abs(graph, targets,
    prefix .. "/target_abs", dtype), epsilon, prefix .. "/denominator", dtype)
  local percentage = api.div(graph, absolute, denominator,
    prefix .. "/percentage", dtype)
  local loss = api.mul(graph, percentage,
    api.constant(graph, 100, prefix .. "/hundred", dtype), prefix .. "/loss",
    dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.mean_squared_logarithmic_error(graph, predictions, targets,
    options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_squared_logarithmic_error"
  local api = require("tensorflow")
  local predicted = api.log1p(graph, predictions, prefix .. "/predicted",
    dtype)
  local actual = api.log1p(graph, targets, prefix .. "/actual", dtype)
  local difference = api.sub(graph, predicted, actual, prefix .. "/diff",
    dtype)
  local loss = api.square(graph, difference, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

local function categorical_focal(graph, logits, labels, options, sparse)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "categorical_focal_cross_entropy"
  local api = require("tensorflow")
  local alpha = options.alpha or 0.25
  local gamma = options.gamma or 2
  local targets = labels
  if sparse then
    local classes = graph:shape(logits)[2]
    targets = api.one_hot(graph, labels, classes, {
      dtype = dtype, name = prefix .. "/labels",
    })
  end
  local log_probabilities = api.nn.log_softmax(graph, logits,
    prefix .. "/log_softmax", dtype)
  local cross_entropy = api.mul(graph, api.sub(graph,
    api.constant(graph, 0, prefix .. "/zero", dtype),
    api.reduce_sum(graph, api.mul(graph, targets, log_probabilities,
      prefix .. "/weighted_log_probabilities", dtype), { 1 },
      prefix .. "/cross_entropy", dtype, false), prefix .. "/positive",
    dtype), api.constant(graph, 1, prefix .. "/one", dtype),
    prefix .. "/stable_cross_entropy", dtype)
  local probabilities = api.nn.softmax(graph, logits,
    prefix .. "/softmax", dtype)
  local target_probability = api.reduce_sum(graph, api.mul(graph, targets,
    probabilities, prefix .. "/target_probability_values", dtype), { 1 },
    prefix .. "/target_probability", dtype, false)
  local one = api.constant(graph, 1, prefix .. "/one_focal", dtype)
  local modulation = api.pow(graph, api.sub(graph, one, target_probability,
    prefix .. "/one_minus_probability", dtype), api.constant(graph, gamma,
    prefix .. "/gamma", dtype), prefix .. "/modulation", dtype)
  local weight = api.mul(graph, modulation, api.constant(graph, alpha,
    prefix .. "/alpha", dtype), prefix .. "/weight", dtype)
  local loss = api.mul(graph, weight, cross_entropy, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.categorical_focal_cross_entropy(graph, logits, labels, options)
  return categorical_focal(graph, logits, labels, options, false)
end

function Losses.sparse_categorical_focal_cross_entropy(graph, logits, labels,
    options)
  return categorical_focal(graph, logits, labels, options, true)
end

function Losses.cosine_similarity(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cosine_similarity"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local product = api.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local dot = api.reduce_sum(graph, product, { 1 }, prefix .. "/dot", dtype,
    false)
  local norm_a = api.norm(graph, predictions, { 1 }, "l2",
    prefix .. "/norm_a", dtype)
  local norm_b = api.norm(graph, targets, { 1 }, "l2",
    prefix .. "/norm_b", dtype)
  local denominator = api.maximum(graph, api.mul(graph, norm_a, norm_b,
    prefix .. "/norms", dtype), api.constant(graph, epsilon,
    prefix .. "/epsilon", dtype), prefix .. "/denominator", dtype)
  local similarity = api.div(graph, dot, denominator,
    prefix .. "/similarity", dtype)
  return api.reduce_mean(graph, similarity, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.categorical_cross_entropy(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "categorical_cross_entropy"
  local api = require("tensorflow")
  local epsilon = options.epsilon or 1e-7
  local low = api.constant(graph, epsilon, prefix .. "/low", dtype)
  local high = api.constant(graph, 1 - epsilon, prefix .. "/high", dtype)
  local probabilities = api.maximum(graph, api.minimum(graph, predictions, high,
    prefix .. "/high_clip", dtype), low, prefix .. "/probabilities", dtype)
  local log_probabilities = api.log(graph, probabilities,
    prefix .. "/log", dtype)
  local weighted = api.mul(graph, targets, log_probabilities,
    prefix .. "/weighted", dtype)
  local per_example = api.mul(graph, api.reduce_sum(graph, weighted, { 1 },
    prefix .. "/sum", dtype, false), api.constant(graph, -1,
    prefix .. "/minus_one", dtype), prefix .. "/per_example", dtype)
  return api.reduce_mean(graph, per_example, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.binary_focal_cross_entropy(graph, logits, labels, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or "binary_focal_cross_entropy"
  return Losses.sigmoid_focal_cross_entropy(graph, logits, labels, merged)
end

function Losses.sparse_categorical_cross_entropy(graph, logits, labels, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or "sparse_categorical_cross_entropy"
  return Losses.sparse_softmax_cross_entropy(graph, logits, labels, merged)
end

function Losses.sigmoid_cross_entropy(graph, logits, labels, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or "sigmoid_cross_entropy"
  return Losses.binary_cross_entropy(graph, logits, labels, merged)
end

function Losses.kl_divergence(graph, predictions, targets, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or "kl_divergence"
  return Losses.kullback_leibler_divergence(graph, predictions, targets,
    merged)
end

function Losses.quantile_loss(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "quantile_loss"
  local api = require("tensorflow")
  local quantile = options.quantile or options.quantiles or 0.5
  if type(quantile) ~= "number" or quantile <= 0 or quantile >= 1 then
    error("quantile_loss quantile must be between 0 and 1", 3)
  end
  local error_tensor = api.sub(graph, targets, predictions,
    prefix .. "/error", dtype)
  local q = api.constant(graph, quantile, prefix .. "/q", dtype)
  local one_minus = api.constant(graph, quantile - 1, prefix .. "/q_minus",
    dtype)
  local positive = api.mul(graph, q, error_tensor, prefix .. "/positive",
    dtype)
  local negative = api.mul(graph, one_minus, error_tensor,
    prefix .. "/negative", dtype)
  local loss = api.maximum(graph, positive, negative, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Losses.dice(graph, predictions, targets, options)
  options = options or {}
  local api = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "dice"
  local epsilon = options.epsilon or 1e-7
  local axes = options.axes or { 0 }
  local product = api.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local intersection = api.reduce_sum(graph, product, axes,
    prefix .. "/intersection", dtype, options.keep_dims)
  local pred_sum = api.reduce_sum(graph, predictions, axes,
    prefix .. "/pred_sum", dtype, options.keep_dims)
  local target_sum = api.reduce_sum(graph, targets, axes,
    prefix .. "/target_sum", dtype, options.keep_dims)
  local two = api.constant(graph, 2, prefix .. "/two", dtype)
  local numerator = api.mul(graph, two, intersection, prefix .. "/numerator",
    dtype)
  local denominator = api.add(graph,
    api.add(graph, pred_sum, target_sum, prefix .. "/sum", dtype),
    api.constant(graph, epsilon, prefix .. "/epsilon", dtype),
    prefix .. "/denominator", dtype)
  return api.sub(graph, api.constant(graph, 1, prefix .. "/one", dtype),
    api.div(graph, numerator, denominator, prefix .. "/ratio", dtype),
    prefix, dtype)
end

function Losses.tversky(graph, predictions, targets, options)
  options = options or {}
  local api = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "tversky"
  local epsilon = options.epsilon or 1e-7
  local alpha = options.alpha or 0.5
  local beta = options.beta or 0.5
  local axes = options.axes or { 0 }
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  local product = api.mul(graph, predictions, targets, prefix .. "/product",
    dtype)
  local intersection = api.reduce_sum(graph, product, axes,
    prefix .. "/intersection", dtype, options.keep_dims)
  local false_positive = api.reduce_sum(graph, api.mul(graph,
    api.sub(graph, one, targets, prefix .. "/one_minus_target", dtype),
    predictions, prefix .. "/fp_product", dtype), axes, prefix .. "/fp", dtype,
    options.keep_dims)
  local false_negative = api.reduce_sum(graph, api.mul(graph, targets,
    api.sub(graph, one, predictions, prefix .. "/one_minus_pred", dtype),
    prefix .. "/fn_product", dtype), axes, prefix .. "/fn", dtype,
    options.keep_dims)
  local alpha_c = api.constant(graph, alpha, prefix .. "/alpha", dtype)
  local beta_c = api.constant(graph, beta, prefix .. "/beta", dtype)
  local weighted = api.add(graph,
    api.mul(graph, false_positive, alpha_c, prefix .. "/fp_weighted", dtype),
    api.mul(graph, false_negative, beta_c, prefix .. "/fn_weighted", dtype),
    prefix .. "/weighted", dtype)
  local denominator = api.add(graph,
    api.add(graph, intersection, weighted, prefix .. "/den_sum", dtype),
    api.constant(graph, epsilon, prefix .. "/epsilon", dtype),
    prefix .. "/denominator", dtype)
  return api.sub(graph, one, api.div(graph, intersection, denominator,
    prefix .. "/ratio", dtype), prefix, dtype)
end

function Losses.categorical_generalized_cross_entropy(graph, predictions,
    targets, options)
  options = options or {}
  local api = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "categorical_generalized_cross_entropy"
  local q = options.q or 0.7
  if type(q) ~= "number" or q <= 0 or q >= 1 then
    error("categorical_generalized_cross_entropy q must be in (0, 1)", 3)
  end
  local labels_dtype = targets.dtype or "int32"
  local one_hot = api.one_hot(graph, targets, options.num_classes or 10, {
    dtype = dtype,
    indices_dtype = labels_dtype,
    name = prefix .. "/one_hot",
  })
  local powered = api.pow(graph, predictions,
    api.constant(graph, q, prefix .. "/q", dtype), prefix .. "/powered", dtype)
  local p = api.reduce_sum(graph, api.mul(graph, powered, one_hot,
    prefix .. "/product", dtype), { -1 }, prefix .. "/p", dtype, false)
  local one_minus = api.sub(graph, api.constant(graph, 1, prefix .. "/one",
    dtype), p, prefix .. "/one_minus", dtype)
  return api.div(graph, one_minus, api.constant(graph, q, prefix .. "/q_div",
    dtype), prefix, dtype)
end

return Losses
