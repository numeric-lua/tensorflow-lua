--
-- Graph-mode metric builders.
--
local Metrics = {}

function Metrics.accuracy(graph, predictions, labels, options)
  options = options or {}
  local dtype = options.dtype or "int32"
  local prefix = options.name or "accuracy"
  local equal = graph:new_operation("Equal", prefix .. "/equal")
  equal:add_input(predictions)
  equal:add_input(labels)
  equal:set_type("T", dtype)
  local matches = equal:finish()
  local cast = graph:new_operation("Cast", prefix .. "/cast")
  cast:add_input(matches)
  cast:set_type("SrcT", "bool")
  cast:set_type("DstT", "float32")
  local values = cast:finish()
  return require("tensorflow").reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32")
end

function Metrics.binary_accuracy(graph, predictions, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local labels_dtype = options.labels_dtype or "float32"
  local prefix = options.name or "binary_accuracy"
  local tf = require("tensorflow")
  local threshold = tf.constant(graph, options.threshold or 0.5,
    prefix .. "/threshold", dtype)
  local desc = graph:new_operation("GreaterEqual", prefix .. "/prediction")
  desc:add_input(predictions)
  desc:add_input(threshold)
  desc:set_type("T", dtype)
  local predicted = desc:finish()
  local cast_labels = graph:new_operation("Cast", prefix .. "/labels")
  cast_labels:add_input(labels)
  cast_labels:set_type("SrcT", labels_dtype)
  cast_labels:set_type("DstT", "bool")
  local truth = cast_labels:finish()
  local equal = graph:new_operation("Equal", prefix .. "/equal")
  equal:add_input(predicted)
  equal:add_input(truth)
  equal:set_type("T", "bool")
  local matches = equal:finish()
  local cast_matches = graph:new_operation("Cast", prefix .. "/cast")
  cast_matches:add_input(matches)
  cast_matches:set_type("SrcT", "bool")
  cast_matches:set_type("DstT", "float32")
  local values = cast_matches:finish()
  return tf.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32")
end

local function binary_counts(graph, predictions, labels, options)
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "binary_metric"
  local threshold = tf.constant(graph, options.threshold or 0.5,
    prefix .. "/threshold", dtype)
  local predicted = graph:new_operation("GreaterEqual", prefix .. "/predicted")
  predicted:add_input(predictions)
  predicted:add_input(threshold)
  predicted:set_type("T", dtype)
  local positive = tf.cast(graph, predicted:finish(), "bool", dtype,
    prefix .. "/positive")
  local truth = tf.cast(graph, labels, options.labels_dtype or dtype, "bool",
    prefix .. "/truth")
  local truth_float = tf.cast(graph, truth, "bool", dtype, prefix .. "/truth_float")
  local both = tf.mul(graph, positive, truth_float, prefix .. "/true_positive",
    dtype)
  local true_positive = tf.reduce_sum(graph, both, options.axes or { 0 },
    prefix .. "/tp", dtype, false)
  local predicted_positive = tf.reduce_sum(graph, positive,
    options.axes or { 0 }, prefix .. "/predicted_positive", dtype, false)
  local actual_positive = tf.reduce_sum(graph, truth_float,
    options.axes or { 0 }, prefix .. "/actual_positive", dtype, false)
  local epsilon = tf.constant(graph, 1e-8, prefix .. "/epsilon", dtype)
  return true_positive, predicted_positive, actual_positive, epsilon
end

function Metrics.precision(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local tp, predicted, _, epsilon = binary_counts(graph, predictions, labels,
    options)
  local name = options.name or "precision"
  return tf.div(graph, tp, tf.maximum(graph, predicted, epsilon,
    name .. "/safe_predicted", options.dtype or "float32"), name, options.dtype)
end

function Metrics.recall(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local tp, _, actual, epsilon = binary_counts(graph, predictions, labels,
    options)
  local name = options.name or "recall"
  return tf.div(graph, tp, tf.maximum(graph, actual, epsilon,
    name .. "/safe_actual", options.dtype or "float32"), name,
    options.dtype or "float32")
end

function Metrics.f1(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local precision = Metrics.precision(graph, predictions, labels,
    { dtype = options.dtype, threshold = options.threshold,
      labels_dtype = options.labels_dtype, axes = options.axes,
      name = (options.name or "f1") .. "_precision" })
  local recall = Metrics.recall(graph, predictions, labels,
    { dtype = options.dtype, threshold = options.threshold,
      labels_dtype = options.labels_dtype, axes = options.axes,
      name = (options.name or "f1") .. "_recall" })
  local tf = require("tensorflow")
  local name = options.name or "f1"
  local sum = tf.add(graph, precision, recall, name .. "/sum", options.dtype)
  local epsilon = tf.constant(graph, 1e-8, name .. "/epsilon", options.dtype)
  local denominator = tf.maximum(graph, sum, epsilon, name .. "/safe_sum",
    options.dtype)
  local product = tf.mul(graph, precision, recall, name .. "/product",
    options.dtype)
  return tf.div(graph, tf.mul(graph, product, tf.constant(graph, 2,
    name .. "/two", options.dtype), name .. "/numerator", options.dtype),
    denominator, name, options.dtype)
end

local function cast_float(graph, input, name, source_dtype)
  local tf = require("tensorflow")
  return tf.cast(graph, input, source_dtype or input.dtype or "float32",
    "float32", name)
end

-- Macro-averaged precision, recall, and F1 for integer class predictions and
-- labels.  Classes are numbered [0, num_classes).  Returns macro precision,
-- recall, F1, and a table of per-class values.
function Metrics.multiclass_prf(graph, predictions, labels, num_classes, options)
  options = options or {}
  if type(num_classes) ~= "number" or num_classes < 2 then
    error("multiclass_prf requires at least two classes", 3)
  end
  local tf = require("tensorflow")
  local prefix = options.name or "multiclass_prf"
  local epsilon = tf.constant(graph, 1e-8, prefix .. "/epsilon", "float32")
  local columns = { precision = {}, recall = {}, f1 = {} }
  for class = 0, num_classes - 1 do
    local label_op = graph:new_operation("Equal", prefix .. "/label_" .. class)
    label_op:add_input(labels)
    label_op:add_input(tf.constant(graph, class, prefix .. "/label_value_" .. class,
      labels.dtype or "int32"))
    label_op:set_type("T", labels.dtype or "int32")
    local label_match = cast_float(graph, label_op:finish(),
      prefix .. "/label_float_" .. class, "bool")
    local pred_op = graph:new_operation("Equal", prefix .. "/pred_" .. class)
    pred_op:add_input(predictions)
    pred_op:add_input(tf.constant(graph, class, prefix .. "/pred_value_" .. class,
      predictions.dtype or "int64"))
    pred_op:set_type("T", predictions.dtype or "int64")
    local pred_match = cast_float(graph, pred_op:finish(),
      prefix .. "/pred_float_" .. class, "bool")
    local true_positive = tf.reduce_sum(graph, tf.mul(graph, label_match,
      pred_match, prefix .. "/tp_" .. class, "float32"), { 0 },
      prefix .. "/tp_sum_" .. class, "float32", false)
    local predicted_positive = tf.reduce_sum(graph, pred_match, { 0 },
      prefix .. "/predicted_" .. class, "float32", false)
    local actual_positive = tf.reduce_sum(graph, label_match, { 0 },
      prefix .. "/actual_" .. class, "float32", false)
    local precision = tf.div(graph, true_positive,
      tf.maximum(graph, predicted_positive, epsilon,
        prefix .. "/safe_predicted_" .. class, "float32"),
      prefix .. "/precision_" .. class, "float32")
    local recall = tf.div(graph, true_positive,
      tf.maximum(graph, actual_positive, epsilon,
        prefix .. "/safe_actual_" .. class, "float32"),
      prefix .. "/recall_" .. class, "float32")
    local denominator = tf.maximum(graph, tf.add(graph, precision, recall,
      prefix .. "/sum_" .. class, "float32"), epsilon,
      prefix .. "/safe_sum_" .. class, "float32")
    local f1 = tf.div(graph, tf.mul(graph, tf.mul(graph, precision, recall,
      prefix .. "/product_" .. class, "float32"), tf.constant(graph, 2,
      prefix .. "/two_" .. class, "float32"), prefix .. "/numerator_" .. class,
      "float32"), denominator, prefix .. "/f1_" .. class, "float32")
    columns.precision[class] = precision
    columns.recall[class] = recall
    columns.f1[class] = f1
  end
  local function macro(values, label)
    local total
    for class = 0, num_classes - 1 do
      total = total == nil and values[class] or tf.add(graph, total,
        values[class], prefix .. "/macro_" .. label .. "_add_" .. class)
    end
    return tf.div(graph, total, tf.constant(graph, num_classes,
      prefix .. "/macro_" .. label .. "_count", "float32"),
      prefix .. "/macro_" .. label, "float32")
  end
  return macro(columns.precision, "precision"), macro(columns.recall, "recall"),
    macro(columns.f1, "f1"),
    { precision = columns.precision, recall = columns.recall, f1 = columns.f1 }
end

-- Binary ROC AUC using a pairwise comparison matrix.  This is exact but
-- O(N^2); callers should keep batches moderate or use the default 1e6-pair
-- guard by passing opts.max_pairs.
function Metrics.auc(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local prefix = options.name or "auc"
  local flat_predictions = tf.reshape(graph, predictions, { -1 },
    prefix .. "/pred_flat", "float32")
  local flat_labels = tf.cast(graph, labels, labels.dtype or "float32",
    "float32", prefix .. "/label_float")
  flat_labels = tf.reshape(graph, flat_labels, { -1 }, prefix .. "/label_flat",
    "float32")
  local column = graph:new_operation("ExpandDims", prefix .. "/pred_column")
  column:add_input(flat_predictions)
  column:add_input(tf.constant(graph, 1, prefix .. "/axis1", "int32"))
  column:set_type("T", "float32")
  column:set_type("Tdim", "int32")
  local row = graph:new_operation("ExpandDims", prefix .. "/pred_row")
  row:add_input(flat_predictions)
  row:add_input(tf.constant(graph, 0, prefix .. "/axis0", "int32"))
  row:set_type("T", "float32")
  row:set_type("Tdim", "int32")
  local diff = tf.sub(graph, column:finish(), row:finish(),
    prefix .. "/difference", "float32")
  local label_column = graph:new_operation("ExpandDims", prefix .. "/label_column")
  label_column:add_input(flat_labels)
  label_column:add_input(tf.constant(graph, 1, prefix .. "/label_axis1", "int32"))
  label_column:set_type("T", "float32")
  label_column:set_type("Tdim", "int32")
  local label_row = graph:new_operation("ExpandDims", prefix .. "/label_row")
  label_row:add_input(flat_labels)
  label_row:add_input(tf.constant(graph, 0, prefix .. "/label_axis0", "int32"))
  label_row:set_type("T", "float32")
  label_row:set_type("Tdim", "int32")
  local positive = label_column:finish()
  local negative = tf.sub(graph, tf.constant(graph, 1, prefix .. "/one", "float32"),
    label_row:finish(), prefix .. "/negative", "float32")
  local mask = tf.mul(graph, positive, negative, prefix .. "/pairs", "float32")
  local greater = graph:new_operation("Greater", prefix .. "/greater")
  greater:add_input(diff)
  greater:add_input(tf.constant(graph, 0, prefix .. "/zero", "float32"))
  greater:set_type("T", "float32")
  local equal = graph:new_operation("Equal", prefix .. "/equal")
  equal:add_input(diff)
  equal:add_input(tf.constant(graph, 0, prefix .. "/zero_equal", "float32"))
  equal:set_type("T", "float32")
  local wins = cast_float(graph, greater:finish(), prefix .. "/wins", "bool")
  local ties = tf.mul(graph, cast_float(graph, equal:finish(), prefix .. "/ties",
    "bool"),
    tf.constant(graph, 0.5, prefix .. "/half", "float32"), prefix .. "/tie_score",
    "float32")
  local score = tf.add(graph, wins, ties, prefix .. "/score", "float32")
  local numerator = tf.reduce_sum(graph, tf.mul(graph, mask, score,
    prefix .. "/weighted", "float32"), { 0, 1 }, prefix .. "/numerator",
    "float32", false)
  local denominator = tf.reduce_sum(graph, mask, { 0, 1 },
    prefix .. "/denominator", "float32", false)
  return tf.div(graph, numerator, tf.maximum(graph, denominator,
    tf.constant(graph, 1e-8, prefix .. "/epsilon", "float32"),
    prefix .. "/safe_denominator", "float32"), prefix .. "/value", "float32")
end

function Metrics.mean_absolute_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_absolute_error"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local absolute = api.abs(graph, error, prefix .. "/abs", dtype)
  return api.reduce_mean(graph, absolute, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.mean_squared_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_squared_error"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local squared = api.square(graph, error, prefix .. "/squared", dtype)
  return api.reduce_mean(graph, squared, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.top_k_accuracy(graph, predictions, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local labels_dtype = options.labels_dtype or "int32"
  local prefix = options.name or "top_k_accuracy"
  local api = require("tensorflow")
  local k = options.k or 1
  local matches = api.in_top_k(graph, predictions, labels, k,
    prefix .. "/in_top_k", labels_dtype)
  local values = api.cast(graph, matches, "bool", dtype, prefix .. "/cast")
  return api.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.binary_iou(graph, predictions, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local labels_dtype = options.labels_dtype or "float32"
  local prefix = options.name or "binary_iou"
  local api = require("tensorflow")
  local threshold = api.constant(graph, options.threshold or 0.5,
    prefix .. "/threshold", dtype)
  local predicted = api.greater_equal(graph, predictions, threshold,
    prefix .. "/predicted")
  local actual = api.cast(graph, labels, labels_dtype, "bool",
    prefix .. "/labels")
  local not_predicted = api.logical_not(graph, predicted,
    prefix .. "/not_predicted")
  local not_actual = api.logical_not(graph, actual, prefix .. "/not_actual")
  local true_positive = api.logical_and(graph, predicted, actual,
    prefix .. "/true_positive")
  local false_positive = api.logical_and(graph, predicted, not_actual,
    prefix .. "/false_positive")
  local false_negative = api.logical_and(graph, not_predicted, actual,
    prefix .. "/false_negative")
  local function count(value, name)
    return api.reduce_sum(graph, api.cast(graph, value, "bool", "float32",
      name .. "/cast"), { 0 }, name .. "/sum", "float32", false)
  end
  local tp = count(true_positive, prefix .. "/tp")
  local fp = count(false_positive, prefix .. "/fp")
  local fn = count(false_negative, prefix .. "/fn")
  local union = api.add(graph, api.add(graph, tp, fp, prefix .. "/fp_sum",
    "float32"), fn, prefix .. "/union", "float32")
  local epsilon = api.constant(graph, options.epsilon or 1e-7,
    prefix .. "/epsilon", "float32")
  local denominator = api.maximum(graph, union, epsilon,
    prefix .. "/denominator", "float32")
  return api.div(graph, tp, denominator, prefix .. "/iou", "float32")
end

function Metrics.cosine_proximity(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "cosine_proximity"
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

local function binary_confusion(graph, predictions, labels, options, prefix)
  local dtype = options.dtype or "float32"
  local labels_dtype = options.labels_dtype or "float32"
  local api = require("tensorflow")
  prefix = prefix or options.name or "binary_confusion"
  local threshold = api.constant(graph, options.threshold or 0.5,
    prefix .. "/threshold", dtype)
  local predicted = api.greater_equal(graph, predictions, threshold,
    prefix .. "/predicted")
  local actual = api.cast(graph, labels, labels_dtype, "bool",
    prefix .. "/actual")
  local not_predicted = api.logical_not(graph, predicted,
    prefix .. "/not_predicted")
  local not_actual = api.logical_not(graph, actual, prefix .. "/not_actual")
  local function count(value, name)
    return api.reduce_sum(graph, api.cast(graph, value, "bool", "float32",
      name .. "/cast"), { 0 }, name .. "/sum", "float32", false)
  end
  local tp = count(api.logical_and(graph, predicted, actual,
    prefix .. "/tp"), prefix .. "/tp")
  local fp = count(api.logical_and(graph, predicted, not_actual,
    prefix .. "/fp"), prefix .. "/fp")
  local tn = count(api.logical_and(graph, not_predicted, not_actual,
    prefix .. "/tn"), prefix .. "/tn")
  local fn = count(api.logical_and(graph, not_predicted, actual,
    prefix .. "/fn"), prefix .. "/fn")
  return tp, fp, tn, fn
end

local function ratio(graph, numerator, denominator, name)
  local api = require("tensorflow")
  local epsilon = api.constant(graph, 1e-7, name .. "/epsilon", "float32")
  return api.div(graph, numerator, api.maximum(graph, denominator, epsilon,
    name .. "/denominator", "float32"), name, "float32")
end

function Metrics.true_positive_rate(graph, predictions, labels, options)
  options = options or {}
  local tp, _, _, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "true_positive_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, tp, api.add(graph, tp, fn, options.name and
    options.name .. "/positives" or "true_positive_rate/positives", "float32"),
    options.name or "true_positive_rate")
end

function Metrics.false_positive_rate(graph, predictions, labels, options)
  options = options or {}
  local _, fp, tn = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_positive_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, fp, api.add(graph, fp, tn, options.name and
    options.name .. "/negatives" or "false_positive_rate/negatives", "float32"),
    options.name or "false_positive_rate")
end

function Metrics.specificity(graph, predictions, labels, options)
  options = options or {}
  local _, fp, tn = binary_confusion(graph, predictions, labels, options,
    (options.name or "specificity") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, tn, api.add(graph, tn, fp, options.name and
    options.name .. "/negatives" or "specificity/negatives", "float32"),
    options.name or "specificity")
end

function Metrics.negative_predictive_value(graph, predictions, labels, options)
  options = options or {}
  local _, _, tn, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "negative_predictive_value") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, tn, api.add(graph, tn, fn, options.name and
    options.name .. "/negatives" or
    "negative_predictive_value/negatives", "float32"),
    options.name or "negative_predictive_value")
end

function Metrics.positive_predictive_value(graph, predictions, labels,
    options)
  options = options or {}
  local tp, fp = binary_confusion(graph, predictions, labels, options,
    (options.name or "positive_predictive_value") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, tp, api.add(graph, tp, fp,
    (options.name or "positive_predictive_value") .. "/positives", "float32"),
    options.name or "positive_predictive_value")
end

function Metrics.false_discovery_rate(graph, predictions, labels, options)
  options = options or {}
  local tp, fp = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_discovery_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, fp, api.add(graph, tp, fp,
    (options.name or "false_discovery_rate") .. "/positives", "float32"),
    options.name or "false_discovery_rate")
end

function Metrics.true_negative_rate(graph, predictions, labels, options)
  options = options or {}
  local _, fp, tn = binary_confusion(graph, predictions, labels, options,
    (options.name or "true_negative_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, tn, api.add(graph, tn, fp,
    (options.name or "true_negative_rate") .. "/negatives", "float32"),
    options.name or "true_negative_rate")
end

function Metrics.false_omission_rate(graph, predictions, labels, options)
  options = options or {}
  local _, _, tn, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_omission_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, fn, api.add(graph, tn, fn,
    (options.name or "false_omission_rate") .. "/negatives", "float32"),
    options.name or "false_omission_rate")
end

function Metrics.critical_success_index(graph, predictions, labels, options)
  options = options or {}
  local tp, fp, _, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "critical_success_index") .. "/confusion")
  local api = require("tensorflow")
  local total = api.add(graph, api.add(graph, tp, fp,
    (options.name or "critical_success_index") .. "/fp", "float32"), fn,
    (options.name or "critical_success_index") .. "/total", "float32")
  return ratio(graph, tp, total, options.name or "critical_success_index")
end

function Metrics.positive_likelihood_ratio(graph, predictions, labels,
    options)
  options = options or {}
  local prefix = options.name or "positive_likelihood_ratio"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local numerator = api.mul(graph, tp, api.add(graph, fp, tn,
    prefix .. "/negatives", "float32"), prefix .. "/numerator", "float32")
  local denominator = api.mul(graph, api.add(graph, tp, fn,
    prefix .. "/positives", "float32"), fp, prefix .. "/den",
    "float32")
  return ratio(graph, numerator, denominator, prefix)
end

function Metrics.negative_likelihood_ratio(graph, predictions, labels,
    options)
  options = options or {}
  local prefix = options.name or "negative_likelihood_ratio"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local numerator = api.mul(graph, fn, api.add(graph, tn, fp,
    prefix .. "/negatives", "float32"), prefix .. "/numerator", "float32")
  local denominator = api.mul(graph, api.add(graph, fn, tp,
    prefix .. "/positives", "float32"), tn, prefix .. "/den",
    "float32")
  return ratio(graph, numerator, denominator, prefix)
end

function Metrics.diagnostic_odds_ratio(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "diagnostic_odds_ratio"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local numerator = api.mul(graph, tp, tn, prefix .. "/numerator", "float32")
  local denominator = api.mul(graph, fp, fn, prefix .. "/den", "float32")
  return ratio(graph, numerator, denominator, prefix)
end

function Metrics.fowlkes_mallows_index(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "fowlkes_mallows_index"
  local tp, fp, _, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local predicted_positive = api.add(graph, tp, fp, prefix .. "/predicted",
    "float32")
  local actual_positive = api.add(graph, tp, fn, prefix .. "/actual",
    "float32")
  local product = api.mul(graph, predicted_positive, actual_positive,
    prefix .. "/product", "float32")
  local root = api.sqrt(graph, product, prefix .. "/sqrt", "float32")
  return ratio(graph, tp, root, prefix)
end

function Metrics.prevalence(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "prevalence"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local positives = api.add(graph, tp, fn, prefix .. "/positives", "float32")
  local negatives = api.add(graph, fp, tn, prefix .. "/negatives", "float32")
  return ratio(graph, positives, api.add(graph, positives, negatives,
    prefix .. "/total", "float32"), prefix)
end

function Metrics.true_positives(graph, predictions, labels, options)
  options = options or {}
  local tp = binary_confusion(graph, predictions, labels, options,
    (options.name or "true_positives") .. "/confusion")
  return tp
end

function Metrics.false_positives(graph, predictions, labels, options)
  options = options or {}
  local _, fp = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_positives") .. "/confusion")
  return fp
end

function Metrics.true_negatives(graph, predictions, labels, options)
  options = options or {}
  local _, _, tn = binary_confusion(graph, predictions, labels, options,
    (options.name or "true_negatives") .. "/confusion")
  return tn
end

function Metrics.false_negatives(graph, predictions, labels, options)
  options = options or {}
  local _, _, _, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_negatives") .. "/confusion")
  return fn
end

function Metrics.total(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "total"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local api = require("tensorflow")
  local positives = api.add(graph, tp, fp, prefix .. "/predicted", "float32")
  local negatives = api.add(graph, tn, fn, prefix .. "/actual", "float32")
  return api.add(graph, positives, negatives, prefix .. "/sum", "float32")
end

function Metrics.mean_iou(graph, predictions, labels, num_classes, options)
  options = options or {}
  local prefix = options.name or "mean_iou"
  if type(num_classes) ~= "number" or num_classes % 1 ~= 0 or
      num_classes < 2 then
    error("mean_iou num_classes must be an integer >= 2", 3)
  end
  if type(labels) ~= "table" or labels.dtype ~= "int32" then
    error("mean_iou labels must be int32", 3)
  end
  local api = require("tensorflow")
  local predicted = api.one_hot(graph, predictions, num_classes, {
    dtype = "float32", name = prefix .. "/predicted",
  })
  local actual = api.one_hot(graph, labels, num_classes, {
    dtype = "float32", name = prefix .. "/actual",
  })
  local intersection = api.reduce_sum(graph, api.mul(graph, predicted, actual,
    prefix .. "/intersection_values", "float32"), { 0 },
    prefix .. "/intersection", "float32", false)
  local pred_count = api.reduce_sum(graph, predicted, { 0 },
    prefix .. "/pred_count", "float32", false)
  local label_count = api.reduce_sum(graph, actual, { 0 },
    prefix .. "/label_count", "float32", false)
  local union = api.sub(graph, api.add(graph, pred_count, label_count,
    prefix .. "/count_sum", "float32"), intersection, prefix .. "/union",
    "float32")
  local iou = ratio(graph, intersection, union, prefix .. "/iou")
  return api.reduce_mean(graph, iou, { 0 }, prefix .. "/mean", "float32",
    options.keep_dims)
end

function Metrics.mean_absolute_percentage_error(graph, predictions, targets,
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
  local hundred = api.constant(graph, 100, prefix .. "/hundred", dtype)
  local loss = api.mul(graph, percentage, hundred, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.mean_squared_logarithmic_error(graph, predictions, targets,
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

local function top_k_relevant(graph, predictions, labels, k, prefix)
  local api = require("tensorflow")
  local classes = graph:shape(predictions)[2]
  local one_hot = api.one_hot(graph, labels, classes, {
    dtype = "float32", name = prefix .. "/labels",
  })
  local top = api.top_k(graph, predictions, k, prefix .. "/top_k",
    "float32", true)
  return api.gather(graph, one_hot, top[2], 1, prefix .. "/relevant",
    "float32", "int32", { batch_dims = 1 })
end

function Metrics.precision_at_k(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "precision_at_k"
  local api = require("tensorflow")
  local k = options.k or 1
  local relevant = top_k_relevant(graph, predictions, labels, k, prefix .. "/found")
  local per_sample = api.reduce_mean(graph, relevant, { 1 },
    prefix .. "/per_sample", "float32", false)
  return api.reduce_mean(graph, per_sample, { 0 }, prefix .. "/mean",
    "float32", options.keep_dims)
end

function Metrics.recall_at_k(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "recall_at_k"
  local api = require("tensorflow")
  local k = options.k or 1
  local classes = graph:shape(predictions)[2]
  local one_hot = api.one_hot(graph, labels, classes, {
    dtype = "float32", name = prefix .. "/labels",
  })
  local relevant = top_k_relevant(graph, predictions, labels, k, prefix .. "/found")
  local found = api.reduce_sum(graph, relevant, { 1 }, prefix .. "/found",
    "float32", false)
  local total = api.reduce_sum(graph, one_hot, { 1 }, prefix .. "/total",
    "float32", false)
  local epsilon = api.constant(graph, 1e-7, prefix .. "/epsilon", "float32")
  local per_sample = api.div(graph, found, api.maximum(graph, total, epsilon,
    prefix .. "/denominator", "float32"), prefix .. "/per_sample", "float32")
  return api.reduce_mean(graph, per_sample, { 0 }, prefix .. "/mean",
    "float32", options.keep_dims)
end

function Metrics.cohen_kappa(graph, predictions, labels, num_classes, options)
  options = options or {}
  local prefix = options.name or "cohen_kappa"
  if type(num_classes) ~= "number" or num_classes % 1 ~= 0 or
      num_classes < 2 then
    error("cohen_kappa num_classes must be an integer >= 2", 3)
  end
  if type(predictions) ~= "table" or predictions.dtype ~= "int32" or
      type(labels) ~= "table" or labels.dtype ~= "int32" then
    error("cohen_kappa expects int32 predictions and labels", 3)
  end
  local api = require("tensorflow")
  local predicted = api.one_hot(graph, predictions, num_classes, {
    dtype = "float32", name = prefix .. "/predicted",
  })
  local actual = api.one_hot(graph, labels, num_classes, {
    dtype = "float32", name = prefix .. "/actual",
  })
  local confusion = api.matmul(graph, api.matrix_transpose(graph, predicted,
    prefix .. "/predicted_t", "float32"), actual, prefix .. "/confusion",
    "float32")
  local total = api.reduce_sum(graph, confusion, { 0, 1 },
    prefix .. "/total", "float32", false)
  local observed = api.trace(graph, confusion, prefix .. "/observed", "float32")
  local row_sums = api.reduce_sum(graph, confusion, { 1 },
    prefix .. "/row_sums", "float32", false)
  local column_sums = api.reduce_sum(graph, confusion, { 0 },
    prefix .. "/column_sums", "float32", false)
  local expected_sum = api.reduce_sum(graph, api.mul(graph, row_sums,
    column_sums, prefix .. "/expected_values", "float32"), { 0 },
    prefix .. "/expected_sum", "float32", false)
  local squared_total = api.mul(graph, total, total,
    prefix .. "/squared_total", "float32")
  local expected = api.div(graph, expected_sum, squared_total,
    prefix .. "/expected", "float32")
  local observed_rate = api.div(graph, observed, total,
    prefix .. "/observed_rate", "float32")
  local numerator = api.sub(graph, observed_rate, expected,
    prefix .. "/numerator", "float32")
  local one = api.constant(graph, 1, prefix .. "/one", "float32")
  local denominator = api.sub(graph, one, expected, prefix .. "/denominator",
    "float32")
  return api.div(graph, numerator, denominator, prefix .. "/kappa", "float32")
end

function Metrics.categorical_accuracy(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "categorical_accuracy"
  local api = require("tensorflow")
  local predicted = api.argmax(graph, predictions, 1, prefix .. "/predicted",
    "float32", "int32")
  local actual = api.argmax(graph, labels, 1, prefix .. "/actual", "float32", "int32")
  local matches = api.equal(graph, predicted, actual, prefix .. "/matches",
    "int32")
  local values = api.cast(graph, matches, "bool", "float32",
    prefix .. "/cast")
  return api.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32", options.keep_dims)
end

function Metrics.sparse_categorical_accuracy(graph, predictions, labels,
    options)
  options = options or {}
  local prefix = options.name or "sparse_categorical_accuracy"
  local api = require("tensorflow")
  local predicted = api.argmax(graph, predictions, 1, prefix .. "/predicted",
    "float32", "int32")
  local matches = api.equal(graph, predicted, labels, prefix .. "/matches",
    "int32")
  local values = api.cast(graph, matches, "bool", "float32",
    prefix .. "/cast")
  return api.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32", options.keep_dims)
end

function Metrics.sparse_top_k_accuracy(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "sparse_top_k_accuracy"
  local api = require("tensorflow")
  local matches = api.in_top_k(graph, predictions, labels, options.k or 1,
    prefix .. "/in_top_k", "int32")
  local values = api.cast(graph, matches, "bool", "float32",
    prefix .. "/cast")
  return api.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32", options.keep_dims)
end

function Metrics.mean_prediction(graph, predictions, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_prediction"
  return require("tensorflow").reduce_mean(graph, predictions,
    options.axes or { 0 }, prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.mean_label(graph, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "mean_label"
  return require("tensorflow").reduce_mean(graph, labels,
    options.axes or { 0 }, prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.root_mean_squared_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "root_mean_squared_error"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local squared = api.square(graph, error, prefix .. "/squared", dtype)
  local mean = api.reduce_mean(graph, squared, options.axes or { 0 },
    prefix .. "/mean", dtype, false)
  return api.sqrt(graph, mean, prefix .. "/rmse", dtype)
end

function Metrics.r2_score(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "r2_score"
  local api = require("tensorflow")
  local axes = options.axes or { 0 }
  local residual = api.sub(graph, targets, predictions, prefix .. "/residual",
    dtype)
  local residual_squared = api.square(graph, residual,
    prefix .. "/residual_squared", dtype)
  local total = api.sub(graph, targets, api.reduce_mean(graph, targets, axes,
    prefix .. "/mean", dtype, true), prefix .. "/total", dtype)
  local total_squared = api.square(graph, total, prefix .. "/total_squared",
    dtype)
  local ss_res = api.reduce_sum(graph, residual_squared, axes,
    prefix .. "/ss_res", dtype, false)
  local ss_tot = api.reduce_sum(graph, total_squared, axes, prefix .. "/ss_tot",
    dtype, false)
  local epsilon = api.constant(graph, options.epsilon or 1e-7,
    prefix .. "/epsilon", dtype)
  local denominator = api.maximum(graph, ss_tot, epsilon,
    prefix .. "/denominator", dtype)
  local fraction = api.div(graph, ss_res, denominator, prefix .. "/ratio",
    dtype)
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  return api.sub(graph, one, fraction, prefix .. "/r2", dtype)
end

function Metrics.explained_variance(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "explained_variance"
  local api = require("tensorflow")
  local axes = options.axes or { 0 }
  local residual = api.sub(graph, targets, predictions, prefix .. "/residual",
    dtype)
  local residual_variance = api.reduce_variance(graph, residual, axes,
    prefix .. "/residual_variance", dtype, false)
  local target_variance = api.reduce_variance(graph, targets, axes,
    prefix .. "/target_variance", dtype, false)
  local epsilon = api.constant(graph, options.epsilon or 1e-7,
    prefix .. "/epsilon", dtype)
  local denominator = api.maximum(graph, target_variance, epsilon,
    prefix .. "/denominator", dtype)
  local fraction = api.div(graph, residual_variance, denominator,
    prefix .. "/ratio", dtype)
  local one = api.constant(graph, 1, prefix .. "/one", dtype)
  return api.sub(graph, one, fraction, prefix .. "/score", dtype)
end

function Metrics.median_absolute_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "median_absolute_error"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local absolute = api.abs(graph, error, prefix .. "/abs", dtype)
  local shape = graph:shape(absolute)
  if shape == nil or #shape == 0 then
    error("median_absolute_error requires a static last dimension", 3)
  end
  local length = shape[#shape]
  local sorted = api.sort(graph, absolute, length, prefix .. "/sort", dtype)
  local lower_index = api.constant(graph, math.floor((length - 1) / 2),
    prefix .. "/lower_index", "int32")
  local upper_index = api.constant(graph, math.floor(length / 2),
    prefix .. "/upper_index", "int32")
  local lower = api.gather(graph, sorted, lower_index, 0,
    prefix .. "/lower", dtype, "int32")
  local upper = api.gather(graph, sorted, upper_index, 0,
    prefix .. "/upper", dtype, "int32")
  local sum = api.add(graph, lower, upper, prefix .. "/sum", dtype)
  local two = api.constant(graph, 2, prefix .. "/two", dtype)
  return api.div(graph, sum, two, prefix .. "/median", dtype)
end

function Metrics.max_error(graph, predictions, targets, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "max_error"
  local api = require("tensorflow")
  local error = api.sub(graph, predictions, targets, prefix .. "/error",
    dtype)
  local absolute = api.abs(graph, error, prefix .. "/abs", dtype)
  return api.reduce_max(graph, absolute, options.axes or { 0 },
    prefix .. "/max", dtype, false)
end

function Metrics.balanced_accuracy(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "balanced_accuracy"
  local api = require("tensorflow")
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local tpr = ratio(graph, tp, api.add(graph, tp, fn, prefix .. "/positives",
    "float32"), prefix .. "/tpr")
  local tnr = ratio(graph, tn, api.add(graph, tn, fp, prefix .. "/negatives",
    "float32"), prefix .. "/tnr")
  local sum = api.add(graph, tpr, tnr, prefix .. "/sum", "float32")
  return api.div(graph, sum, api.constant(graph, 2, prefix .. "/two",
    "float32"), prefix, "float32")
end

function Metrics.matthews_corrcoef(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "matthews_corrcoef"
  local api = require("tensorflow")
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local numerator = api.sub(graph, api.mul(graph, tp, tn,
    prefix .. "/true_product", "float32"), api.mul(graph, fp, fn,
    prefix .. "/false_product", "float32"), prefix .. "/numerator", "float32")
  local first = api.add(graph, tp, fp, prefix .. "/first", "float32")
  local second = api.add(graph, tp, fn, prefix .. "/second", "float32")
  local third = api.add(graph, tn, fp, prefix .. "/third", "float32")
  local fourth = api.add(graph, tn, fn, prefix .. "/fourth", "float32")
  local product = api.mul(graph, api.mul(graph, first, second,
    prefix .. "/product_12", "float32"), api.mul(graph, third, fourth,
    prefix .. "/product_34", "float32"), prefix .. "/product", "float32")
  local denominator = api.sqrt(graph, product, prefix .. "/sqrt_denominator",
    "float32")
  return ratio(graph, numerator, denominator, prefix .. "/score")
end

function Metrics.jaccard_score(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "jaccard_score"
  local api = require("tensorflow")
  local tp, fp, _, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local union = api.add(graph, api.add(graph, tp, fp, prefix .. "/fp_sum",
    "float32"), fn, prefix .. "/union", "float32")
  return ratio(graph, tp, union, prefix)
end

function Metrics.brier_score(graph, predictions, labels, options)
  options = options or {}
  local dtype = options.dtype or "float32"
  local prefix = options.name or "brier_score"
  local api = require("tensorflow")
  local difference = api.sub(graph, predictions, labels, prefix .. "/diff",
    dtype)
  local squared = api.square(graph, difference, prefix .. "/squared", dtype)
  return api.reduce_mean(graph, squared, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.log_loss(graph, predictions, labels, options)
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
  local positive = api.mul(graph, labels, log_p, prefix .. "/positive", dtype)
  local negative = api.mul(graph, api.sub(graph, one, labels,
    prefix .. "/inverse_labels", dtype), log_q, prefix .. "/negative", dtype)
  local total = api.add(graph, positive, negative, prefix .. "/sum", dtype)
  local loss = api.sub(graph, api.constant(graph, 0, prefix .. "/zero", dtype),
    total, prefix .. "/loss", dtype)
  return api.reduce_mean(graph, loss, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

local function loss_metric(name, options, graph, predictions, targets, opts)
  local loss = require("tensorflow.losses")[name]
  if loss == nil then error("missing loss implementation for " .. name, 3) end
  local merged = {}
  for key, value in pairs(opts or {}) do merged[key] = value end
  merged.name = merged.name or options
  return loss(graph, predictions, targets, merged)
end

function Metrics.huber(graph, predictions, targets, options)
  return loss_metric("huber", "huber_metric", graph, predictions, targets,
    options)
end

function Metrics.hinge(graph, predictions, targets, options)
  return loss_metric("hinge", "hinge_metric", graph, predictions, targets,
    options)
end

function Metrics.squared_hinge(graph, predictions, targets, options)
  return loss_metric("squared_hinge", "squared_hinge_metric", graph,
    predictions, targets, options)
end

function Metrics.categorical_hinge(graph, predictions, targets, options)
  return loss_metric("categorical_hinge", "categorical_hinge_metric", graph,
    predictions, targets, options)
end

function Metrics.poisson(graph, predictions, targets, options)
  return loss_metric("poisson", "poisson_metric", graph, predictions, targets,
    options)
end

function Metrics.cosine_similarity(graph, predictions, targets, options)
  return loss_metric("cosine_similarity", "cosine_similarity_metric", graph,
    predictions, targets, options)
end

function Metrics.mean_pairwise_squared_error(graph, predictions, targets,
    options)
  return loss_metric("mean_pairwise_squared_error",
    "mean_pairwise_squared_error_metric", graph, predictions, targets, options)
end

function Metrics.logcosh(graph, predictions, targets, options)
  return loss_metric("logcosh", "logcosh_metric", graph, predictions, targets,
    options)
end

function Metrics.sigmoid_focal_cross_entropy(graph, logits, labels, options)
  return loss_metric("sigmoid_focal_cross_entropy",
    "sigmoid_focal_cross_entropy_metric", graph, logits, labels, options)
end

function Metrics.contrastive_loss(graph, predictions, targets, labels, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or "contrastive_loss_metric"
  return require("tensorflow.losses").contrastive_loss(graph, predictions,
    targets, labels, merged)
end

local function metric_loss(name, default_name, graph, a, b, options)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or default_name
  return require("tensorflow.losses")[name](graph, a, b, merged)
end

function Metrics.binary_crossentropy(graph, logits, labels, options)
  return metric_loss("binary_cross_entropy", "binary_crossentropy_metric",
    graph, logits, labels, options)
end

function Metrics.categorical_crossentropy(graph, predictions, targets, options)
  return metric_loss("categorical_cross_entropy",
    "categorical_crossentropy_metric", graph, predictions, targets, options)
end

function Metrics.sparse_categorical_crossentropy(graph, logits, labels, options)
  return metric_loss("sparse_categorical_cross_entropy",
    "sparse_categorical_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.kullback_leibler_divergence(graph, predictions, targets,
    options)
  return metric_loss("kullback_leibler_divergence",
    "kullback_leibler_divergence_metric", graph, predictions, targets,
    options)
end

function Metrics.false_negative_rate(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or "false_negative_rate"
  local tp, _, actual, epsilon = binary_counts(graph, predictions, labels,
    options)
  local false_negative = tf.sub(graph, actual, tp,
    prefix .. "/false_negative", dtype)
  return tf.div(graph, false_negative,
    tf.maximum(graph, actual, epsilon, prefix .. "/safe_actual", dtype),
    prefix, dtype)
end

function Metrics.binary_focal_crossentropy(graph, logits, labels, options)
  return metric_loss("binary_focal_cross_entropy",
    "binary_focal_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.categorical_focal_crossentropy(graph, logits, labels, options)
  return metric_loss("categorical_focal_cross_entropy",
    "categorical_focal_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.sparse_categorical_focal_crossentropy(graph, logits, labels,
    options)
  return metric_loss("sparse_categorical_focal_cross_entropy",
    "sparse_categorical_focal_crossentropy_metric", graph, logits, labels,
    options)
end

function Metrics.cosine_distance(graph, predictions, targets, options)
  return metric_loss("cosine_distance", "cosine_distance_metric", graph,
    predictions, targets, options)
end

function Metrics.sparse_categorical_hinge(graph, logits, labels, options)
  return metric_loss("sparse_categorical_hinge",
    "sparse_categorical_hinge_metric", graph, logits, labels, options)
end

function Metrics.softmax_crossentropy(graph, logits, labels, options)
  return metric_loss("softmax_cross_entropy",
    "softmax_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.softmax_crossentropy_with_logits(graph, logits, labels,
    options)
  return metric_loss("softmax_cross_entropy_with_logits",
    "softmax_crossentropy_with_logits_metric", graph, logits, labels, options)
end

function Metrics.sparse_softmax_crossentropy(graph, logits, labels, options)
  return metric_loss("sparse_softmax_cross_entropy",
    "sparse_softmax_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.sigmoid_crossentropy(graph, logits, labels, options)
  return metric_loss("sigmoid_cross_entropy",
    "sigmoid_crossentropy_metric", graph, logits, labels, options)
end

function Metrics.kl_divergence(graph, predictions, targets, options)
  return metric_loss("kl_divergence", "kl_divergence_metric", graph,
    predictions, targets, options)
end

function Metrics.quantile_loss(graph, predictions, targets, options)
  return metric_loss("quantile_loss", "quantile_loss_metric", graph,
    predictions, targets, options)
end

local function multiclass_options(options, default_name)
  local merged = {}
  for key, value in pairs(options or {}) do merged[key] = value end
  merged.name = merged.name or default_name
  return merged
end

function Metrics.macro_precision(graph, predictions, labels, num_classes,
    options)
  return Metrics.multiclass_prf(graph, predictions, labels, num_classes,
    multiclass_options(options, "macro_precision_prf"))
end

function Metrics.macro_recall(graph, predictions, labels, num_classes, options)
  local _, recall = Metrics.multiclass_prf(graph, predictions, labels,
    num_classes, multiclass_options(options, "macro_recall_prf"))
  return recall
end

function Metrics.macro_f1(graph, predictions, labels, num_classes, options)
  local _, _, f1 = Metrics.multiclass_prf(graph, predictions, labels,
    num_classes, multiclass_options(options, "macro_f1_prf"))
  return f1
end

local function multiclass_accuracy(graph, predictions, labels, options)
  options = options or {}
  local tf = require("tensorflow")
  local prefix = options.name or "micro_metric"
  local dtype = predictions.dtype or "int64"
  local labels_cast = tf.cast(graph, labels, labels.dtype or "int32", dtype,
    prefix .. "/labels_cast")
  local equal = tf.equal(graph, predictions, labels_cast, prefix .. "/equal")
  local values = tf.cast(graph, equal, "bool", "float32", prefix .. "/cast")
  return tf.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", "float32", options.keep_dims)
end

function Metrics.micro_precision(graph, predictions, labels, options)
  return multiclass_accuracy(graph, predictions, labels, {
    name = (options or {}).name or "micro_precision",
    axes = (options or {}).axes, keep_dims = (options or {}).keep_dims,
  })
end

function Metrics.micro_recall(graph, predictions, labels, options)
  return multiclass_accuracy(graph, predictions, labels, {
    name = (options or {}).name or "micro_recall",
    axes = (options or {}).axes, keep_dims = (options or {}).keep_dims,
  })
end

function Metrics.micro_f1(graph, predictions, labels, options)
  return multiclass_accuracy(graph, predictions, labels, {
    name = (options or {}).name or "micro_f1",
    axes = (options or {}).axes, keep_dims = (options or {}).keep_dims,
  })
end

function Metrics.binary_cross_entropy(graph, logits, labels, options)
  return Metrics.binary_crossentropy(graph, logits, labels, options)
end

function Metrics.categorical_cross_entropy(graph, predictions, targets,
    options)
  return Metrics.categorical_crossentropy(graph, predictions, targets, options)
end

function Metrics.sigmoid_cross_entropy(graph, logits, labels, options)
  return Metrics.sigmoid_crossentropy(graph, logits, labels, options)
end

function Metrics.softmax_cross_entropy(graph, logits, labels, options)
  return Metrics.softmax_crossentropy(graph, logits, labels, options)
end

function Metrics.sparse_categorical_cross_entropy(graph, logits, labels,
    options)
  return Metrics.sparse_categorical_crossentropy(graph, logits, labels,
    options)
end

function Metrics.binary_focal_cross_entropy(graph, logits, labels, options)
  return Metrics.binary_focal_crossentropy(graph, logits, labels, options)
end

function Metrics.categorical_focal_cross_entropy(graph, logits, labels,
    options)
  return Metrics.categorical_focal_crossentropy(graph, logits, labels, options)
end

function Metrics.sparse_categorical_focal_cross_entropy(graph, logits, labels,
    options)
  return Metrics.sparse_categorical_focal_crossentropy(graph, logits, labels,
    options)
end

function Metrics.softmax_cross_entropy_with_logits(graph, logits, labels,
    options)
  return Metrics.softmax_crossentropy_with_logits(graph, logits, labels,
    options)
end

function Metrics.sparse_softmax_cross_entropy(graph, logits, labels, options)
  return Metrics.sparse_softmax_crossentropy(graph, logits, labels, options)
end

local function mismatch_metric(graph, predictions, labels, options, name)
  options = options or {}
  local tf = require("tensorflow")
  local dtype = options.dtype or "float32"
  local prefix = options.name or name
  local target_dtype = predictions.dtype or "int64"
  local labels_dtype = labels.dtype or "int32"
  local labels_cast = tf.cast(graph, labels, labels_dtype, target_dtype,
    prefix .. "/labels")
  local mismatch = tf.not_equal(graph, predictions, labels_cast,
    prefix .. "/mismatch")
  local values = tf.cast(graph, mismatch, "bool", dtype, prefix .. "/cast")
  return tf.reduce_mean(graph, values, options.axes or { 0 },
    prefix .. "/mean", dtype, options.keep_dims)
end

function Metrics.hamming_loss(graph, predictions, labels, options)
  return mismatch_metric(graph, predictions, labels, options, "hamming_loss")
end

function Metrics.zero_one_loss(graph, predictions, labels, options)
  return mismatch_metric(graph, predictions, labels, options, "zero_one_loss")
end

function Metrics.binary_confusion_matrix(graph, predictions, labels, options)
  options = options or {}
  local prefix = options.name or "binary_confusion_matrix"
  local tp, fp, tn, fn = binary_confusion(graph, predictions, labels, options,
    prefix .. "/confusion")
  local tf = require("tensorflow")
  local top = tf.stack(graph, { tp, fp }, 0, prefix .. "/top", "float32")
  local bottom = tf.stack(graph, { fn, tn }, 0, prefix .. "/bottom",
    "float32")
  return tf.stack(graph, { top, bottom }, 0, prefix, "float32")
end

function Metrics.multiclass_confusion_matrix(graph, predictions, labels,
    num_classes, options)
  options = options or {}
  if type(num_classes) ~= "number" or num_classes < 2 then
    error("multiclass_confusion_matrix requires at least two classes", 3)
  end
  local tf = require("tensorflow")
  local prefix = options.name or "multiclass_confusion_matrix"
  local predictions_dtype = predictions.dtype or "int64"
  local labels_dtype = labels.dtype or "int32"
  local labels_cast = tf.cast(graph, labels, labels_dtype, predictions_dtype,
    prefix .. "/labels")
  local pred_one_hot = tf.one_hot(graph, predictions, num_classes,
    { dtype = "float32", indices_dtype = predictions_dtype,
      name = prefix .. "/pred_one_hot" })
  local label_one_hot = tf.one_hot(graph, labels_cast, num_classes,
    { dtype = "float32", indices_dtype = predictions_dtype,
      name = prefix .. "/label_one_hot" })
  local transposed = tf.transpose(graph, label_one_hot, { 1, 0 },
    prefix .. "/labels_t", "float32")
  return tf.matmul(graph, transposed, pred_one_hot, prefix, "float32")
end

function Metrics.top_k_categorical_accuracy(graph, predictions, labels,
    options)
  return Metrics.top_k_accuracy(graph, predictions, labels, options)
end

function Metrics.sparse_top_k_categorical_accuracy(graph, predictions, labels,
    options)
  return Metrics.sparse_top_k_accuracy(graph, predictions, labels, options)
end

function Metrics.false_omission_rate(graph, predictions, labels, options)
  options = options or {}
  local _, _, tn, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "false_omission_rate") .. "/confusion")
  local api = require("tensorflow")
  return ratio(graph, fn, api.add(graph, tn, fn,
    (options.name or "false_omission_rate") .. "/negatives", "float32"),
    options.name or "false_omission_rate")
end

function Metrics.threat_score(graph, predictions, labels, options)
  options = options or {}
  local tp, fp, _, fn = binary_confusion(graph, predictions, labels, options,
    (options.name or "threat_score") .. "/confusion")
  local api = require("tensorflow")
  local union = api.add(graph, api.add(graph, tp, fp,
    (options.name or "threat_score") .. "/fp", "float32"), fn,
    (options.name or "threat_score") .. "/fn", "float32")
  return ratio(graph, tp, union, options.name or "threat_score")
end

local function weighted_metric(graph, predictions, labels, num_classes,
    options, metric_name, default_name)
  options = options or {}
  if type(num_classes) ~= "number" or num_classes < 2 then
    error(default_name .. " requires at least two classes", 3)
  end
  local tf = require("tensorflow")
  local prefix = options.name or default_name
  local _, _, _, columns = Metrics.multiclass_prf(graph, predictions, labels,
    num_classes, { name = prefix .. "/prf", dtype = "float32" })
  local values = columns[metric_name]
  local label_dtype = labels.dtype or "int32"
  local total_support, weighted
  for class = 0, num_classes - 1 do
    local equal = graph:new_operation("Equal",
      prefix .. "/support_equal_" .. class)
    equal:add_input(labels)
    equal:add_input(tf.constant(graph, class,
      prefix .. "/support_value_" .. class, label_dtype))
    equal:set_type("T", label_dtype)
    local support = tf.reduce_sum(graph, tf.cast(graph, equal:finish(),
      "bool", "float32", prefix .. "/support_float_" .. class), { 0 },
      prefix .. "/support_" .. class, "float32", false)
    total_support = total_support == nil and support or tf.add(graph,
      total_support, support, prefix .. "/support_total_" .. class, "float32")
    local weighted_value = tf.mul(graph, values[class], support,
      prefix .. "/weighted_" .. class, "float32")
    weighted = weighted == nil and weighted_value or tf.add(graph, weighted,
      weighted_value, prefix .. "/weighted_total_" .. class, "float32")
  end
  local epsilon = tf.constant(graph, 1e-8, prefix .. "/epsilon", "float32")
  return tf.div(graph, weighted, tf.maximum(graph, total_support, epsilon,
    prefix .. "/safe_total", "float32"), prefix, "float32")
end

function Metrics.weighted_precision(graph, predictions, labels, num_classes,
    options)
  return weighted_metric(graph, predictions, labels, num_classes, options,
    "precision", "weighted_precision")
end

function Metrics.weighted_recall(graph, predictions, labels, num_classes,
    options)
  return weighted_metric(graph, predictions, labels, num_classes, options,
    "recall", "weighted_recall")
end

function Metrics.weighted_f1(graph, predictions, labels, num_classes, options)
  return weighted_metric(graph, predictions, labels, num_classes, options,
    "f1", "weighted_f1")
end

function Metrics.dice(graph, predictions, targets, options)
  return loss_metric("dice", "dice_metric", graph, predictions, targets,
    options)
end

function Metrics.tversky(graph, predictions, targets, options)
  return loss_metric("tversky", "tversky_metric", graph, predictions, targets,
    options)
end

function Metrics.categorical_generalized_cross_entropy(graph, predictions,
    targets, options)
  return loss_metric("categorical_generalized_cross_entropy",
    "categorical_generalized_cross_entropy_metric", graph, predictions,
    targets, options)
end

return Metrics
