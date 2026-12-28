local tf = require("tensorflow")

test("computes mean squared error", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "mse_pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "mse_true")
  local loss = tf.losses.mean_squared_error(graph, predictions, targets,
    { axes = { 0 } })
  local session = tf.Session.new(graph)
  local value = session:run({ [predictions] = { 1, 2 }, [targets] = { 0, 0 } },
    { loss })[1]:totable()
  assert_true(math.abs(value - 2.5) < 1e-6)
  session:close()
end)

test("computes softmax cross-entropy", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 1, 2 }, "ce_logits")
  local labels = tf.placeholder(graph, "float32", { 1, 2 }, "ce_labels")
  local loss = tf.losses.softmax_cross_entropy(graph, logits, labels)
  local session = tf.Session.new(graph)
  local value = session:run({ [logits] = { { 0, 0 } },
    [labels] = { { 1, 0 } } }, { loss })[1]:totable()
  assert_true(math.abs(value - math.log(2)) < 1e-6)
  session:close()
end)

test("computes classification accuracy", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "int32", { 3 }, "acc_pred")
  local labels = tf.placeholder(graph, "int32", { 3 }, "acc_true")
  local accuracy = tf.metrics.accuracy(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local value = session:run({
    [predictions] = tf.tensor({ 1, 0, 1 }, { dtype = "int32" }),
    [labels] = tf.tensor({ 1, 1, 1 }, { dtype = "int32" }),
  }, { accuracy })[1]:totable()
  assert_true(math.abs(value - 2 / 3) < 1e-6)
  session:close()
end)

test("computes binary cross-entropy", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 2 }, "bce_logits")
  local labels = tf.placeholder(graph, "float32", { 2 }, "bce_labels")
  local loss = tf.losses.binary_cross_entropy(graph, logits, labels)
  local session = tf.Session.new(graph)
  local value = session:run({ [logits] = { 0, 0 }, [labels] = { 1, 1 } },
    { loss })[1]:totable()
  assert_true(math.abs(value - math.log(2)) < 1e-6)
  session:close()
end)

test("computes mean absolute error", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "mae_pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "mae_true")
  local loss = tf.losses.mean_absolute_error(graph, predictions, targets,
    { axes = { 0 } })
  local session = tf.Session.new(graph)
  local value = session:run({ [predictions] = { 1, -2 }, [targets] = { 0, 0 } },
    { loss })[1]:totable()
  assert_true(math.abs(value - 1.5) < 1e-6)
  session:close()
end)

test("computes sparse softmax cross-entropy", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 2, 2 }, "sparse_logits")
  local labels = tf.placeholder(graph, "int32", { 2 }, "sparse_labels")
  local loss = tf.losses.sparse_softmax_cross_entropy(graph, logits, labels)
  local session = tf.Session.new(graph)
  local value = session:run({
    [logits] = { { 0, 0 }, { 0, 0 } },
    [labels] = { 0, 1 },
  }, { loss })[1]:totable()
  assert_true(math.abs(value - math.log(2)) < 1e-6)
  session:close()
end)

test("computes thresholded binary accuracy", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "ba_pred")
  local labels = tf.placeholder(graph, "float32", { 2 }, "ba_true")
  local accuracy = tf.metrics.binary_accuracy(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local value = session:run({ [predictions] = { 0.8, 0.2 },
    [labels] = { 1, 1 } }, { accuracy })[1]:totable()
  assert_true(math.abs(value - 0.5) < 1e-6)
  session:close()
end)

test("builds crossentropy and false-negative metrics", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "metric_zero", "float32")
  local one = tf.constant(graph, { 1 }, "metric_one", "float32")
  local probs = tf.constant(graph, { { 0.5, 0.5 } }, "metric_probs",
    "float32")
  local targets = tf.constant(graph, { { 1, 0 } }, "metric_targets",
    "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "metric_logits",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "metric_sparse", "int32")
  local binary = tf.metrics.binary_crossentropy(graph, zero, one)
  local categorical = tf.metrics.categorical_crossentropy(graph, probs,
    targets)
  local sparse_ce = tf.metrics.sparse_categorical_crossentropy(graph, logits,
    sparse)
  local divergence = tf.metrics.kullback_leibler_divergence(graph, probs,
    targets)
  local false_negative = tf.metrics.false_negative_rate(graph,
    tf.constant(graph, { { 0.1 } }, "metric_pred", "float32"),
    tf.constant(graph, { { 1 } }, "metric_label", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { binary, categorical, sparse_ce,
    divergence, false_negative })
  local expected = math.log(2)
  assert_true(math.abs(result[1]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[2]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[3]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - expected) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-5)
  session:close()
end)

test("builds additional binary confusion metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0.9, 0.8, 0.2, 0.1 },
    "confusion_predictions", "float32")
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "confusion_labels",
    "float32")
  local ppv = tf.metrics.positive_predictive_value(graph, predictions, labels)
  local fdr = tf.metrics.false_discovery_rate(graph, predictions, labels)
  local tnr = tf.metrics.true_negative_rate(graph, predictions, labels)
  local fom = tf.metrics.false_omission_rate(graph, predictions, labels)
  local csi = tf.metrics.critical_success_index(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local result = session:run({}, { ppv, fdr, tnr, fom, csi })
  assert_true(math.abs(result[1]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[3]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[4]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[5]:totable() - 1 / 3) < 1e-5)
  session:close()
end)

test("builds likelihood and prevalence metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0.9, 0.8, 0.2, 0.1 },
    "likelihood_predictions", "float32")
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "likelihood_labels",
    "float32")
  local lr_pos = tf.metrics.positive_likelihood_ratio(graph, predictions,
    labels)
  local lr_neg = tf.metrics.negative_likelihood_ratio(graph, predictions,
    labels)
  local dor = tf.metrics.diagnostic_odds_ratio(graph, predictions, labels)
  local fmi = tf.metrics.fowlkes_mallows_index(graph, predictions, labels)
  local prevalence = tf.metrics.prevalence(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local result = session:run({}, { lr_pos, lr_neg, dor, fmi, prevalence })
  assert_true(math.abs(result[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable() - 0.5) < 1e-5)
  assert_true(math.abs(result[5]:totable() - 0.5) < 1e-6)
  session:close()
end)

test("builds binary confusion count metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0.9, 0.8, 0.2, 0.1 },
    "count_predictions", "float32")
  local labels = tf.constant(graph, { 1, 0, 1, 0 }, "count_labels", "float32")
  local tp = tf.metrics.true_positives(graph, predictions, labels)
  local fp = tf.metrics.false_positives(graph, predictions, labels)
  local tn = tf.metrics.true_negatives(graph, predictions, labels)
  local fn = tf.metrics.false_negatives(graph, predictions, labels)
  local total = tf.metrics.total(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local result = session:run({}, { tp, fp, tn, fn, total })
  assert_true(math.abs(result[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable() - 1) < 1e-6)
  assert_true(math.abs(result[5]:totable() - 4) < 1e-6)
  session:close()
end)

test("builds focal, cosine-distance, and sparse-hinge metrics", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "focal_zero", "float32")
  local one = tf.constant(graph, { 1 }, "focal_one", "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "focal_logits",
    "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "focal_one_hot",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "focal_sparse", "int32")
  local binary = tf.metrics.binary_focal_crossentropy(graph, zero, one)
  local categorical = tf.metrics.categorical_focal_crossentropy(graph, logits,
    one_hot)
  local sparse_focal = tf.metrics.sparse_categorical_focal_crossentropy(graph,
    logits, sparse)
  local cosine = tf.metrics.cosine_distance(graph,
    tf.constant(graph, { { 1, 0 } }, "focal_a", "float32"),
    tf.constant(graph, { { 1, 0 } }, "focal_b", "float32"))
  local hinge = tf.metrics.sparse_categorical_hinge(graph,
    tf.constant(graph, { { 2, 0 } }, "focal_hinge_logits", "float32"),
    sparse)
  local session = tf.Session.new(graph)
  local result = session:run({}, { binary, categorical, sparse_focal, cosine,
    hinge })
  assert_true(result[1]:totable() > 0 and result[1]:totable() < math.log(2))
  assert_true(result[2]:totable() > 0)
  assert_true(result[3]:totable() > 0)
  assert_true(math.abs(result[4]:totable()) < 1e-6)
  assert_true(math.abs(result[5]:totable()) < 1e-6)
  session:close()
end)

test("builds softmax, sigmoid, and KL divergence metrics", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "alias_zero", "float32")
  local one = tf.constant(graph, { 1 }, "alias_one", "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "alias_logits",
    "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "alias_one_hot",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "alias_sparse", "int32")
  local softmax = tf.metrics.softmax_crossentropy(graph, logits, one_hot)
  local logistic = tf.metrics.softmax_crossentropy_with_logits(graph, logits,
    one_hot)
  local sparse_softmax = tf.metrics.sparse_softmax_crossentropy(graph, logits,
    sparse)
  local sigmoid = tf.metrics.sigmoid_crossentropy(graph, zero, one)
  local divergence = tf.metrics.kl_divergence(graph,
    tf.constant(graph, { { 0.5, 0.5 } }, "alias_probs", "float32"),
    one_hot)
  local session = tf.Session.new(graph)
  local result = session:run({}, { softmax, logistic, sparse_softmax, sigmoid,
    divergence })
  local expected = math.log(2)
  assert_true(math.abs(result[1]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[2]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[3]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[4]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] - expected) < 1e-5)
  session:close()
end)

test("builds quantile loss and metric", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0 }, "quantile_pred", "float32")
  local targets = tf.constant(graph, { 1 }, "quantile_target", "float32")
  local loss = tf.losses.quantile_loss(graph, predictions, targets)
  local metric = tf.metrics.quantile_loss(graph, predictions, targets,
    { quantile = 0.5 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { loss, metric })
  assert_true(math.abs(result[1]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 0.5) < 1e-6)
  session:close()
end)

test("builds multiclass macro and micro metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0, 1, 2 }, "mc_predictions",
    "int64")
  local labels = tf.constant(graph, { 0, 1, 1 }, "mc_labels", "int32")
  local precision = tf.metrics.macro_precision(graph, predictions, labels, 3)
  local recall = tf.metrics.macro_recall(graph, predictions, labels, 3)
  local f1 = tf.metrics.macro_f1(graph, predictions, labels, 3)
  local micro_precision = tf.metrics.micro_precision(graph, predictions,
    labels)
  local micro_recall = tf.metrics.micro_recall(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local result = session:run({}, { precision, recall, f1, micro_precision,
    micro_recall })
  assert_true(math.abs(result[1]:totable() - 2 / 3) < 1e-5)
  assert_true(math.abs(result[2]:totable() - 0.5) < 1e-5)
  assert_true(math.abs(result[3]:totable() - 5 / 9) < 1e-5)
  assert_true(math.abs(result[4]:totable() - 2 / 3) < 1e-5)
  assert_true(math.abs(result[5]:totable() - 2 / 3) < 1e-5)
  session:close()
end)

test("builds underscore crossentropy metric aliases", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "alias2_zero", "float32")
  local one = tf.constant(graph, { 1 }, "alias2_one", "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "alias2_logits",
    "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "alias2_one_hot",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "alias2_sparse", "int32")
  local binary = tf.metrics.binary_cross_entropy(graph, zero, one)
  local sigmoid = tf.metrics.sigmoid_cross_entropy(graph, zero, one)
  local softmax = tf.metrics.softmax_cross_entropy(graph, logits, one_hot)
  local sparse_softmax = tf.metrics.sparse_categorical_cross_entropy(graph,
    logits, sparse)
  local categorical = tf.metrics.categorical_cross_entropy(graph,
    tf.constant(graph, { { 0.5, 0.5 } }, "alias2_probs", "float32"), one_hot)
  local session = tf.Session.new(graph)
  local result = session:run({}, { binary, sigmoid, softmax, sparse_softmax,
    categorical })
  local expected = math.log(2)
  assert_true(math.abs(result[1]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[2]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[3]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[4]:totable() - expected) < 1e-5)
  assert_true(math.abs(result[5]:totable() - expected) < 1e-5)
  session:close()
end)

test("builds focal and softmax metric aliases", function()
  local graph = tf.Graph.new()
  local logits = tf.constant(graph, { { 0, 0 } }, "alias3_logits",
    "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "alias3_one_hot",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "alias3_sparse", "int32")
  local binary_focal = tf.metrics.binary_focal_cross_entropy(graph,
    tf.constant(graph, { 0 }, "alias3_zero", "float32"),
    tf.constant(graph, { 1 }, "alias3_one", "float32"))
  local categorical_focal = tf.metrics.categorical_focal_cross_entropy(graph,
    logits, one_hot)
  local sparse_focal = tf.metrics.sparse_categorical_focal_cross_entropy(graph,
    logits, sparse)
  local softmax = tf.metrics.softmax_cross_entropy_with_logits(graph, logits,
    one_hot)
  local sparse_softmax = tf.metrics.sparse_softmax_cross_entropy(graph, logits,
    sparse)
  local session = tf.Session.new(graph)
  local result = session:run({}, { binary_focal, categorical_focal,
    sparse_focal, softmax, sparse_softmax })
  assert_true(result[1]:totable() > 0)
  assert_true(result[2]:totable() > 0)
  assert_true(result[3]:totable() > 0)
  assert_true(math.abs(result[4]:totable() - math.log(2)) < 1e-5)
  assert_true(math.abs(result[5]:totable() - math.log(2)) < 1e-5)
  session:close()
end)

test("builds confusion matrices and hamming metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0, 1, 2 }, "cm_pred", "int64")
  local labels = tf.constant(graph, { 0, 1, 1 }, "cm_labels", "int32")
  local hamming = tf.metrics.hamming_loss(graph, predictions, labels)
  local zero_one = tf.metrics.zero_one_loss(graph, predictions, labels)
  local matrix = tf.metrics.multiclass_confusion_matrix(graph, predictions,
    labels, 3)
  local binary_matrix = tf.metrics.binary_confusion_matrix(graph,
    tf.constant(graph, { 0.9, 0.8, 0.2, 0.1 }, "cm_scores", "float32"),
    tf.constant(graph, { 1, 0, 1, 0 }, "cm_targets", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { hamming, zero_one, matrix,
    binary_matrix })
  assert_true(math.abs(result[1]:totable() - 1 / 3) < 1e-5)
  assert_true(math.abs(result[2]:totable() - 1 / 3) < 1e-5)
  assert_eq(table.concat(result[3]:shape(), ","), "3,3")
  assert_eq(table.concat(result[3]:totable()[1], ","), "1,0,0")
  assert_eq(table.concat(result[3]:totable()[2], ","), "0,1,1")
  assert_eq(table.concat(result[4]:totable()[1], ","), "1,1")
  assert_eq(table.concat(result[4]:totable()[2], ","), "1,1")
  session:close()
end)

test("builds weighted multiclass and binary omission/threat metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { 0, 1, 2, 2 }, "wm_pred", "int64")
  local labels = tf.constant(graph, { 0, 1, 1, 2 }, "wm_labels", "int32")
  local precision = tf.metrics.weighted_precision(graph, predictions, labels, 3)
  local recall = tf.metrics.weighted_recall(graph, predictions, labels, 3)
  local f1 = tf.metrics.weighted_f1(graph, predictions, labels, 3)
  local scores = tf.constant(graph, { 0.9, 0.8, 0.2, 0.1 }, "wm_scores",
    "float32")
  local targets = tf.constant(graph, { 1, 0, 1, 0 }, "wm_targets", "float32")
  local omission = tf.metrics.false_omission_rate(graph, scores, targets)
  local threat = tf.metrics.threat_score(graph, scores, targets)
  local session = tf.Session.new(graph)
  local result = session:run({}, { precision, recall, f1, omission, threat })
  assert_true(math.abs(result[1]:totable() - 0.875) < 1e-5)
  assert_true(math.abs(result[2]:totable() - 0.75) < 1e-5)
  assert_true(math.abs(result[3]:totable() - 0.75) < 1e-5)
  assert_true(math.abs(result[4]:totable() - 0.5) < 1e-5)
  assert_true(math.abs(result[5]:totable() - 1 / 3) < 1e-5)
  session:close()
end)

test("builds dice, tversky, and generalized cross entropy losses", function()
  local graph = tf.Graph.new()
  local predictions = tf.constant(graph, { { 1, 0 } }, "gt_pred", "float32")
  local targets = tf.constant(graph, { { 1, 1 } }, "gt_target", "float32")
  local dice = tf.losses.dice(graph, predictions, targets,
    { axes = { 1 } })
  local tversky = tf.losses.tversky(graph, predictions, targets,
    { axes = { 1 }, alpha = 0.5, beta = 0.5 })
  local dice_metric = tf.metrics.dice(graph, predictions, targets,
    { axes = { 1 } })
  local probs = tf.constant(graph, { { 0.25, 0.75 } }, "gt_probs", "float32")
  local labels = tf.constant(graph, { 1 }, "gt_labels", "int32")
  local gce = tf.losses.categorical_generalized_cross_entropy(graph, probs,
    labels, { q = 0.5, num_classes = 2 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { dice, tversky, dice_metric, gce })
  assert_true(math.abs(result[1]:totable()[1] - 1 / 3) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 1 / 3) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1] - 1 / 3) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - 2 * (1 - math.sqrt(0.75))) <
    1e-5)
  session:close()
end)
