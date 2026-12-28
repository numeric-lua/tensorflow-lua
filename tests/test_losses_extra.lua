local tf = require("tensorflow")

test("computes Huber, hinge, and categorical hinge losses", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 3 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 3 }, "target")
  local huber = tf.losses.huber(graph, predictions, targets, { delta = 1 })
  local hinge = tf.losses.hinge(graph, predictions, targets, { margin = 1 })
  local session = tf.Session.new(graph)
  local value = session:run({
    [predictions] = { 0.5, 2, -1 }, [targets] = { -1, 1, 1 },
  }, { huber, hinge })
  assert_true(math.abs(value[1]:totable() - (1.0 + 0.5 + 1.5) / 3) < 1e-5)
  assert_true(math.abs(value[2]:totable() - (1.5 + 0 + 2) / 3) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 2, 3 }, "logits")
  local labels = tf.placeholder(graph2, "float32", { 2, 3 }, "labels")
  local categorical = tf.losses.categorical_hinge(graph2, logits, labels)
  local session2 = tf.Session.new(graph2)
  local loss = session2:run({
    [logits] = { { 0, 3, 1 }, { 2, 0, 1 } },
    [labels] = { { 1, 0, 0 }, { 1, 0, 0 } },
  }, { categorical })[1]:totable()
  assert_true(math.abs(loss - (4 + 0) / 2) < 1e-5)
  session2:close()
end)

test("weights dense softmax cross entropy by class", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 2, 2 }, "logits")
  local labels = tf.placeholder(graph, "float32", { 2, 2 }, "labels")
  local loss = tf.losses.softmax_cross_entropy(graph, logits, labels, {
    per_example = false, class_weights = { [0] = 1, [1] = 3 },
  })
  local session = tf.Session.new(graph)
  local value = session:run({
    [logits] = { { 1, 0 }, { 0, 1 } },
    [labels] = { { 1, 0 }, { 0, 1 } },
  }, { loss })[1]:totable()
  assert_true(value > 0)
  session:close()
end)

test("computes precision, recall, and F1", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 4 }, "prob")
  local labels = tf.placeholder(graph, "float32", { 4 }, "labels")
  local precision = tf.metrics.precision(graph, predictions, labels,
    { name = "precision" })
  local recall = tf.metrics.recall(graph, predictions, labels,
    { name = "recall" })
  local f1 = tf.metrics.f1(graph, predictions, labels, { name = "f1" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0.9, 0.8, 0.2, 0.1 },
    [labels] = { 1, 0, 1, 0 },
  }, { precision, recall, f1 })
  assert_true(math.abs(values[1]:totable() - 0.5) < 1e-5)
  assert_true(math.abs(values[2]:totable() - 0.5) < 1e-5)
  assert_true(math.abs(values[3]:totable() - 0.5) < 1e-5)
  session:close()
end)

test("computes macro multiclass precision, recall, and F1", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "int64", { 4 }, "class_pred")
  local labels = tf.placeholder(graph, "int32", { 4 }, "class_label")
  local precision, recall, f1, per_class = tf.metrics.multiclass_prf(
    graph, predictions, labels, 3, { name = "macro" })
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0, 1, 2, 0 },
    [labels] = { 0, 1, 2, 1 },
  }, { precision, recall, f1, per_class.precision[1] })
  assert_true(math.abs(values[1]:totable() - (5 / 6)) < 1e-5)
  assert_true(math.abs(values[2]:totable() - (5 / 6)) < 1e-5)
  assert_true(math.abs(values[3]:totable() - (7 / 9)) < 1e-5)
  assert_true(math.abs(values[4]:totable() - 1.0) < 1e-5)
  session:close()
end)

test("computes binary ROC AUC including ties", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 4 }, "auc_pred")
  local labels = tf.placeholder(graph, "float32", { 4 }, "auc_label")
  local auc = tf.metrics.auc(graph, predictions, labels, { name = "auc" })
  local session = tf.Session.new(graph)
  local perfect = session:run({
    [predictions] = { 0.9, 0.8, 0.2, 0.1 },
    [labels] = { 1, 1, 0, 0 },
  }, { auc })[1]:totable()
  assert_true(math.abs(perfect - 1) < 1e-6)
  local reversed = session:run({
    [predictions] = { 0.1, 0.2, 0.8, 0.9 },
    [labels] = { 1, 1, 0, 0 },
  }, { auc })[1]:totable()
  assert_true(math.abs(reversed) < 1e-6)
  session:close()
end)

test("computes probability, Poisson, KL, hinge, and cosine losses", function()
  local graph = tf.Graph.new()
  local probabilities = tf.placeholder(graph, "float32", { 2 },
    "probabilities")
  local labels = tf.placeholder(graph, "float32", { 2 }, "labels")
  local log_loss = tf.losses.log_loss(graph, probabilities, labels)
  local kld = tf.losses.kullback_leibler_divergence(graph, probabilities,
    labels)
  local poisson = tf.losses.poisson(graph, probabilities, labels)
  local hinge = tf.losses.squared_hinge(graph, probabilities, labels)
  local session = tf.Session.new(graph)
  local values = session:run({
    [probabilities] = { 0.5, 0.5 }, [labels] = { 1, 0 },
  }, { log_loss, kld, poisson, hinge })
  assert_true(math.abs(values[1]:totable() - math.log(2)) < 1e-5)
  assert_true(math.abs(values[2]:totable() - math.log(2) / 2) < 1e-5)
  assert_true(math.abs(values[3]:totable() -
    ((0.5 - math.log(0.5)) + 0.5) / 2) < 1e-5)
  assert_true(math.abs(values[4]:totable() - 0.625) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local predictions = tf.placeholder(graph2, "float32", { 2, 2 }, "pred")
  local targets = tf.placeholder(graph2, "float32", { 2, 2 }, "target")
  local cosine = tf.losses.cosine_distance(graph2, predictions, targets)
  local session2 = tf.Session.new(graph2)
  local loss = session2:run({
    [predictions] = { { 1, 0 }, { 0, 2 } },
    [targets] = { { 1, 0 }, { 0, 1 } },
  }, { cosine })[1]:totable()
  assert_true(math.abs(loss) < 1e-6)
  session2:close()
end)

test("computes pairwise, logcosh, focal, contrastive, and sparse hinge", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local pairwise = tf.losses.mean_pairwise_squared_error(graph, predictions,
    targets)
  local logcosh = tf.losses.logcosh(graph, predictions, targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 2 }, [targets] = { 0, 0 },
  }, { pairwise, logcosh })
  assert_true(math.abs(values[1]:totable() - 1) < 1e-5)
  assert_true(math.abs(values[2]:totable() -
    (math.log(math.cosh(1)) + math.log(math.cosh(2))) / 2) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 1 }, "logits")
  local labels = tf.placeholder(graph2, "float32", { 1 }, "labels")
  local focal = tf.losses.sigmoid_focal_cross_entropy(graph2, logits, labels)
  local session2 = tf.Session.new(graph2)
  local focal_value = session2:run({
    [logits] = { 0 }, [labels] = { 1 },
  }, { focal })[1]:totable()
  assert_true(math.abs(focal_value - 0.25 * 0.25 * math.log(2)) < 1e-5)
  session2:close()

  local graph3 = tf.Graph.new()
  local embeddings = tf.placeholder(graph3, "float32", { 2, 2 }, "emb")
  local pair_target = tf.placeholder(graph3, "float32", { 2, 2 },
    "pair_target")
  local same_labels = tf.placeholder(graph3, "float32", { 2 }, "same")
  local contrastive = tf.losses.contrastive_loss(graph3, embeddings,
    pair_target, same_labels, { margin = 1 })
  local session3 = tf.Session.new(graph3)
  local contrastive_value = session3:run({
    [embeddings] = { { 1, 0 }, { 2, 0 } },
    [pair_target] = { { 0, 0 }, { 2, 0 } },
    [same_labels] = { 1, 0 },
  }, { contrastive })[1]:totable()
  assert_true(math.abs(contrastive_value - 1) < 1e-5)
  session3:close()

  local graph4 = tf.Graph.new()
  local scores = tf.placeholder(graph4, "float32", { 1, 2 }, "scores")
  local classes = tf.placeholder(graph4, "int32", { 1 }, "classes")
  local sparse = tf.losses.sparse_categorical_hinge(graph4, scores, classes)
  local session4 = tf.Session.new(graph4)
  local sparse_value = session4:run({
    [scores] = { { 3, 0 } }, [classes] = { 0 },
  }, { sparse })[1]:totable()
  assert_true(math.abs(sparse_value) < 1e-6)
  session4:close()
end)

test("computes regression, top-k, IoU, and cosine metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local mae = tf.metrics.mean_absolute_error(graph, predictions, targets)
  local mse = tf.metrics.mean_squared_error(graph, predictions, targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 3 }, [targets] = { 2, 1 },
  }, { mae, mse })
  assert_true(math.abs(values[1]:totable() - 1.5) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 2.5) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 2, 2 }, "logits")
  local labels = tf.placeholder(graph2, "int32", { 2 }, "labels")
  local top_k = tf.metrics.top_k_accuracy(graph2, logits, labels, { k = 1 })
  local session2 = tf.Session.new(graph2)
  local accuracy = session2:run({
    [logits] = { { 0.9, 0.1 }, { 0.2, 0.8 } }, [labels] = { 0, 0 },
  }, { top_k })[1]:totable()
  assert_true(math.abs(accuracy - 0.5) < 1e-6)
  session2:close()

  local graph3 = tf.Graph.new()
  local probabilities = tf.placeholder(graph3, "float32", { 2 }, "prob")
  local binary = tf.placeholder(graph3, "float32", { 2 }, "binary")
  local iou = tf.metrics.binary_iou(graph3, probabilities, binary)
  local session3 = tf.Session.new(graph3)
  local iou_value = session3:run({
    [probabilities] = { 0.9, 0.1 }, [binary] = { 1, 0 },
  }, { iou })[1]:totable()
  assert_true(math.abs(iou_value - 1) < 1e-6)
  session3:close()

  local graph4 = tf.Graph.new()
  local a = tf.placeholder(graph4, "float32", { 1, 2 }, "a")
  local b = tf.placeholder(graph4, "float32", { 1, 2 }, "b")
  local cosine = tf.metrics.cosine_proximity(graph4, a, b)
  local session4 = tf.Session.new(graph4)
  local cosine_value = session4:run({
    [a] = { { 1, 0 } }, [b] = { { 1, 0 } },
  }, { cosine })[1]:totable()
  assert_true(math.abs(cosine_value - 1) < 1e-6)
  session4:close()
end)

test("computes binary rates and mean IoU metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 3 }, "pred")
  local labels = tf.placeholder(graph, "float32", { 3 }, "labels")
  local tpr = tf.metrics.true_positive_rate(graph, predictions, labels)
  local fpr = tf.metrics.false_positive_rate(graph, predictions, labels)
  local specificity = tf.metrics.specificity(graph, predictions, labels)
  local npv = tf.metrics.negative_predictive_value(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0.9, 0.1, 0.8 }, [labels] = { 1, 0, 1 },
  }, { tpr, fpr, specificity, npv })
  assert_true(math.abs(values[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[2]:totable()) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[4]:totable() - 1) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local classes = tf.placeholder(graph2, "int32", { 3 }, "classes")
  local targets = tf.placeholder(graph2, "int32", { 3 }, "targets")
  local iou = tf.metrics.mean_iou(graph2, classes, targets, 2)
  local session2 = tf.Session.new(graph2)
  local value = session2:run({
    [classes] = { 0, 1, 1 }, [targets] = { 0, 1, 0 },
  }, { iou })[1]:totable()
  assert_true(math.abs(value - 0.5) < 1e-6)
  session2:close()
end)

test("computes percentage, logarithmic, top-k, and kappa metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local mape = tf.metrics.mean_absolute_percentage_error(graph, predictions,
    targets)
  local msle = tf.metrics.mean_squared_logarithmic_error(graph, predictions,
    targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 2 }, [targets] = { 2, 4 },
  }, { mape, msle })
  assert_true(math.abs(values[1]:totable() - 50) < 1e-5)
  local expected_msle = ((math.log(2) - math.log(3)) ^ 2 +
    (math.log(3) - math.log(5)) ^ 2) / 2
  assert_true(math.abs(values[2]:totable() - expected_msle) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 2, 3 }, "logits")
  local labels = tf.placeholder(graph2, "int32", { 2 }, "labels")
  local precision = tf.metrics.precision_at_k(graph2, logits, labels, { k = 1 })
  local recall = tf.metrics.recall_at_k(graph2, logits, labels, { k = 1 })
  local session2 = tf.Session.new(graph2)
  local at_k = session2:run({
    [logits] = { { 0.9, 0.1, 0 }, { 0.2, 0.8, 0 } }, [labels] = { 0, 1 },
  }, { precision, recall })
  assert_true(math.abs(at_k[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(at_k[2]:totable() - 1) < 1e-6)
  session2:close()

  local graph3 = tf.Graph.new()
  local predicted = tf.placeholder(graph3, "int32", { 2 }, "predicted")
  local actual = tf.placeholder(graph3, "int32", { 2 }, "actual")
  local kappa = tf.metrics.cohen_kappa(graph3, predicted, actual, 2)
  local session3 = tf.Session.new(graph3)
  local value = session3:run({
    [predicted] = { 0, 1 }, [actual] = { 0, 1 },
  }, { kappa })[1]:totable()
  assert_true(math.abs(value - 1) < 1e-6)
  session3:close()
end)

test("computes percentage, log, focal, and cosine losses", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local mape = tf.losses.mean_absolute_percentage_error(graph, predictions,
    targets)
  local msle = tf.losses.mean_squared_logarithmic_error(graph, predictions,
    targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 2 }, [targets] = { 2, 4 },
  }, { mape, msle })
  assert_true(math.abs(values[1]:totable() - 50) < 1e-5)
  local expected_msle = ((math.log(2) - math.log(3)) ^ 2 +
    (math.log(3) - math.log(5)) ^ 2) / 2
  assert_true(math.abs(values[2]:totable() - expected_msle) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 1, 2 }, "logits")
  local labels = tf.placeholder(graph2, "float32", { 1, 2 }, "labels")
  local focal = tf.losses.categorical_focal_cross_entropy(graph2, logits,
    labels)
  local session2 = tf.Session.new(graph2)
  local focal_value = session2:run({
    [logits] = { { 0, 0 } }, [labels] = { { 1, 0 } },
  }, { focal })[1]:totable()
  assert_true(math.abs(focal_value - 0.25 * 0.25 * math.log(2)) < 1e-5)
  session2:close()

  local graph3 = tf.Graph.new()
  local sparse_logits = tf.placeholder(graph3, "float32", { 1, 2 },
    "sparse_logits")
  local sparse_labels = tf.placeholder(graph3, "int32", { 1 }, "sparse_labels")
  local sparse_focal = tf.losses.sparse_categorical_focal_cross_entropy(
    graph3, sparse_logits, sparse_labels)
  local session3 = tf.Session.new(graph3)
  local sparse_value = session3:run({
    [sparse_logits] = { { 0, 0 } }, [sparse_labels] = { 0 },
  }, { sparse_focal })[1]:totable()
  assert_true(math.abs(sparse_value - 0.25 * 0.25 * math.log(2)) < 1e-5)
  session3:close()

  local graph4 = tf.Graph.new()
  local a = tf.placeholder(graph4, "float32", { 1, 2 }, "a")
  local b = tf.placeholder(graph4, "float32", { 1, 2 }, "b")
  local cosine = tf.losses.cosine_similarity(graph4, a, b)
  local session4 = tf.Session.new(graph4)
  local cosine_value = session4:run({
    [a] = { { 1, 0 } }, [b] = { { 1, 0 } },
  }, { cosine })[1]:totable()
  assert_true(math.abs(cosine_value - 1) < 1e-6)
  session4:close()
end)

test("computes categorical and sparse accuracy metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2, 2 }, "pred")
  local one_hot = tf.placeholder(graph, "float32", { 2, 2 }, "one_hot")
  local categorical = tf.metrics.categorical_accuracy(graph, predictions,
    one_hot)
  local session = tf.Session.new(graph)
  local accuracy = session:run({
    [predictions] = { { 0.9, 0.1 }, { 0.2, 0.8 } },
    [one_hot] = { { 1, 0 }, { 1, 0 } },
  }, { categorical })[1]:totable()
  assert_true(math.abs(accuracy - 0.5) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 2, 2 }, "logits")
  local labels = tf.placeholder(graph2, "int32", { 2 }, "labels")
  local sparse = tf.metrics.sparse_categorical_accuracy(graph2, logits, labels)
  local top_k = tf.metrics.sparse_top_k_accuracy(graph2, logits, labels,
    { k = 1 })
  local session2 = tf.Session.new(graph2)
  local values = session2:run({
    [logits] = { { 0.9, 0.1 }, { 0.2, 0.8 } }, [labels] = { 0, 0 },
  }, { sparse, top_k })
  assert_true(math.abs(values[1]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 0.5) < 1e-6)
  session2:close()

  local graph3 = tf.Graph.new()
  local values_in = tf.placeholder(graph3, "float32", { 2 }, "values")
  local mean_prediction = tf.metrics.mean_prediction(graph3, values_in)
  local mean_label = tf.metrics.mean_label(graph3, values_in)
  local session3 = tf.Session.new(graph3)
  local means = session3:run({ [values_in] = { 1, 3 } },
    { mean_prediction, mean_label })
  assert_true(math.abs(means[1]:totable() - 2) < 1e-6)
  assert_true(math.abs(means[2]:totable() - 2) < 1e-6)
  session3:close()
end)

test("computes RMSE, R2, variance, median, and max errors", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local rmse = tf.metrics.root_mean_squared_error(graph, predictions, targets)
  local r2 = tf.metrics.r2_score(graph, predictions, targets)
  local explained = tf.metrics.explained_variance(graph, predictions, targets)
  local median = tf.metrics.median_absolute_error(graph, predictions, targets)
  local maximum = tf.metrics.max_error(graph, predictions, targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 3 }, [targets] = { 2, 1 },
  }, { rmse, r2, explained, median, maximum })
  assert_true(math.abs(values[1]:totable() - math.sqrt(2.5)) < 1e-5)
  assert_true(math.abs(values[2]:totable() + 9) < 1e-5)
  assert_true(math.abs(values[3]:totable() + 8) < 1e-5)
  assert_true(math.abs(values[4]:totable() - 1.5) < 1e-6)
  assert_true(math.abs(values[5]:totable() - 2) < 1e-6)
  session:close()
end)

test("computes balanced, MCC, Jaccard, Brier, and log-loss metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 4 }, "pred")
  local labels = tf.placeholder(graph, "float32", { 4 }, "labels")
  local balanced = tf.metrics.balanced_accuracy(graph, predictions, labels)
  local mcc = tf.metrics.matthews_corrcoef(graph, predictions, labels)
  local jaccard = tf.metrics.jaccard_score(graph, predictions, labels)
  local brier = tf.metrics.brier_score(graph, predictions, labels)
  local log_loss = tf.metrics.log_loss(graph, predictions, labels)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0.9, 0.1, 0.8, 0.2 },
    [labels] = { 1, 0, 1, 0 },
  }, { balanced, mcc, jaccard, brier, log_loss })
  assert_true(math.abs(values[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[4]:totable() - 0.025) < 1e-6)
  local expected = -(math.log(0.9) * 2 + math.log(0.8) * 2) / 4
  assert_true(math.abs(values[5]:totable() - expected) < 1e-6)
  session:close()
end)

test("computes loss-style metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local huber = tf.metrics.huber(graph, predictions, targets, { delta = 1 })
  local hinge = tf.metrics.hinge(graph, predictions, targets, { margin = 1 })
  local squared = tf.metrics.squared_hinge(graph, predictions, targets,
    { margin = 1 })
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 0.5, 2 }, [targets] = { -1, 1 },
  }, { huber, hinge, squared })
  assert_true(math.abs(values[1]:totable() - 0.75) < 1e-6)
  assert_true(math.abs(values[2]:totable() - 0.75) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 1.125) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local rates = tf.placeholder(graph2, "float32", { 2 }, "rates")
  local counts = tf.placeholder(graph2, "float32", { 2 }, "counts")
  local poisson = tf.metrics.poisson(graph2, rates, counts)
  local session2 = tf.Session.new(graph2)
  local poisson_value = session2:run({
    [rates] = { 2, 3 }, [counts] = { 1, 2 },
  }, { poisson })[1]:totable()
  assert_true(math.abs(poisson_value -
    ((2 - math.log(2)) + (3 - 2 * math.log(3))) / 2) < 1e-6)
  session2:close()
end)

test("computes similarity and focal-style metrics", function()
  local graph = tf.Graph.new()
  local predictions = tf.placeholder(graph, "float32", { 2 }, "pred")
  local targets = tf.placeholder(graph, "float32", { 2 }, "target")
  local pairwise = tf.metrics.mean_pairwise_squared_error(graph, predictions,
    targets)
  local logcosh = tf.metrics.logcosh(graph, predictions, targets)
  local session = tf.Session.new(graph)
  local values = session:run({
    [predictions] = { 1, 2 }, [targets] = { 0, 0 },
  }, { pairwise, logcosh })
  assert_true(math.abs(values[1]:totable() - 1) < 1e-6)
  assert_true(math.abs(values[2]:totable() -
    (math.log(math.cosh(1)) + math.log(math.cosh(2))) / 2) < 1e-6)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 1 }, "logits")
  local labels = tf.placeholder(graph2, "float32", { 1 }, "labels")
  local focal = tf.metrics.sigmoid_focal_cross_entropy(graph2, logits, labels)
  local session2 = tf.Session.new(graph2)
  local focal_value = session2:run({
    [logits] = { 0 }, [labels] = { 1 },
  }, { focal })[1]:totable()
  assert_true(math.abs(focal_value - 0.25 * 0.25 * math.log(2)) < 1e-6)
  session2:close()

  local graph3 = tf.Graph.new()
  local a = tf.placeholder(graph3, "float32", { 1, 2 }, "a")
  local b = tf.placeholder(graph3, "float32", { 1, 2 }, "b")
  local cosine = tf.metrics.cosine_similarity(graph3, a, b)
  local session3 = tf.Session.new(graph3)
  local cosine_value = session3:run({
    [a] = { { 1, 0 } }, [b] = { { 1, 0 } },
  }, { cosine })[1]:totable()
  assert_true(math.abs(cosine_value - 1) < 1e-6)
  session3:close()

  local graph4 = tf.Graph.new()
  local p = tf.placeholder(graph4, "float32", { 1, 2 }, "p")
  local t = tf.placeholder(graph4, "float32", { 1, 2 }, "t")
  local same = tf.placeholder(graph4, "float32", { 1 }, "same")
  local contrastive = tf.metrics.contrastive_loss(graph4, p, t, same)
  local session4 = tf.Session.new(graph4)
  local contrastive_value = session4:run({
    [p] = { { 1, 0 } }, [t] = { { 0, 0 } }, [same] = { 1 },
  }, { contrastive })[1]:totable()
  assert_true(math.abs(contrastive_value - 1) < 1e-5)
  session4:close()
end)

test("computes categorical, focal, sparse, sigmoid, and KL losses", function()
  local graph = tf.Graph.new()
  local probabilities = tf.placeholder(graph, "float32", { 1, 2 }, "prob")
  local one_hot = tf.placeholder(graph, "float32", { 1, 2 }, "one_hot")
  local categorical = tf.losses.categorical_cross_entropy(graph,
    probabilities, one_hot)
  local kl = tf.losses.kl_divergence(graph, probabilities, one_hot)
  local session = tf.Session.new(graph)
  local values = session:run({
    [probabilities] = { { 0.5, 0.5 } }, [one_hot] = { { 1, 0 } },
  }, { categorical, kl })
  assert_true(math.abs(values[1]:totable() - math.log(2)) < 1e-5)
  assert_true(math.abs(values[2]:totable()[1] - math.log(2)) < 1e-5)
  session:close()

  local graph2 = tf.Graph.new()
  local logits = tf.placeholder(graph2, "float32", { 1 }, "logits")
  local labels = tf.placeholder(graph2, "float32", { 1 }, "labels")
  local focal = tf.losses.binary_focal_cross_entropy(graph2, logits, labels)
  local sigmoid = tf.losses.sigmoid_cross_entropy(graph2, logits, labels)
  local session2 = tf.Session.new(graph2)
  local values2 = session2:run({
    [logits] = { 0 }, [labels] = { 1 },
  }, { focal, sigmoid })
  assert_true(math.abs(values2[1]:totable() - 0.25 * 0.25 * math.log(2)) <
    1e-5)
  assert_true(math.abs(values2[2]:totable() - math.log(2)) < 1e-5)
  session2:close()

  local graph3 = tf.Graph.new()
  local sparse_logits = tf.placeholder(graph3, "float32", { 1, 2 },
    "sparse_logits")
  local sparse_labels = tf.placeholder(graph3, "int32", { 1 }, "sparse_labels")
  local sparse = tf.losses.sparse_categorical_cross_entropy(graph3,
    sparse_logits, sparse_labels)
  local session3 = tf.Session.new(graph3)
  local sparse_value = session3:run({
    [sparse_logits] = { { 1, 0 } }, [sparse_labels] = { 0 },
  }, { sparse })[1]:totable()
  assert_true(math.abs(sparse_value - math.log(1 + math.exp(-1))) < 1e-5)
  session3:close()
end)

test("exposes top-k categorical metric aliases", function()
  local graph = tf.Graph.new()
  local logits = tf.constant(graph, { { 0.9, 0.1 }, { 0.2, 0.8 } },
    "alias_logits", "float32")
  local labels = tf.constant(graph, { 0, 0 }, "alias_labels", "int32")
  local categorical = tf.metrics.top_k_categorical_accuracy(graph, logits,
    labels, { k = 1 })
  local sparse = tf.metrics.sparse_top_k_categorical_accuracy(graph, logits,
    labels, { k = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { categorical, sparse })
  assert_true(math.abs(result[1]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 0.5) < 1e-6)
  session:close()
end)
