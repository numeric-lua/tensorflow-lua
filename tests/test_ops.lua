local tf = require("tensorflow")

test("runs typed unary, reduction, reshape, and argmax ops", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 3 }, "ox")
  local relu = tf.nn.relu(graph, x, "orelu")
  local mean = tf.reduce_mean(graph, relu, { 0 }, "omean")
  local shaped = tf.reshape(graph, relu, { 3, 1 }, "oshaped")
  local softmax = tf.nn.softmax(graph, x, "osoftmax")
  local argmax = tf.argmax(graph, x, 0, "oargmax")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { -2, 0, 2 } },
    { mean, shaped, softmax, argmax })
  assert_true(math.abs(result[1]:totable() - 2 / 3) < 1e-5)
  assert_eq(table.concat(result[2]:shape(), ","), "3,1")
  assert_eq(result[4]:totable(), 2)
  local probabilities = result[3]:totable()
  assert_true(probabilities[1] < probabilities[3])
  session:close()
end)

test("runs ArgMin and Relu6 graph ops", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 4 }, "ext_x")
  local clipped = tf.nn.relu6(graph, x, "ext_relu6")
  local minimum = tf.argmin(graph, x, 0, "ext_argmin", "float32", "int32")
  local maximum = tf.argmax(graph, x, 0, "ext_argmax", "float32", "int32")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { -3, 2, 9, 4 } },
    { clipped, minimum, maximum })
  assert_eq(result[1]:dtype(), "float32")
  assert_eq(table.concat(result[1]:totable(), ","), "0,2,6,4")
  assert_eq(result[2]:dtype(), "int32")
  assert_eq(result[2]:totable(), 0)
  assert_eq(result[3]:totable(), 2)
  assert_eq(graph:operation_info("ext_argmin").op_type, "ArgMin")
  assert_error(function()
    tf.argmin(graph, x, 0.5, "ext_bad_argmin")
  end, "integer axis")
  session:close()
end)

test("finds top-k values and in-top-k targets", function()
  local graph = tf.Graph.new()
  local logits = tf.placeholder(graph, "float32", { 4 }, "topk_x")
  local top = tf.top_k(graph, logits, 2, "topk")
  local values, indices = top[1], top[2]
  local predictions = tf.placeholder(graph, "float32", { 2, 4 }, "itk_p")
  local targets = tf.placeholder(graph, "int32", { 2 }, "itk_t")
  local hits = tf.in_top_k(graph, predictions, targets, 2, "itk")
  local session = tf.Session.new(graph)
  local result = session:run({
    [logits] = { 0.1, 0.5, 0.3, 0.2 },
    [predictions] = {
      { 0.1, 0.5, 0.3, 0.2 },
      { 0.9, 0.1, 0.0, 0.0 },
    },
    [targets] = { 1, 3 },
  }, { values, indices, hits })
  assert_eq(result[1]:totable()[1], 0.5)
  assert_true(math.abs(result[1]:totable()[2] - 0.3) < 1e-6)
  assert_eq(result[2]:dtype(), "int32")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2")
  assert_eq(result[3]:dtype(), "bool")
  assert_eq(tostring(result[3]:totable()[1]), "true")
  assert_eq(tostring(result[3]:totable()[2]), "false")
  assert_error(function() tf.top_k(graph, logits, 0, "topk_bad") end,
    "positive")
  session:close()
end)

test("sorts values and indices", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 4 }, "sort_x")
  local ascending = tf.sort(graph, input, 4, "sort_asc")
  local ascending_indices = tf.argsort(graph, input, 4, "argsort_asc")
  local descending = tf.sort(graph, input, 4, "sort_desc", nil, true)
  local descending_indices = tf.argsort(graph, input, 4, "argsort_desc", nil,
    true)
  local session = tf.Session.new(graph)
  local result = session:run({ [input] = { 3, 1, 4, 2 } }, { ascending,
    ascending_indices, descending, descending_indices })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,3,4")
  assert_eq(table.concat(result[2]:totable(), ","), "1,3,0,2")
  assert_eq(table.concat(result[3]:totable(), ","), "4,3,2,1")
  assert_eq(table.concat(result[4]:totable(), ","), "2,0,3,1")
  assert_error(function() tf.sort(graph, input, 0, "sort_bad") end,
    "positive")
  session:close()
end)

test("batches matrix multiplication and log-softmax", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "float32", { 2, 2, 3 }, "bmm_a")
  local b = tf.placeholder(graph, "float32", { 2, 3, 2 }, "bmm_b")
  local product = tf.batch_matmul(graph, a, b, "bmm")
  local transposed_a = tf.placeholder(graph, "float32", { 3, 2 }, "bmm_ta")
  local transposed = tf.placeholder(graph, "float32", { 3, 2 }, "bmm_tb")
  local adjoint = tf.batch_matmul(graph, transposed_a, transposed, "bmm_adj",
    nil, { adj_x = true })
  local logits = tf.placeholder(graph, "float32", { 3 }, "log_softmax_x")
  local log_softmax = tf.nn.log_softmax(graph, logits, "log_softmax")
  local logits64 = tf.placeholder(graph, "float64", { 3 }, "log_softmax_x64")
  local log_softmax64 = tf.nn.log_softmax(graph, logits64, "log_softmax64",
    "float64")
  local session = tf.Session.new(graph)
  local result = session:run({
    [a] = { { { 1, 2, 3 }, { 4, 5, 6 } }, { { 1, 0, 0 }, { 0, 1, 0 } } },
    [b] = { { { 1, 0 }, { 0, 1 }, { 1, 1 } }, { { 1, 2 }, { 3, 4 }, { 5, 6 } } },
    [transposed_a] = { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    [transposed] = { { 1, 0 }, { 0, 1 }, { 1, 1 } },
    [logits] = { 0, 1, 2 },
    [logits64] = { 0, 1, 2 },
  }, { product, adjoint, log_softmax, log_softmax64 })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,2")
  assert_eq(result[1]:totable()[1][1][1], 4)
  assert_eq(result[1]:totable()[1][2][2], 11)
  assert_eq(result[1]:totable()[2][1][2], 2)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(result[2]:totable()[1][1], 6)
  assert_eq(result[2]:totable()[2][2], 10)
  assert_eq(graph:attribute("bmm", "adj_x"), false)
  assert_eq(graph:attribute("bmm_adj", "adj_x"), true)
  local log_values = result[3]:totable()
  assert_true(math.abs(log_values[2] - log_values[1] - 1) < 1e-6)
  assert_true(math.abs(math.exp(log_values[1]) + math.exp(log_values[2]) +
    math.exp(log_values[3]) - 1) < 1e-6)
  assert_eq(result[4]:dtype(), "float64")
  assert_true(math.abs(result[4]:totable()[2] - log_values[2]) < 1e-6)
  assert_error(function()
    tf.batch_matmul(graph, a, b, "bmm_bad_adj", nil, { adj_x = "yes" })
  end, "boolean")
  session:close()
end)

test("evaluates einsum equations", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "float32", { 2, 3 }, "einsum_a")
  local b = tf.placeholder(graph, "float32", { 3, 2 }, "einsum_b")
  local product = tf.einsum(graph, "ij,jk->ik", { a, b }, "einsum")
  local session = tf.Session.new(graph)
  local result = session:run({
    [a] = { { 1, 2, 3 }, { 4, 5, 6 } },
    [b] = { { 1, 2 }, { 3, 4 }, { 5, 6 } },
  }, { product })[1]:totable()
  assert_eq(result[1][1], 22)
  assert_eq(result[1][2], 28)
  assert_eq(result[2][1], 49)
  assert_eq(result[2][2], 64)
  assert_error(function()
    tf.einsum(graph, "", { a }, "einsum_bad")
  end, "equation")
  session:close()
end)

test("fills tensors and builds numeric sequences", function()
  local graph = tf.Graph.new()
  local filled = tf.fill(graph, { 2, 3 }, 7, "fill_value")
  local scalar = tf.fill(graph, {}, 3, "fill_scalar")
  local sequence = tf.range(graph, 1, 6, 2, "range_value", "int32")
  local spaced = tf.linspace(graph, 0, 1, 5, "linspace_value")
  local session = tf.Session.new(graph)
  local result = session:run({}, { filled, scalar, sequence, spaced })
  assert_eq(table.concat(result[1]:shape(), ","), "2,3")
  assert_eq(result[1]:totable()[2][3], 7)
  assert_eq(#result[2]:shape(), 0)
  assert_eq(result[2]:totable(), 3)
  assert_eq(result[3]:dtype(), "int32")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3,5")
  assert_eq(result[4]:dtype(), "float32")
  assert_eq(table.concat(result[4]:totable(), ","), "0,0.25,0.5,0.75,1")
  assert_error(function() tf.fill(graph, "dims", 1, "fill_bad_dims") end,
    "dims table")
  assert_error(function() tf.fill(graph, { -1 }, 1, "fill_negative") end,
    "non-negative")
  assert_error(function() tf.linspace(graph, 0, 1, 0, "linspace_zero") end,
    "positive")
  assert_error(function()
    tf.linspace(graph, 0, 1, 5, "linspace_int", "int32")
  end, "float32 or float64")
  session:close()
end)

test("builds zero and one tensors", function()
  local graph = tf.Graph.new()
  local zeros = tf.zeros(graph, { 2, 3 }, "zeros", "int32")
  local ones = tf.ones(graph, { 2, 2 }, "ones", "float64")
  local session = tf.Session.new(graph)
  local result = session:run({}, { zeros, ones })
  assert_eq(table.concat(result[1]:shape(), ","), "2,3")
  assert_eq(result[1]:dtype(), "int32")
  assert_eq(table.concat(result[1]:totable()[1], ","), "0,0,0")
  assert_eq(result[2]:dtype(), "float64")
  assert_eq(table.concat(result[2]:totable()[2], ","), "1,1")
  session:close()
end)

test("generates random uniform and normal tensors", function()
  local graph = tf.Graph.new()
  local uniform = tf.random_uniform(graph, { 4 }, "rand_uniform", "float32", 7)
  local normal = tf.random_normal(graph, { 2, 2 }, "rand_normal")
  local session = tf.Session.new(graph)
  local result = session:run({}, { uniform, normal })
  assert_eq(table.concat(result[1]:shape(), ","), "4")
  for _, value in ipairs(result[1]:totable()) do
    assert_true(value >= 0 and value < 1, tostring(value))
  end
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  for _, row in ipairs(result[2]:totable()) do
    for _, value in ipairs(row) do
      assert_true(value == value, tostring(value))
    end
  end
  assert_error(function()
    tf.random_uniform(graph, {}, "rand_bad")
  end, "non-empty")
  assert_error(function()
    tf.random_normal(graph, { 2 }, "rand_bad_seed", "float32", 1.5)
  end, "integer")
  session:close()
end)

test("shuffles tensors without changing their elements", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "int32", { 4 }, "shuffle_x")
  local shuffled = tf.random_shuffle(graph, input, "shuffle", 3)
  local session = tf.Session.new(graph)
  local values = session:run({ [input] = { 1, 2, 3, 4 } },
    { shuffled })[1]:totable()
  assert_eq(#values, 4)
  local seen, total = {}, 0
  for _, value in ipairs(values) do
    seen[value] = true
    total = total + value
  end
  assert_eq(total, 10)
  for value = 1, 4 do assert_true(seen[value], tostring(value)) end
  assert_error(function()
    tf.random_shuffle(graph, input, "shuffle_bad", 1.5)
  end, "integer")
  session:close()
end)

test("samples Poisson and gamma distributions", function()
  local graph = tf.Graph.new()
  local poisson = tf.random_poisson(graph, { 3 }, 2.0, "poisson", "int32", 11)
  local gamma = tf.random_gamma(graph, { 2, 2 }, 2.0, "gamma", "float32", 11)
  local session = tf.Session.new(graph)
  local result = session:run({}, { poisson, gamma })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_eq(result[1]:dtype(), "int32")
  for _, value in ipairs(result[1]:totable()) do
    assert_true(value >= 0 and value % 1 == 0, tostring(value))
  end
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(result[2]:dtype(), "float32")
  for _, row in ipairs(result[2]:totable()) do
    for _, value in ipairs(row) do
      assert_true(value > 0, tostring(value))
    end
  end
  assert_error(function()
    tf.random_poisson(graph, {}, 1.0, "poisson_bad")
  end, "non-empty")
  assert_error(function()
    tf.random_gamma(graph, { 2 }, 1.0, "gamma_bad", "float32", 1.5)
  end, "integer")
  session:close()
end)

test("computes cumulative sums and products", function()
  local graph = tf.Graph.new()
  local value = tf.placeholder(graph, "int32", { 3 }, "cum_x")
  local sums = tf.cumsum(graph, value, 0, "cumsum")
  local products = tf.cumprod(graph, value, 0, "cumprod")
  local session = tf.Session.new(graph)
  local result = session:run({ [value] = { 1, 2, 3 } }, { sums, products })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3,6")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2,6")
  assert_eq(result[1]:dtype(), "int32")
  assert_error(function()
    tf.cumsum(graph, value, 0.5, "cum_bad")
  end, "integer axis")
  session:close()
end)

test("reduces variance and standard deviation", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 3 }, "var_x")
  local variance = tf.reduce_variance(graph, matrix, { 1 }, "var")
  local stddev = tf.reduce_stddev(graph, matrix, { 1 }, "std", nil, true)
  local global = tf.reduce_variance(graph, matrix, { 0, 1 }, "var_global")
  local matrix64 = tf.placeholder(graph, "float64", { 2 }, "var_x64")
  local variance64 = tf.reduce_variance(graph, matrix64, { 0 }, "var64")
  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 1, 2, 3 }, { 2, 4, 6 } },
    [matrix64] = { 1, 3 },
  }, { variance, stddev, global, variance64 })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_true(math.abs(result[1]:totable()[1] - 2 / 3) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 8 / 3) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "2,1")
  assert_true(math.abs(result[2]:totable()[1][1] - math.sqrt(2 / 3)) < 1e-6)
  assert_true(math.abs(result[2]:totable()[2][1] - math.sqrt(8 / 3)) < 1e-6)
  assert_true(math.abs(result[3]:totable() - 8 / 3) < 1e-6)
  assert_eq(result[4]:dtype(), "float64")
  assert_eq(result[4]:totable(), 1)
  assert_error(function() tf.reduce_variance(graph, matrix, 1, "var_bad") end,
    "axes")
  assert_error(function()
    tf.reduce_stddev(graph, matrix, { 0.5 }, "std_bad")
  end, "integers")
  session:close()
end)

test("computes L1 and L2 tensor norms", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 3 }, "norm_x")
  local l2 = tf.norm(graph, matrix, { 1 }, "l2", "norm_l2")
  local l1 = tf.norm(graph, matrix, { 1 }, "l1", "norm_l1")
  local global = tf.norm(graph, matrix, { 0, 1 }, nil, "norm_global")
  local session = tf.Session.new(graph)
  local result = session:run({ [matrix] = { { 1, 2, 3 }, { 4, 5, 6 } } },
    { l2, l1, global })
  assert_true(math.abs(result[1]:totable()[1] - math.sqrt(14)) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - math.sqrt(77)) < 1e-6)
  assert_eq(table.concat(result[2]:totable(), ","), "6,15")
  assert_true(math.abs(result[3]:totable() - math.sqrt(91)) < 1e-6)
  session:close()
end)

test("normalizes rows by their L2 norm", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "l2n_x")
  local normalized = tf.l2_normalize(graph, matrix, 1, "l2n")
  local session = tf.Session.new(graph)
  local result = session:run({ [matrix] = { { 3, 4 }, { 0, 0 } } },
    { normalized })[1]:totable()
  assert_true(math.abs(result[1][1] - 0.6) < 1e-5)
  assert_true(math.abs(result[1][2] - 0.8) < 1e-5)
  assert_eq(table.concat(result[2], ","), "0,0")
  assert_error(function()
    tf.l2_normalize(graph, matrix, { 0.5 }, "l2n_bad")
  end, "integers")
  session:close()
end)

test("adds tensor lists and computes stable log-sum-exp", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "float32", { 2 }, "lse_a")
  local b = tf.placeholder(graph, "float32", { 2 }, "lse_b")
  local summed = tf.add_n(graph, { a, b }, "lse_add")
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "lse_matrix")
  local lse = tf.reduce_logsumexp(graph, matrix, { 1 }, "lse")
  local kept = tf.reduce_logsumexp(graph, matrix, { 1 }, "lse_kept", nil, true)
  local matrix64 = tf.placeholder(graph, "float64", { 2, 2 }, "lse_matrix64")
  local lse64 = tf.reduce_logsumexp(graph, matrix64, { 1 }, "lse64")
  local session = tf.Session.new(graph)
  local result = session:run({
    [a] = { 1, 2 },
    [b] = { 3, 4 },
    [matrix] = { { 0, 1 }, { 1000, 1000 } },
    [matrix64] = { { 0, 1 }, { 1000, 1000 } },
  }, { summed, lse, kept, lse64 })
  assert_eq(table.concat(result[1]:totable(), ","), "4,6")
  assert_true(math.abs(result[2]:totable()[1] - math.log(1 + math.exp(1))) <
    1e-5)
  assert_true(math.abs(result[2]:totable()[2] - (1000 + math.log(2))) < 1e-4)
  assert_eq(table.concat(result[3]:shape(), ","), "2,1")
  assert_eq(result[4]:dtype(), "float64")
  assert_true(math.abs(result[4]:totable()[2] - (1000 + math.log(2))) < 1e-10)
  assert_error(function() tf.add_n(graph, {}, "lse_empty") end,
    "non-empty")
  assert_error(function()
    tf.reduce_logsumexp(graph, matrix, { 0.5 }, "lse_bad_axis")
  end, "integers")
  session:close()
end)

test("typed ops reject invalid shapes", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", nil, "bx")
  assert_error(function() tf.reshape(graph, x, nil, "bad") end, "shape")
end)

test("builds one-hot tensors", function()
  local graph = tf.Graph.new()
  local indices = tf.placeholder(graph, "int32", { 2 }, "oh_indices")
  local encoded = tf.one_hot(graph, indices, 3, { name = "oh" })
  local session = tf.Session.new(graph)
  local values = session:run({ [indices] = { 0, 2 } },
    { encoded })[1]:totable()
  assert_eq(values[1][1], 1)
  assert_eq(values[1][2], 0)
  assert_eq(values[2][3], 1)
  session:close()
end)

test("counts values into weighted bins", function()
  local graph = tf.Graph.new()
  local values = tf.placeholder(graph, "int32", { 4 }, "bc_values")
  local weights = tf.placeholder(graph, "int32", { 4 }, "bc_weights")
  local bins = tf.bincount(graph, values, 5, weights, "bc")
  local session = tf.Session.new(graph)
  local result = session:run({
    [values] = { 0, 1, 1, 3 },
    [weights] = { 1, 2, 3, 4 },
  }, { bins })[1]
  assert_eq(result:dtype(), "int32")
  assert_eq(table.concat(result:totable(), ","), "1,5,0,4,0")
  assert_error(function()
    tf.bincount(graph, values, 0, weights, "bc_bad")
  end, "positive")
  session:close()
end)

test("extracts complex parts and applies FFTs", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "complex64", { 2 }, "fft_x")
  local real = tf.real(graph, input, "fft_real")
  local imag = tf.imag(graph, input, "fft_imag")
  local transformed = tf.fft(graph, input, "fft")
  local restored = tf.ifft(graph, transformed, "ifft")
  local session = tf.Session.new(graph)
  local values = tf.tensor({ tf.complex(1, 0), tf.complex(0, 0) })
  local result = session:run({ [input] = values }, { real, imag, transformed,
    restored })
  assert_eq(table.concat(result[1]:totable(), ","), "1,0")
  assert_eq(table.concat(result[2]:totable(), ","), "0,0")
  local fft_values = result[3]:totable()
  assert_true(math.abs(fft_values[1].real - 1) < 1e-5)
  assert_true(math.abs(fft_values[2].real - 1) < 1e-5)
  local restored_values = result[4]:totable()
  assert_true(math.abs(restored_values[1].real - 1) < 1e-5)
  assert_true(math.abs(restored_values[2].real) < 1e-5)
  assert_error(function()
    tf.fft(graph, tf.constant(graph, { 1, 2 }, "fft_bad", "float32"), "fft_bad")
  end, "complex")
  session:close()
end)

test("applies multidimensional and real FFTs", function()
  local graph = tf.Graph.new()
  local complex2 = tf.placeholder(graph, "complex64", { 2, 2 }, "fft2_x")
  local fft2 = tf.fft2d(graph, complex2, "fft2")
  local ifft2 = tf.ifft2d(graph, fft2, "ifft2")
  local complex3 = tf.placeholder(graph, "complex64", { 2, 2, 2 }, "fft3_x")
  local fft3 = tf.fft3d(graph, complex3, "fft3")
  local ifft3 = tf.ifft3d(graph, fft3, "ifft3")
  local real = tf.placeholder(graph, "float32", { 4 }, "rfft_x")
  local rfft = tf.rfft(graph, real, { 4 }, "rfft")
  local irfft = tf.irfft(graph, rfft, { 4 }, "irfft")
  local session = tf.Session.new(graph)
  local c2 = tf.tensor({
    { tf.complex(1, 0), tf.complex(0, 0) },
    { tf.complex(0, 0), tf.complex(0, 0) },
  })
  local c3 = tf.tensor({
    { { tf.complex(1, 0), tf.complex(0, 0) },
      { tf.complex(0, 0), tf.complex(0, 0) } },
    { { tf.complex(0, 0), tf.complex(0, 0) },
      { tf.complex(0, 0), tf.complex(0, 0) } },
  })
  local result = session:run({
    [complex2] = c2,
    [complex3] = c3,
    [real] = { 1, 2, 3, 4 },
  }, { fft2, ifft2, fft3, ifft3, rfft, irfft })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2,2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2,2")
  assert_true(math.abs(result[2]:totable()[1][1].real - 1) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1][1][1].real - 1) < 1e-5)
  assert_eq(table.concat(result[5]:shape(), ","), "3")
  assert_eq(table.concat(result[6]:shape(), ","), "4")
  local restored = result[6]:totable()
  for i, value in ipairs({ 1, 2, 3, 4 }) do
    assert_true(math.abs(restored[i] - value) < 1e-5, tostring(restored[i]))
  end
  assert_error(function()
    tf.rfft(graph, real, { 0 }, "rfft_bad")
  end, "positive")
  session:close()
end)

test("encodes and decodes base64 strings", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "string", { 2 }, "b64_x")
  local encoded = tf.encode_base64(graph, input, "b64_encode")
  local decoded = tf.decode_base64(graph, encoded, "b64_decode")
  local session = tf.Session.new(graph)
  local result = session:run({ [input] = { "hello", "world" } },
    { encoded, decoded })
  assert_eq(result[1]:totable()[1], "aGVsbG8=")
  assert_eq(result[1]:totable()[2], "d29ybGQ=")
  assert_eq(table.concat(result[2]:totable(), ","), "hello,world")
  session:close()
end)

test("measures, slices, and parses strings", function()
  local graph = tf.Graph.new()
  local text = tf.placeholder(graph, "string", { 2 }, "str_x")
  local lengths = tf.string_length(graph, text, "str_len")
  local slice = tf.substr(graph, text, 1, 2, "str_sub")
  local numbers = tf.placeholder(graph, "string", { 2 }, "str_numbers")
  local parsed = tf.string_to_number(graph, numbers, "str_number")
  local lower = tf.string_lower(graph, text, "str_lower")
  local upper = tf.string_upper(graph, text, "str_upper")
  local replaced = tf.regex_replace(graph, text, "l", "L", true, "str_replace")
  local joined = tf.string_join(graph, { text, text }, "-", "str_join")
  local ints = tf.placeholder(graph, "int32", { 2 }, "str_ints")
  local formatted = tf.as_string(graph, ints, "str_as")
  local spaced = tf.placeholder(graph, "string", { 2 }, "str_spaced")
  local stripped = tf.string_strip(graph, spaced, "str_strip")
  local hash_values = tf.placeholder(graph, "string", { 3 }, "str_hashes")
  local buckets = tf.string_to_hash_bucket_fast(graph, hash_values, 10,
    "str_bucket")
  local split_values = tf.placeholder(graph, "string", { 2 }, "str_splits")
  local split = tf.string_split(graph, split_values, "-", true, "str_split")
  local strong = tf.string_to_hash_bucket_strong(graph, hash_values, 10,
    { 1, 2 }, "str_strong")
  local format = tf.string_format(graph, "%d + %d", {
    tf.constant(graph, 3, "str_format_a", "int32"),
    tf.constant(graph, 4, "str_format_b", "int32"),
  }, "str_format")
  local matched = tf.regex_full_match(graph, text, "a.*", "str_match")
  local session = tf.Session.new(graph)
  local result = session:run({
    [text] = { "abc", "hello" },
    [numbers] = { "1.5", "2" },
    [ints] = { 1, 2 },
    [spaced] = { "  a  ", " b " },
    [hash_values] = { "a", "b", "a" },
    [split_values] = { "a-b", "c" },
  }, { lengths, slice, parsed, lower, upper, replaced, joined, formatted,
    stripped, buckets, split[1], split[2], split[3], strong, format, matched })
  assert_eq(table.concat(result[1]:totable(), ","), "3,5")
  assert_eq(result[2]:totable()[1], "bc")
  assert_eq(result[2]:totable()[2], "el")
  assert_true(math.abs(result[3]:totable()[1] - 1.5) < 1e-6)
  assert_true(math.abs(result[3]:totable()[2] - 2) < 1e-6)
  assert_eq(result[4]:totable()[2], "hello")
  assert_eq(result[5]:totable()[2], "HELLO")
  assert_eq(result[6]:totable()[2], "heLLo")
  assert_eq(result[7]:totable()[2], "hello-hello")
  assert_eq(table.concat(result[8]:totable(), ","), "1,2")
  assert_eq(result[9]:totable()[1], "a")
  assert_eq(result[9]:totable()[2], "b")
  local hashes = result[10]:totable()
  assert_eq(hashes[1], hashes[3])
  assert_true(hashes[1] >= 0 and hashes[1] < 10, tostring(hashes[1]))
  assert_true(hashes[2] >= 0 and hashes[2] < 10, tostring(hashes[2]))
  assert_eq(table.concat(result[11]:shape(), ","), "3,2")
  assert_eq(table.concat(result[12]:totable(), ","), "a,b,c")
  assert_eq(table.concat(result[13]:totable(), ","), "2,2")
  local strong_values = result[14]:totable()
  assert_eq(strong_values[1], strong_values[3])
  assert_true(strong_values[1] >= 0 and strong_values[1] < 10,
    tostring(strong_values[1]))
  assert_eq(result[15]:totable(), "3 + 4")
  assert_eq(tostring(result[16]:totable()[1]), "true")
  assert_eq(tostring(result[16]:totable()[2]), "false")
  assert_error(function()
    tf.regex_full_match(graph, text, 1, "str_match_bad")
  end, "pattern")
  assert_error(function()
    tf.string_length(graph, tf.constant(graph, 1, "str_bad"), "str_bad")
  end, "string input")
  assert_error(function()
    tf.substr(graph, text, 0.5, 1, "str_sub_bad")
  end, "integer")
  assert_error(function()
    tf.regex_replace(graph, text, 1, "x", true, "str_replace_bad")
  end, "strings")
  assert_error(function()
    tf.string_join(graph, {}, "-", "str_join_bad")
  end, "non-empty")
  assert_error(function()
    tf.as_string(graph, ints, "str_as_bad", { precision = 0.5 })
  end, "integer")
  assert_error(function()
    tf.string_strip(graph, ints, "str_strip_bad")
  end, "string input")
  assert_error(function()
    tf.string_to_hash_bucket_fast(graph, hash_values, 0, "str_bucket_bad")
  end, "positive")
  assert_error(function()
    tf.string_split(graph, split_values, 1, true, "str_split_bad")
  end, "separator")
  assert_error(function()
    tf.string_to_hash_bucket_strong(graph, hash_values, 10, { 1 },
      "str_strong_bad")
  end, "two integers")
  session:close()
end)

test("computes vector cross products", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "float32", { 3 }, "cross_a")
  local b = tf.placeholder(graph, "float32", { 3 }, "cross_b")
  local product = tf.cross(graph, a, b, "cross")
  local session = tf.Session.new(graph)
  local result = session:run({
    [a] = { 1, 0, 0 },
    [b] = { 0, 1, 0 },
  }, { product })[1]
  assert_eq(table.concat(result:totable(), ","), "0,0,1")
  session:close()
end)

test("casts and concatenates graph outputs", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "int32", { 2 }, "ca")
  local b = tf.placeholder(graph, "int32", { 2 }, "cb")
  local cast = tf.cast(graph, a, "int32", "float32", "ccast")
  local joined = tf.concat(graph, { a, b }, 0, "cconcat", "int32")
  local session = tf.Session.new(graph)
  local result = session:run({ [a] = { 1, 2 }, [b] = { 3, 4 } },
    { cast, joined })
  assert_eq(result[1]:dtype(), "float32")
  assert_eq(result[1]:totable()[2], 2)
  assert_eq(table.concat(result[2]:shape(), ","), "4")
  assert_eq(result[2]:totable()[4], 4)
  session:close()
end)

test("reduces sums, maxima, and minima", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 3 }, "red_x")
  local sum = tf.reduce_sum(graph, x, { 0 }, "red_sum")
  local maximum = tf.reduce_max(graph, x, { 0 }, "red_max")
  local minimum = tf.reduce_min(graph, x, { 0 }, "red_min")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { 1, 2, 3 } }, { sum, maximum, minimum })
  assert_eq(result[1]:totable(), 6)
  assert_eq(result[2]:totable(), 3)
  assert_eq(result[3]:totable(), 1)
  session:close()
end)

test("runs leaky ReLU and ELU", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 2 }, "act_x")
  local leaky = tf.nn.leaky_relu(graph, x, "act_leaky", "float32", 0.1)
  local elu = tf.nn.elu(graph, x, "act_elu")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { -2, 3 } }, { leaky, elu })
  assert_true(math.abs(result[1]:totable()[1] + 0.2) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - (math.exp(-2) - 1)) < 1e-5)
  session:close()
end)

test("runs Softsign and SELU activations", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 3 }, "ss_x")
  local softsign = tf.nn.softsign(graph, x, "ss_softsign")
  local selu = tf.nn.selu(graph, x, "ss_selu")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { -1, 0, 2 } }, { softsign, selu })
  local soft = result[1]:totable()
  assert_true(math.abs(soft[1] + 0.5) < 1e-6)
  assert_eq(soft[2], 0)
  assert_true(math.abs(soft[3] - 2 / 3) < 1e-6)
  local scale = 1.0507009873554805
  local alpha = 1.6732632423543772
  local activated = result[2]:totable()
  assert_true(math.abs(activated[1] - scale * alpha * (math.exp(-1) - 1)) <
    1e-5)
  assert_eq(activated[2], 0)
  assert_true(math.abs(activated[3] - scale * 2) < 1e-5)
  session:close()
end)

test("runs rounding, sign, reciprocal, and rsqrt ops", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 3 }, "math_x")
  local floor = tf.floor(graph, x, "math_floor")
  local ceil = tf.ceil(graph, x, "math_ceil")
  local round = tf.round(graph, x, "math_round")
  local sign = tf.sign(graph, x, "math_sign")
  local positive = tf.placeholder(graph, "float32", { 2 }, "math_positive")
  local reciprocal = tf.reciprocal(graph, positive, "math_reciprocal")
  local rsqrt = tf.rsqrt(graph, positive, "math_rsqrt")
  local float64 = tf.placeholder(graph, "float64", { 2 }, "math_float64")
  local rounded64 = tf.round(graph, float64, "math_round64")
  local session = tf.Session.new(graph)
  local result = session:run({
    [x] = { -1.4, 0.6, 2.7 },
    [positive] = { 4, 9 },
    [float64] = { 1.2, 2.8 },
  }, { floor, ceil, round, sign, reciprocal, rsqrt, rounded64 })
  assert_eq(table.concat(result[1]:totable(), ","), "-2,0,2")
  assert_eq(table.concat(result[2]:totable(), ","), "-1,1,3")
  assert_eq(table.concat(result[3]:totable(), ","), "-1,1,3")
  assert_eq(table.concat(result[4]:totable(), ","), "-1,1,1")
  assert_eq(result[5]:totable()[1], 0.25)
  assert_true(math.abs(result[5]:totable()[2] - 1 / 9) < 1e-6)
  assert_true(math.abs(result[6]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[6]:totable()[2] - 1 / 3) < 1e-6)
  assert_eq(result[7]:dtype(), "float64")
  assert_eq(table.concat(result[7]:totable(), ","), "1,3")
  session:close()
end)

test("runs error functions and predicates", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 5 }, "pred_x")
  local erf = tf.erf(graph, x, "pred_erf")
  local erfc = tf.erfc(graph, x, "pred_erfc")
  local is_nan = tf.is_nan(graph, x, "pred_nan")
  local is_inf = tf.is_inf(graph, x, "pred_inf")
  local is_finite = tf.is_finite(graph, x, "pred_finite")
  local nan, inf = 0 / 0, math.huge
  assert_true(nan ~= nan)
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { 0, 1, nan, inf, -inf } },
    { erf, erfc, is_nan, is_inf, is_finite })
  assert_eq(result[1]:totable()[1], 0)
  assert_true(math.abs(result[1]:totable()[2] - 0.8427008) < 1e-5)
  assert_eq(result[2]:totable()[1], 1)
  assert_true(math.abs(result[2]:totable()[2] - 0.1572992) < 1e-5)
  local function bits(values)
    local text = {}
    for i, value in ipairs(values) do text[i] = tostring(value) end
    return table.concat(text, ",")
  end
  assert_eq(result[3]:dtype(), "bool")
  assert_eq(bits(result[3]:totable()), "false,false,true,false,false")
  assert_eq(bits(result[4]:totable()), "false,false,false,true,true")
  assert_eq(bits(result[5]:totable()), "true,true,false,false,false")
  session:close()
end)

test("computes gamma-related special functions", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 2 }, "gamma_x")
  local lgamma = tf.lgamma(graph, x, "gamma_lgamma")
  local digamma = tf.digamma(graph, x, "gamma_digamma")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { 5, 1 } }, { lgamma, digamma })
  assert_true(math.abs(result[1]:totable()[1] - math.log(24)) < 1e-5)
  assert_true(math.abs(result[2]:totable()[2] + 0.5772156649) < 1e-5)
  session:close()
end)

test("resizes image tensors", function()
  local graph = tf.Graph.new()
  local images = tf.placeholder(graph, "float32", { 1, 2, 2, 1 }, "img_x")
  local bilinear = tf.image.resize_bilinear(graph, images, { 4, 4 },
    "resize_bilinear")
  local nearest = tf.image.resize_nearest_neighbor(graph, images, { 4, 4 },
    "resize_nearest")
  local bicubic = tf.image.resize_bicubic(graph, images, { 4, 4 },
    "resize_bicubic")
  local area = tf.image.resize_area(graph, images, { 4, 4 }, "resize_area")
  local session = tf.Session.new(graph)
  local result = session:run({
    [images] = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
  }, { bilinear, nearest, bicubic, area })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,4,4,1")
  assert_true(math.abs(result[1]:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(result[1]:totable()[1][4][4][1] - 4) < 1e-5)
  assert_eq(result[2]:totable()[1][1][1][1], 1)
  assert_eq(result[2]:totable()[1][4][4][1], 4)
  assert_true(math.abs(result[3]:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1][4][4][1] - 4) < 0.5)
  assert_true(math.abs(result[4]:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1][4][4][1] - 4) < 1e-5)
  assert_error(function()
    tf.image.resize_bilinear(graph, images, { 0, 4 }, "resize_bad")
  end, "positive")
  session:close()
end)

test("crops and resizes image boxes", function()
  local graph = tf.Graph.new()
  local images = tf.placeholder(graph, "float32", { 1, 2, 2, 1 }, "crop_img")
  local boxes = tf.constant(graph, { { 0, 0, 1, 1 } }, "crop_boxes",
    "float32")
  local box_ind = tf.constant(graph, { 0 }, "crop_ind", "int32")
  local crops = tf.image.crop_and_resize(graph, images, boxes, box_ind,
    { 2, 2 }, "crop")
  local session = tf.Session.new(graph)
  local result = session:run({
    [images] = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
  }, { crops })[1]
  assert_eq(table.concat(result:shape(), ","), "1,2,2,1")
  assert_true(math.abs(result:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(result:totable()[1][2][2][1] - 4) < 1e-5)
  assert_error(function()
    tf.image.crop_and_resize(graph, images, boxes, box_ind, { 2, 2 },
      "crop_bad", nil, { method = "cubic" })
  end, "method")
  session:close()
end)

test("crops and pads images to bounding boxes", function()
  local graph = tf.Graph.new()
  local grid = tf.placeholder(graph, "float32", { 1, 4, 4, 1 }, "cc_x")
  local centered = tf.image.central_crop(graph, grid, 0.5, "cc")
  local small = tf.placeholder(graph, "float32", { 1, 2, 2, 1 }, "pb_x")
  local padded = tf.image.pad_to_bounding_box(graph, small, 1, 1, 3, 3, "pb")
  local session = tf.Session.new(graph)
  local result = session:run({
    [grid] = { {
      { { 1 }, { 2 }, { 3 }, { 4 } },
      { { 5 }, { 6 }, { 7 }, { 8 } },
      { { 9 }, { 10 }, { 11 }, { 12 } },
      { { 13 }, { 14 }, { 15 }, { 16 } },
    } },
    [small] = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
  }, { centered, padded })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  local crop = result[1]:totable()[1]
  assert_eq(crop[1][1][1], 6)
  assert_eq(crop[1][2][1], 7)
  assert_eq(crop[2][1][1], 10)
  assert_eq(crop[2][2][1], 11)
  assert_eq(table.concat(result[2]:shape(), ","), "1,3,3,1")
  local pad = result[2]:totable()[1]
  assert_eq(pad[1][1][1], 0)
  assert_eq(pad[2][2][1], 1)
  assert_eq(pad[3][3][1], 4)
  assert_error(function()
    tf.image.central_crop(graph, grid, 0, "cc_bad")
  end, "greater than 0")
  assert_error(function()
    tf.image.pad_to_bounding_box(graph, small, 1, 1, 2, 2, "pb_bad")
  end, "smaller")
  session:close()
end)

test("flips image tensors", function()
  local graph = tf.Graph.new()
  local images = tf.placeholder(graph, "float32", { 1, 2, 3, 1 }, "flip_x")
  local horizontal = tf.image.flip_left_right(graph, images, "flip_lr")
  local vertical = tf.image.flip_up_down(graph, images, "flip_ud")
  local session = tf.Session.new(graph)
  local result = session:run({
    [images] = { { { { 1 }, { 2 }, { 3 } }, { { 4 }, { 5 }, { 6 } } } },
  }, { horizontal, vertical })
  local left_right = result[1]:totable()[1]
  assert_eq(left_right[1][1][1], 3)
  assert_eq(left_right[1][3][1], 1)
  assert_eq(left_right[2][1][1], 6)
  local up_down = result[2]:totable()[1]
  assert_eq(up_down[1][1][1], 4)
  assert_eq(up_down[2][1][1], 1)
  session:close()
end)

test("transposes image height and width", function()
  local graph = tf.Graph.new()
  local images = tf.placeholder(graph, "float32", { 1, 2, 3, 1 }, "ti_x")
  local transposed = tf.image.transpose_image(graph, images, "ti")
  local session = tf.Session.new(graph)
  local result = session:run({
    [images] = { { { { 1 }, { 2 }, { 3 } }, { { 4 }, { 5 }, { 6 } } } },
  }, { transposed })[1]
  assert_eq(table.concat(result:shape(), ","), "1,3,2,1")
  assert_eq(result:totable()[1][1][1][1], 1)
  assert_eq(result:totable()[1][1][2][1], 4)
  assert_eq(result:totable()[1][3][1][1], 3)
  session:close()
end)

test("adjusts image saturation, hue, and contrast", function()
  local graph = tf.Graph.new()
  local images = tf.placeholder(graph, "float32", { 1, 1, 1, 3 }, "adj_x")
  local gray = tf.image.adjust_saturation(graph, images, 0, "sat_gray")
  local saturated = tf.image.adjust_saturation(graph, images, 1, "sat_one")
  local same_hue = tf.image.adjust_hue(graph, images, 0, "hue_zero")
  local shifted_hue = tf.image.adjust_hue(graph, images, 0.5, "hue_half")
  local contrast = tf.image.adjust_contrast(graph, images, 1, "contrast")
  local session = tf.Session.new(graph)
  local result = session:run({ [images] = { { { { 0.5, 0.2, 0.1 } } } } },
    { gray, saturated, same_hue, shifted_hue, contrast })
  local gray_values = result[1]:totable()[1][1][1]
  assert_true(math.abs(gray_values[1] - gray_values[2]) < 1e-5)
  assert_true(math.abs(gray_values[2] - gray_values[3]) < 1e-5)
  local saturated_values = result[2]:totable()[1][1][1]
  assert_true(math.abs(saturated_values[1] - 0.5) < 1e-5)
  assert_true(math.abs(saturated_values[2] - 0.2) < 1e-5)
  local same_values = result[3]:totable()[1][1][1]
  assert_true(math.abs(same_values[1] - 0.5) < 1e-5)
  local shifted_values = result[4]:totable()[1][1][1]
  assert_true(math.abs(shifted_values[1] - 0.5) > 1e-3,
    tostring(shifted_values[1]))
  local contrast_values = result[5]:totable()[1][1][1]
  assert_true(math.abs(contrast_values[1] - 0.5) < 1e-5)
  assert_true(math.abs(contrast_values[2] - 0.2) < 1e-5)
  assert_error(function()
    tf.image.adjust_saturation(graph, images, "high", "sat_bad")
  end, "number")
  assert_error(function()
    tf.image.adjust_contrast(graph, images, "high", "contrast_bad")
  end, "number")
  session:close()
end)

test("suppresses overlapping image boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, {
    { 0, 0, 1, 1 },
    { 0, 0, 1, 0.9 },
    { 0, 2, 1, 3 },
  }, "nms_boxes", "float32")
  local scores = tf.constant(graph, { 0.9, 0.8, 0.7 }, "nms_scores_in",
    "float32")
  local selected = tf.image.non_max_suppression(graph, boxes, scores, 2, 0.5,
    0, "nms")
  local scored = tf.image.non_max_suppression_with_scores(graph, boxes, scores,
    2, 0.5, 0, 0, "nms_scores")
  local overlaps = tf.constant(graph, {
    { 1, 0.9, 0 },
    { 0.9, 1, 0 },
    { 0, 0, 1 },
  }, "nms_overlaps_in", "float32")
  local overlap_selected = tf.image.non_max_suppression_overlaps(graph,
    overlaps, scores, 2, 0.5, 0, "nms_overlaps")
  local padded = tf.image.non_max_suppression_padded(graph, boxes, scores, 3,
    0.5, 0, "nms_padded")
  local session = tf.Session.new(graph)
  local result = session:run({}, { selected[1], selected[2], scored[1],
    scored[2], scored[3], overlap_selected, padded[1], padded[2] })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2")
  assert_eq(result[2]:totable(), 2)
  assert_eq(table.concat(result[3]:totable(), ","), "0,2")
  local selected_scores = result[4]:totable()
  assert_true(math.abs(selected_scores[1] - 0.9) < 1e-5)
  assert_true(math.abs(selected_scores[2] - 0.7) < 1e-5)
  assert_eq(result[5]:totable(), 2)
  assert_eq(table.concat(result[6]:totable(), ","), "0,2")
  assert_eq(table.concat(result[7]:shape(), ","), "3")
  assert_eq(result[8]:totable(), 2)
  assert_error(function()
    tf.image.non_max_suppression(graph, boxes, scores, 0, 0.5, 0, "nms_bad")
  end, "positive")
  session:close()
end)

test("suppresses boxes per class and batch", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, {
    { { { 0, 0, 1, 1 } }, { { 0, 2, 1, 3 } } },
  }, "cnms_boxes", "float32")
  local scores = tf.constant(graph, {
    { { 0.9 }, { 0.8 } },
  }, "cnms_scores", "float32")
  local outputs = tf.image.combined_non_max_suppression(graph, boxes, scores,
    1, 1, 0.5, 0, "cnms")
  local session = tf.Session.new(graph)
  local result = session:run({}, { outputs[1], outputs[2], outputs[3],
    outputs[4] })
  assert_eq(result[4]:totable()[1], 1)
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,4")
  assert_true(math.abs(result[2]:totable()[1][1] - 0.9) < 1e-5)
  assert_eq(result[3]:totable()[1][1], 0)
  session:close()
end)

test("generates stateless random tensors", function()
  local graph = tf.Graph.new()
  local first = tf.stateless_uniform(graph, { 2, 2 }, { 1, 2 }, "su_first")
  local second = tf.stateless_uniform(graph, { 2, 2 }, { 1, 2 }, "su_second")
  local normal = tf.stateless_normal(graph, { 2, 2 }, { 3, 4 }, "sn",
    "float32", 2, 0.5)
  local session = tf.Session.new(graph)
  local result = session:run({}, { first, second, normal })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[1]:totable()[1], ","),
    table.concat(result[2]:totable()[1], ","))
  assert_true(result[1]:totable()[1][1] >= 0 and
    result[1]:totable()[1][1] < 1)
  assert_eq(result[3]:dtype(), "float32")
  assert_true(type(result[3]:totable()[1][1]) == "number")
  assert_error(function()
    tf.stateless_uniform(graph, { 2 }, { 1 }, "su_bad_seed")
  end, "two integers")
  assert_error(function()
    tf.stateless_normal(graph, {}, { 1, 2 }, "sn_bad_shape")
  end, "non-empty")
  session:close()
end)

test("reduces sorted segment values", function()
  local graph = tf.Graph.new()
  local data = tf.placeholder(graph, "float32", { 4 }, "seg_data")
  local ids = tf.placeholder(graph, "int32", { 4 }, "seg_ids")
  local sum = tf.segment_sum(graph, data, ids, "seg_sum")
  local mean = tf.segment_mean(graph, data, ids, "seg_mean")
  local minimum = tf.segment_min(graph, data, ids, "seg_min")
  local maximum = tf.segment_max(graph, data, ids, "seg_max")
  local product = tf.segment_prod(graph, data, ids, "seg_prod")
  local session = tf.Session.new(graph)
  local result = session:run({
    [data] = { 1, 2, 3, 4 },
    [ids] = { 0, 0, 1, 1 },
  }, { sum, mean, minimum, maximum, product })
  assert_eq(table.concat(result[1]:totable(), ","), "3,7")
  assert_eq(table.concat(result[2]:totable(), ","), "1.5,3.5")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  assert_eq(table.concat(result[4]:totable(), ","), "2,4")
  assert_eq(table.concat(result[5]:totable(), ","), "2,12")
  session:close()
end)

test("reduces sparse segment values", function()
  local graph = tf.Graph.new()
  local data = tf.placeholder(graph, "float32", { 3 }, "sseg_data")
  local indices = tf.placeholder(graph, "int32", { 2 }, "sseg_indices")
  local ids = tf.placeholder(graph, "int32", { 2 }, "sseg_ids")
  local sum = tf.sparse_segment_sum(graph, data, indices, ids, "sseg_sum")
  local mean = tf.sparse_segment_mean(graph, data, indices, ids, "sseg_mean")
  local sqrt_n = tf.sparse_segment_sqrt_n(graph, data, indices, ids,
    "sseg_sqrt")
  local session = tf.Session.new(graph)
  local result = session:run({
    [data] = { 1, 2, 3 },
    [indices] = { 0, 2 },
    [ids] = { 0, 1 },
  }, { sum, mean, sqrt_n })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "1,3")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  session:close()
end)

test("reduces sparse segments with explicit size", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "ssn_data", "float32")
  local indices = tf.constant(graph, { 0, 2 }, "ssn_indices", "int32")
  local ids = tf.constant(graph, { 0, 1 }, "ssn_ids", "int32")
  local sum = tf.sparse_segment_sum_with_num_segments(graph, data, indices,
    ids, 4, "ssn_sum")
  local mean = tf.sparse_segment_mean_with_num_segments(graph, data, indices,
    ids, 4, "ssn_mean")
  local sqrt_n = tf.sparse_segment_sqrt_n_with_num_segments(graph, data,
    indices, ids, 4, "ssn_sqrt")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum, mean, sqrt_n })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3,0,0")
  assert_eq(table.concat(result[2]:totable(), ","), "1,3,0,0")
  assert_eq(table.concat(result[3]:totable(), ","), "1,3,0,0")
  assert_error(function()
    tf.sparse_segment_sum_with_num_segments(graph, data, indices, ids, 0,
      "ssn_bad")
  end, "positive")
  session:close()
end)

test("reduces unsorted segment values", function()
  local graph = tf.Graph.new()
  local data = tf.placeholder(graph, "float32", { 4 }, "useg_data")
  local ids = tf.placeholder(graph, "int32", { 4 }, "useg_ids")
  local sum = tf.unsorted_segment_sum(graph, data, ids, 2, "useg_sum")
  local minimum = tf.unsorted_segment_min(graph, data, ids, 2, "useg_min")
  local maximum = tf.unsorted_segment_max(graph, data, ids, 2, "useg_max")
  local product = tf.unsorted_segment_prod(graph, data, ids, 2, "useg_prod")
  local words = tf.constant(graph, { "a", "b", "c" }, "useg_words", "string")
  local word_ids = tf.constant(graph, { 0, 0, 1 }, "useg_word_ids", "int32")
  local joined = tf.unsorted_segment_join(graph, words, word_ids, 2, "-",
    "useg_join")
  local session = tf.Session.new(graph)
  local result = session:run({
    [data] = { 1, 2, 3, 4 },
    [ids] = { 1, 0, 1, 0 },
  }, { sum, minimum, maximum, product, joined })
  assert_eq(table.concat(result[1]:totable(), ","), "6,4")
  assert_eq(table.concat(result[2]:totable(), ","), "2,1")
  assert_eq(table.concat(result[3]:totable(), ","), "4,3")
  assert_eq(table.concat(result[4]:totable(), ","), "8,3")
  assert_eq(table.concat(result[5]:totable(), ","), "a-b,c")
  assert_error(function()
    tf.unsorted_segment_sum(graph, data, ids, 0, "useg_bad")
  end, "positive")
  session:close()
end)

test("computes logarithmic matrix determinants", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "logdet_x",
    "float32")
  local pair = tf.log_matrix_determinant(graph, matrix, "logdet_pair")
  local logdet = tf.logdet(graph, matrix, "logdet_only")
  local slogdet = tf.slogdet(graph, matrix, "slogdet")
  local session = tf.Session.new(graph)
  local result = session:run({}, { pair[1], pair[2], logdet, slogdet[1],
    slogdet[2] })
  assert_true(math.abs(result[1]:totable() - 1) < 1e-5)
  assert_true(math.abs(result[2]:totable() - math.log(6)) < 1e-5)
  assert_true(math.abs(result[3]:totable() - math.log(6)) < 1e-5)
  assert_true(math.abs(result[4]:totable() - 1) < 1e-5)
  assert_true(math.abs(result[5]:totable() - math.log(6)) < 1e-5)
  session:close()
end)

test("computes matrix traces", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "trace_x",
    "float32")
  local trace = tf.trace(graph, matrix, "trace")
  local session = tf.Session.new(graph)
  assert_true(math.abs(session:run({}, { trace })[1]:totable() - 5) < 1e-5)
  session:close()
end)

test("computes general matrix eigenvalues", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "eig_x",
    "float32")
  local eig = tf.eig(graph, matrix, "eig")
  local session = tf.Session.new(graph)
  local result = session:run({}, { eig[1], eig[2] })
  assert_eq(result[1]:dtype(), "complex64")
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  local values = result[1]:totable()
  local first = math.abs(values[1].real - 2) < 1e-5 or
    math.abs(values[1].real - 3) < 1e-5
  local second = math.abs(values[2].real - 2) < 1e-5 or
    math.abs(values[2].real - 3) < 1e-5
  assert_true(first and second)
  assert_error(function()
    tf.eig(graph, tf.constant(graph, { tf.complex(1, 0) }, "eig_bad",
      "complex64"), "eig_bad")
  end, "float32")
  session:close()
end)

test("computes matrix eigenvalues only", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "eigvals_x",
    "float32")
  local values = tf.eigvals(graph, matrix, "eigvals")
  local session = tf.Session.new(graph)
  local result = session:run({}, { values })[1]
  assert_eq(result:dtype(), "complex64")
  assert_eq(table.concat(result:shape(), ","), "2")
  local list = result:totable()
  assert_true((math.abs(list[1].real - 2) < 1e-5 and
    math.abs(list[2].real - 3) < 1e-5) or
    (math.abs(list[1].real - 3) < 1e-5 and
      math.abs(list[2].real - 2) < 1e-5))
  session:close()
end)

test("solves tridiagonal systems", function()
  local graph = tf.Graph.new()
  local diagonals = tf.constant(graph, {
    { 0, 0 },
    { 2, 2 },
    { 0, 0 },
  }, "tri_diagonals", "float32")
  local rhs = tf.constant(graph, { { 1 }, { 1 } }, "tri_rhs", "float32")
  local solution = tf.tridiagonal_solve(graph, diagonals, rhs, "tri_solve")
  local session = tf.Session.new(graph)
  local result = session:run({}, { solution })[1]
  assert_eq(table.concat(result:shape(), ","), "2,1")
  assert_true(math.abs(result:totable()[1][1] - 0.5) < 1e-5)
  assert_true(math.abs(result:totable()[2][1] - 0.5) < 1e-5)
  session:close()
end)

test("builds signal windows", function()
  local graph = tf.Graph.new()
  local hann = tf.signal.hann_window(graph, 4, false, "hann")
  local hamming = tf.signal.hamming_window(graph, 4, false, "hamming")
  local periodic = tf.signal.hann_window(graph, 4, true, "hann_periodic")
  local kaiser0 = tf.signal.kaiser_window(graph, 4, 0, false, "kaiser_zero")
  local kaiser3 = tf.signal.kaiser_window(graph, 4, 3, false, "kaiser_three")
  local bartlett = tf.signal.bartlett_window(graph, 4, false, "bartlett")
  local blackman = tf.signal.blackman_window(graph, 4, false, "blackman")
  local gaussian = tf.signal.gaussian_window(graph, 5, 0.5, "gaussian")
  local bartlett_hann = tf.signal.bartlett_hann_window(graph, 4, false,
    "bartlett_hann")
  local bohman = tf.signal.bohman_window(graph, 5, false, "bohman")
  local nuttall = tf.signal.nuttall_window(graph, 5, false, "nuttall")
  local flat_top = tf.signal.flat_top_window(graph, 5, false, "flat_top")
  local vorbis = tf.signal.vorbis_window(graph, 4, "vorbis")
  local session = tf.Session.new(graph)
  local result = session:run({}, { hann, hamming, periodic, kaiser0, kaiser3,
    bartlett, blackman, gaussian, bartlett_hann, bohman, nuttall, flat_top,
    vorbis })
  assert_eq(result[1]:dtype(), "float32")
  assert_eq(table.concat(result[1]:totable(), ","), "0,0.75,0.75,0")
  local hamming_values = result[2]:totable()
  assert_true(math.abs(hamming_values[1] - 0.08) < 1e-6)
  assert_true(math.abs(hamming_values[2] - 0.77) < 1e-6)
  assert_true(math.abs(result[3]:totable()[4]) > 1e-6)
  assert_eq(table.concat(result[4]:totable(), ","), "1,1,1,1")
  local kaiser_values = result[5]:totable()
  assert_true(kaiser_values[1] < kaiser_values[2])
  assert_true(kaiser_values[2] <= 1)
  local bartlett_values = result[6]:totable()
  assert_true(math.abs(bartlett_values[1]) < 1e-6)
  assert_true(math.abs(bartlett_values[2] - 2 / 3) < 1e-6)
  assert_true(math.abs(bartlett_values[4]) < 1e-6)
  local blackman_values = result[7]:totable()
  assert_true(math.abs(blackman_values[1]) < 1e-6)
  assert_true(math.abs(blackman_values[2] - 0.63) < 1e-6)
  assert_true(math.abs(blackman_values[4]) < 1e-6)
  local gaussian_values = result[8]:totable()
  assert_true(math.abs(gaussian_values[3] - 1) < 1e-6)
  assert_true(gaussian_values[1] < gaussian_values[3])
  local bartlett_hann_values = result[9]:totable()
  assert_true(math.abs(bartlett_hann_values[1]) < 1e-6)
  assert_true(math.abs(bartlett_hann_values[2] - 0.73) < 1e-6)
  local bohman_values = result[10]:totable()
  assert_true(math.abs(bohman_values[1]) < 1e-6)
  assert_true(math.abs(bohman_values[2] - 1 / math.pi) < 1e-6)
  assert_true(math.abs(bohman_values[3] - 1) < 1e-6)
  local nuttall_values = result[11]:totable()
  assert_true(math.abs(nuttall_values[1]) < 1e-5)
  assert_true(math.abs(nuttall_values[3] - 1) < 1e-5)
  local flat_values = result[12]:totable()
  assert_true(math.abs(flat_values[3] - 1) < 1e-5)
  assert_true(type(flat_values[1]) == "number")
  local vorbis_values = result[13]:totable()
  assert_true(math.abs(vorbis_values[1] - 0.2280) < 1e-4)
  assert_true(math.abs(vorbis_values[2] - 0.97366) < 1e-4)
  assert_true(math.abs(vorbis_values[1] - vorbis_values[4]) < 1e-6)
  assert_true(math.abs(vorbis_values[2] - vorbis_values[3]) < 1e-6)
  assert_error(function() tf.signal.hann_window(graph, 0) end, "positive")
  assert_error(function()
    tf.signal.gaussian_window(graph, 5, 0, "gaussian_bad")
  end, "positive")
  assert_error(function()
    tf.signal.kaiser_window(graph, 4, -1, false, "kaiser_bad")
  end, "non-negative")
  session:close()
end)

test("standardizes images per image", function()
  local graph = tf.Graph.new()
  local images = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "std_x", "float32")
  local standardized = tf.image.per_image_standardization(graph, images, "std")
  local session = tf.Session.new(graph)
  local result = session:run({}, { standardized })[1]:totable()[1]
  local values = { result[1][1][1], result[1][2][1], result[2][1][1],
    result[2][2][1] }
  local mean = 0
  local variance = 0
  for _, value in ipairs(values) do mean = mean + value end
  mean = mean / #values
  for _, value in ipairs(values) do
    variance = variance + (value - mean) ^ 2
  end
  variance = variance / #values
  assert_true(math.abs(mean) < 1e-5)
  assert_true(math.abs(variance - 1) < 1e-5)
  assert_error(function()
    tf.image.per_image_standardization(graph, images, "std_bad", nil, 0)
  end, "positive")
  session:close()
end)

test("adjusts image gamma", function()
  local graph = tf.Graph.new()
  local images = tf.constant(graph, { 1, 4, 9 }, "gamma_x", "float32")
  local adjusted = tf.image.adjust_gamma(graph, images, 0.5, "gamma")
  local powered = tf.pow(graph, images, 2, "pow")
  local session = tf.Session.new(graph)
  local result = session:run({}, { adjusted, powered })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,3")
  assert_eq(table.concat(result[2]:totable(), ","), "1,16,81")
  assert_error(function()
    tf.image.adjust_gamma(graph, images, 0, "gamma_bad")
  end, "positive")
  session:close()
end)

test("checks tensors for non-finite values", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 2 }, "cn_x")
  local checked = tf.debugging.check_numerics(graph, input, "cn", "bad numbers")
  local session = tf.Session.new(graph)
  local result = session:run({ [input] = { 1, 2 } }, { checked })[1]
  assert_eq(table.concat(result:totable(), ","), "1,2")
  assert_error(function()
    session:run({ [input] = { 0 / 0, 1 } }, { checked })
  end, "bad numbers")
  session:close()
end)

test("computes matrix square roots", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 4, 0 }, { 0, 9 } }, "msqrt_x",
    "float32")
  local root = tf.matrix_square_root(graph, matrix, "msqrt")
  local session = tf.Session.new(graph)
  local result = session:run({}, { root })[1]:totable()
  assert_true(math.abs(result[1][1] - 2) < 1e-5)
  assert_true(math.abs(result[2][2] - 3) < 1e-5)
  assert_true(math.abs(result[1][2]) < 1e-5)
  session:close()
end)

test("computes matrix logarithms", function()
  local graph = tf.Graph.new()
  local identity = tf.constant(graph, {
    { tf.complex(1, 0), tf.complex(0, 0) },
    { tf.complex(0, 0), tf.complex(1, 0) },
  }, "mlog_x", "complex64")
  local logarithm = tf.matrix_logarithm(graph, identity, "mlog", "complex64")
  local session = tf.Session.new(graph)
  local result = session:run({}, { logarithm })[1]
  assert_eq(result:dtype(), "complex64")
  local values = result:totable()
  for i = 1, 2 do
    for j = 1, 2 do
      assert_true(math.abs(values[i][j].real) < 1e-5)
      assert_true(math.abs(values[i][j].imag) < 1e-5)
    end
  end
  assert_error(function()
    tf.matrix_logarithm(graph, tf.constant(graph, { { 1 } }, "mlog_bad"),
      "mlog_bad")
  end, "complex")
  session:close()
end)

test("computes matrix rank", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 0 }, { 0, 0 } }, "rank_x",
    "float32")
  local rank = tf.matrix_rank(graph, matrix, "rank")
  local session = tf.Session.new(graph)
  local result = session:run({}, { rank })[1]
  assert_eq(result:dtype(), "int32")
  assert_eq(result:totable(), 1)
  assert_error(function()
    tf.matrix_rank(graph, matrix, "rank_bad", nil, -1)
  end, "non-negative")
  session:close()
end)

test("computes integer matrix powers", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 0, 1 } }, "mpow_x",
    "float32")
  local squared = tf.matrix_power(graph, matrix, 2, "mpow2")
  local identity = tf.matrix_power(graph, matrix, 0, "mpow0")
  local session = tf.Session.new(graph)
  local result = session:run({}, { squared, identity })
  assert_eq(table.concat(result[1]:totable()[1], ","), "1,4")
  assert_eq(table.concat(result[1]:totable()[2], ","), "0,1")
  assert_eq(table.concat(result[2]:totable()[1], ","), "1,0")
  assert_eq(table.concat(result[2]:totable()[2], ","), "0,1")
  assert_error(function()
    tf.matrix_power(graph, matrix, -1, "mpow_bad")
  end, "non-negative")
  session:close()
end)

test("computes modified Bessel functions of the first kind", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0, 1 }, "bessel_x", "float32")
  local i0 = tf.bessel_i0(graph, input, "bessel_i0")
  local i1 = tf.bessel_i1(graph, input, "bessel_i1")
  local session = tf.Session.new(graph)
  local result = session:run({}, { i0, i1 })
  assert_true(math.abs(result[1]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 1.2660658) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[2] - 0.5651591) < 1e-5)
  session:close()
end)

test("computes Bessel J0 and Y0", function()
  local graph = tf.Graph.new()
  local j_input = tf.constant(graph, { 0, 1 }, "bessel_j_x", "float32")
  local y_input = tf.constant(graph, { 1, 2 }, "bessel_y_x", "float32")
  local j0 = tf.bessel_j0(graph, j_input, "bessel_j0")
  local y0 = tf.bessel_y0(graph, y_input, "bessel_y0")
  local session = tf.Session.new(graph)
  local result = session:run({}, { j0, y0 })
  assert_true(math.abs(result[1]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 0.7651977) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 0.08825696) < 1e-5)
  assert_true(math.abs(result[2]:totable()[2] - 0.5103757) < 1e-5)
  session:close()
end)

test("computes Bessel K0 and K1", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2 }, "bessel_k_x", "float32")
  local k0 = tf.bessel_k0(graph, input, "bessel_k0")
  local k1 = tf.bessel_k1(graph, input, "bessel_k1")
  local session = tf.Session.new(graph)
  local result = session:run({}, { k0, k1 })
  assert_true(math.abs(result[1]:totable()[1] - 0.42102444) < 1e-5)
  assert_true(math.abs(result[1]:totable()[2] - 0.11389387) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 0.60190723) < 1e-5)
  assert_true(math.abs(result[2]:totable()[2] - 0.13986588) < 1e-5)
  session:close()
end)

test("computes Bessel J1 and Y1", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2 }, "bessel_1_x", "float32")
  local j1 = tf.bessel_j1(graph, input, "bessel_j1")
  local y1 = tf.bessel_y1(graph, input, "bessel_y1")
  local session = tf.Session.new(graph)
  local result = session:run({}, { j1, y1 })
  assert_true(math.abs(result[1]:totable()[1] - 0.4400506) < 1e-5)
  assert_true(math.abs(result[1]:totable()[2] - 0.5767248) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] + 0.7812128) < 1e-5)
  assert_true(math.abs(result[2]:totable()[2] + 0.1070324) < 1e-5)
  session:close()
end)

test("computes exponentially scaled Bessel I functions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1 }, "bessel_ie_x", "float32")
  local i0e = tf.bessel_i0e(graph, input, "bessel_i0e")
  local i1e = tf.bessel_i1e(graph, input, "bessel_i1e")
  local session = tf.Session.new(graph)
  local result = session:run({}, { i0e, i1e })
  assert_true(math.abs(result[1]:totable()[1] - 0.4657596) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 0.2079104) < 1e-5)
  session:close()
end)

test("computes exponentially scaled Bessel K functions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1 }, "bessel_ke_x", "float32")
  local k0e = tf.bessel_k0e(graph, input, "bessel_k0e")
  local k1e = tf.bessel_k1e(graph, input, "bessel_k1e")
  local session = tf.Session.new(graph)
  local result = session:run({}, { k0e, k1e })
  assert_true(math.abs(result[1]:totable()[1] - 1.144463) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 1.636154) < 1e-5)
  session:close()
end)

test("computes global tensor norm", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 3, 4 }, "gnorm_a", "float32")
  local second = tf.constant(graph, { 12 }, "gnorm_b", "float32")
  local norm = tf.global_norm(graph, { first, second }, "gnorm")
  local session = tf.Session.new(graph)
  local result = session:run({}, { norm })[1]:totable()
  assert_true(math.abs(result - 13) < 1e-5)
  assert_error(function()
    tf.global_norm(graph, {}, "gnorm_bad")
  end, "non-empty")
  session:close()
end)

test("computes zero-safe products and divisions", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 0, 2 }, "xlogy_a", "float32")
  local b = tf.constant(graph, { 0, 3 }, "xlogy_b", "float32")
  local c = tf.constant(graph, { 0, 2 }, "xdivy_a", "float32")
  local d = tf.constant(graph, { 0, 4 }, "xdivy_b", "float32")
  local xlogy = tf.xlogy(graph, a, b, "xlogy")
  local xdivy = tf.xdivy(graph, c, d, "xdivy")
  local session = tf.Session.new(graph)
  local result = session:run({}, { xlogy, xdivy })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 2 * math.log(3)) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[2] - 0.5) < 1e-6)
  session:close()
end)

test("computes zero-safe xlog1py", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 1, 0 }, "xlog1py_a", "float32")
  local b = tf.constant(graph, { 1, 0 }, "xlog1py_b", "float32")
  local result = tf.xlog1py(graph, a, b, "xlog1py")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1] - math.log(2)) < 1e-5)
  assert_true(math.abs(values[2]) < 1e-6)
  session:close()
end)

test("computes cumulative log-sum-exp", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0, 0, 0 }, "clse_x", "float32")
  local result = tf.cumulative_logsumexp(graph, input, 0, "clse")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1]) < 1e-6)
  assert_true(math.abs(values[2] - math.log(2)) < 1e-5)
  assert_true(math.abs(values[3] - math.log(3)) < 1e-5)
  session:close()
end)

test("multiplies matrices by vectors", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "matvec_m",
    "float32")
  local vector = tf.constant(graph, { 5, 6 }, "matvec_v", "float32")
  local result = tf.matvec(graph, matrix, vector, "matvec")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_eq(table.concat(values, ","), "17,39")
  session:close()
end)

test("multiplies vectors by matrices", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 1, 2 }, "vecmat_v", "float32")
  local matrix = tf.constant(graph, { { 3, 4 }, { 5, 6 } }, "vecmat_m",
    "float32")
  local result = tf.vecmat(graph, vector, matrix, "vecmat")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_eq(table.concat(values, ","), "13,16")
  session:close()
end)

test("computes outer products", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 1, 2 }, "outer_a", "float32")
  local b = tf.constant(graph, { 3, 4, 5 }, "outer_b", "float32")
  local result = tf.outer(graph, a, b, "outer")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_eq(table.concat(values[1], ","), "3,4,5")
  assert_eq(table.concat(values[2], ","), "6,8,10")
  session:close()
end)

test("converts between RGB and HSV", function()
  local graph = tf.Graph.new()
  local rgb = tf.constant(graph, { { { { 1, 0, 0 } } } }, "rgb_x", "float32")
  local hsv = tf.image.rgb_to_hsv(graph, rgb, "rgb2hsv")
  local roundtrip = tf.image.hsv_to_rgb(graph, hsv, "hsv2rgb")
  local session = tf.Session.new(graph)
  local result = session:run({}, { hsv, roundtrip })
  local hsv_values = result[1]:totable()[1][1][1]
  assert_true(math.abs(hsv_values[1]) < 1e-6)
  assert_true(math.abs(hsv_values[2] - 1) < 1e-6)
  assert_true(math.abs(hsv_values[3] - 1) < 1e-6)
  assert_eq(table.concat(result[2]:totable()[1][1][1], ","), "1,0,0")
  session:close()
end)

test("extracts image patches", function()
  local graph = tf.Graph.new()
  local images = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "patches_x", "float32")
  local patches = tf.image.extract_image_patches(graph, images,
    { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "patches", "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { patches })[1]
  assert_eq(table.concat(result:shape(), ","), "1,2,2,1")
  assert_eq(result:totable()[1][1][1][1], 1)
  assert_eq(result:totable()[1][2][2][1], 4)
  assert_error(function()
    tf.image.extract_image_patches(graph, images, { 1, 1, 1, 0 },
      { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "patches_bad")
  end, "positive")
  session:close()
end)

test("converts between RGB and grayscale", function()
  local graph = tf.Graph.new()
  local rgb = tf.constant(graph, { { { { 1, 0, 0 } } } }, "gray_x", "float32")
  local gray = tf.image.rgb_to_grayscale(graph, rgb, "gray")
  local back = tf.image.grayscale_to_rgb(graph, gray, "gray_rgb")
  local session = tf.Session.new(graph)
  local result = session:run({}, { gray, back })
  assert_true(math.abs(result[1]:totable()[1][1][1][1] - 0.2989) < 1e-5)
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,3")
  local channels = result[2]:totable()[1][1][1]
  assert_true(math.abs(channels[1] - 0.2989) < 1e-5)
  assert_true(math.abs(channels[2] - 0.2989) < 1e-5)
  session:close()
end)

test("extracts image glimpses", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "glimpse_x", "float32")
  local offsets = tf.constant(graph, { { 0, 0 } }, "glimpse_offsets",
    "float32")
  local glimpse = tf.image.extract_glimpse(graph, image, { 2, 2 }, offsets,
    "glimpse")
  local session = tf.Session.new(graph)
  local result = session:run({}, { glimpse })[1]
  assert_eq(table.concat(result:shape(), ","), "1,2,2,1")
  assert_error(function()
    tf.image.extract_glimpse(graph, image, { 2, 2 }, offsets, "glimpse_bad",
      nil, { noise = "bad" })
  end, "noise")
  session:close()
end)

test("draws bounding boxes", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 1, 1, 1 } } } }, "boxes_img",
    "float32")
  local boxes = tf.constant(graph, { { { 0, 0, 1, 1 } } }, "boxes_rects",
    "float32")
  local drawn = tf.image.draw_bounding_boxes(graph, image, boxes, "boxes")
  local session = tf.Session.new(graph)
  local result = session:run({}, { drawn })[1]
  assert_eq(table.concat(result:shape(), ","), "1,1,1,3")
  session:close()
end)

test("crops images to bounding boxes", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, {
    {
      { { 1 }, { 2 }, { 3 } },
      { { 4 }, { 5 }, { 6 } },
      { { 7 }, { 8 }, { 9 } },
    },
  }, "crop_box_x", "float32")
  local cropped = tf.image.crop_to_bounding_box(graph, image, 1, 1, 2, 2,
    "crop_box")
  local session = tf.Session.new(graph)
  local result = session:run({}, { cropped })[1]:totable()[1]
  assert_eq(result[1][1][1], 5)
  assert_eq(result[1][2][1], 6)
  assert_eq(result[2][1][1], 8)
  assert_eq(result[2][2][1], 9)
  assert_error(function()
    tf.image.crop_to_bounding_box(graph, image, 2, 2, 2, 2, "crop_bad")
  end, "exceeds")
  session:close()
end)

test("finds the next representable float", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 1 }, "nextafter_a", "float32")
  local b = tf.constant(graph, { 2 }, "nextafter_b", "float32")
  local result = tf.next_after(graph, a, b, "nextafter")
  local session = tf.Session.new(graph)
  local value = session:run({}, { result })[1]:totable()[1]
  assert_true(value > 1 and value < 1.1, tostring(value))
  session:close()
end)

test("computes floor modulo", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { -1, 5 }, "floormod_a", "float32")
  local b = tf.constant(graph, { 3, 3 }, "floormod_b", "float32")
  local result = tf.floor_mod(graph, a, b, "floormod")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_eq(table.concat(values, ","), "2,2")
  session:close()
end)

test("divides without producing NaN", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 1, 4 }, "divnn_a", "float32")
  local b = tf.constant(graph, { 0, 2 }, "divnn_b", "float32")
  local result = tf.divide_no_nan(graph, a, b, "divnn")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1]) < 1e-6)
  assert_true(math.abs(values[2] - 2) < 1e-6)
  session:close()
end)

test("computes inverse normal CDF", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, 0.975 }, "ndtri_x", "float32")
  local result = tf.ndtri(graph, input, "ndtri")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1]) < 1e-6)
  assert_true(math.abs(values[2] - 1.959964) < 1e-5)
  session:close()
end)

test("rounds to nearest integers", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1.2, 1.8 }, "rint_x", "float32")
  local result = tf.rint(graph, input, "rint")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_eq(table.concat(values, ","), "1,2")
  session:close()
end)

test("computes complex angles", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { tf.complex(0, 1) }, "angle_x",
    "complex64")
  local result = tf.angle(graph, input, "angle")
  local session = tf.Session.new(graph)
  local value = session:run({}, { result })[1]:totable()[1]
  assert_true(math.abs(value - math.pi / 2) < 1e-5)
  assert_error(function()
    tf.angle(graph, tf.constant(graph, { 1 }, "angle_bad_in", "float32"),
      "angle_bad")
  end, "complex")
  session:close()
end)

test("adjusts image brightness", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 0.2, 0.2, 0.2 } } } },
    "brightness_x", "float32")
  local result = tf.image.adjust_brightness(graph, image, 0.1, "brightness")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()[1][1][1]
  assert_true(math.abs(values[1] - 0.3) < 1e-5)
  assert_error(function()
    tf.image.adjust_brightness(graph, image, "high", "brightness_bad")
  end, "number")
  session:close()
end)

test("computes hyperbolic sine and cosine", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1 }, "hyperbolic_x", "float32")
  local sinh = tf.sinh(graph, input, "sinh")
  local cosh = tf.cosh(graph, input, "cosh")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sinh, cosh })
  assert_true(math.abs(result[1]:totable()[1] - 1.1752012) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 1.5430806) < 1e-5)
  session:close()
end)

test("computes inverse hyperbolic functions", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 1 }, "asinh_x", "float32")
  local y = tf.constant(graph, { 2 }, "acosh_x", "float32")
  local z = tf.constant(graph, { 0.5 }, "atanh_x", "float32")
  local asinh = tf.asinh(graph, x, "asinh")
  local acosh = tf.acosh(graph, y, "acosh")
  local atanh = tf.atanh(graph, z, "atanh")
  local session = tf.Session.new(graph)
  local result = session:run({}, { asinh, acosh, atanh })
  assert_true(math.abs(result[1]:totable()[1] - 0.8813736) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - 1.3169579) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1] - 0.5493061) < 1e-5)
  session:close()
end)

test("computes log1p and expm1", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0, 1 }, "log1p_x", "float32")
  local log1p = tf.log1p(graph, input, "log1p")
  local expm1 = tf.expm1(graph, input, "expm1")
  local session = tf.Session.new(graph)
  local result = session:run({}, { log1p, expm1 })
  local logs = result[1]:totable()
  local exps = result[2]:totable()
  assert_true(math.abs(logs[1]) < 1e-6)
  assert_true(math.abs(logs[2] - math.log(2)) < 1e-5)
  assert_true(math.abs(exps[1]) < 1e-6)
  assert_true(math.abs(exps[2] - (math.exp(1) - 1)) < 1e-5)
  session:close()
end)

test("scales and translates images", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "scale_translate_x", "float32")
  local result = tf.image.scale_and_translate(graph, image, { 4, 4 },
    { 1, 1 }, { 0, 0 }, "scale_translate")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4,4,1")
  assert_error(function()
    tf.image.scale_and_translate(graph, image, { 4, 4 }, { 1, 1, 1 },
      { 0, 0 }, "scale_translate_bad")
  end, "two numbers")
  session:close()
end)

test("computes 2-D real FFTs", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "rfft2d_x",
    "float32")
  local transformed = tf.rfft2d(graph, input, { 2, 2 }, "rfft2d")
  local restored = tf.irfft2d(graph, transformed, { 2, 2 }, "irfft2d")
  local session = tf.Session.new(graph)
  local result = session:run({}, { transformed, restored })
  assert_eq(result[1]:dtype(), "complex64")
  assert_eq(result[2]:dtype(), "float32")
  local values = result[2]:totable()
  assert_true(math.abs(values[1][1] - 1) < 1e-5)
  assert_true(math.abs(values[1][2] - 2) < 1e-5)
  assert_true(math.abs(values[2][1] - 3) < 1e-5)
  assert_true(math.abs(values[2][2] - 4) < 1e-5)
  session:close()
end)

test("computes audio spectrograms", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph,
    { { 1 }, { 2 }, { 3 }, { 4 } }, "spectrogram_x", "float32")
  local result = tf.signal.audio_spectrogram(graph, input, 2, 1,
    "spectrogram")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:dtype(), "float32")
  assert_eq(table.concat(output:shape(), ","), "1,3,2")
  assert_error(function()
    tf.signal.audio_spectrogram(graph, input, 0, 1, "spectrogram_bad")
  end, "positive")
  session:close()
end)

test("decodes Unicode strings", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { "a", "bc" }, "unicode_x", "string")
  local decoded = tf.unicode_decode(graph, input, "unicode_decode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded[1], decoded[2] })
  assert_eq(table.concat(result[1]:totable(), ","), "0,1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "97,98,99")
  assert_error(function()
    tf.unicode_decode(graph,
      tf.constant(graph, { 1 }, "unicode_bad_x", "float32"), "unicode_bad")
  end, "string")
  session:close()
end)

test("encodes Unicode strings", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 97, 98, 99 }, "unicode_values",
    "int32")
  local splits = tf.constant(graph, { 0, 3 }, "unicode_splits", "int32")
  local encoded = tf.unicode_encode(graph, values, splits, "unicode_encode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { encoded })[1]
  assert_eq(result:dtype(), "string")
  assert_eq(result:totable()[1], "abc")
  session:close()
end)

test("transcodes Unicode encodings", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { "A" }, "transcode_x", "string")
  local result = tf.unicode_transcode(graph, input, "transcode", {
    output_encoding = "UTF-16-BE",
  })
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]:totable()[1]
  assert_eq(#output, 2)
  assert_eq(string.byte(output, 2), 65)
  session:close()
end)

test("computes LU factorization", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 4, 3 }, { 6, 3 } }, "lu_x", "float32")
  local outputs = tf.lu(graph, input, "lu")
  local session = tf.Session.new(graph)
  local result = session:run({}, { outputs[1], outputs[2] })
  assert_eq(result[1]:dtype(), "float32")
  assert_eq(result[2]:dtype(), "int32")
  local lu = result[1]:totable()
  assert_true(math.abs(lu[1][1] - 6) < 1e-5)
  assert_true(math.abs(lu[2][1] - 2 / 3) < 1e-5)
  assert_eq(table.concat(result[2]:totable(), ","), "1,0")
  session:close()
end)

test("reduces joined strings", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { "a", "b" }, "reduce_join_x", "string")
  local joined = tf.reduce_join(graph, input, 0, "reduce_join", "-")
  local session = tf.Session.new(graph)
  local result = session:run({}, { joined })[1]
  assert_eq(result:dtype(), "string")
  assert_eq(result:totable(), "a-b")
  session:close()
end)

test("builds string n-grams", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { "a", "b", "c" }, "ngrams_x", "string")
  local splits = tf.constant(graph, { 0, 3 }, "ngrams_splits", "int32")
  local outputs = tf.ngrams(graph, data, splits, { 2 }, "ngrams", {
    separator = "-",
  })
  local session = tf.Session.new(graph)
  local result = session:run({}, { outputs[1], outputs[2] })
  assert_eq(table.concat(result[1]:totable(), ","), "a-b,b-c")
  assert_eq(table.concat(result[2]:totable(), ","), "0,2")
  session:close()
end)

test("encodes and decodes PNG images", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 1, 2, 3 } } }, "png_x", "uint8")
  local encoded = tf.image.encode_png(graph, image, "png_encode")
  local decoded = tf.image.decode_png(graph, encoded, "png_decode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { encoded, decoded })
  assert_eq(result[1]:dtype(), "string")
  assert_true(#result[1]:totable() > 0)
  local pixels = result[2]:totable()[1][1]
  assert_eq(pixels[1], 1)
  assert_eq(pixels[2], 2)
  assert_eq(pixels[3], 3)
  session:close()
end)

test("encodes and decodes JPEG images", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 10, 20, 30 } } }, "jpeg_x", "uint8")
  local encoded = tf.image.encode_jpeg(graph, image, "jpeg_encode", {
    quality = 90,
  })
  local decoded = tf.image.decode_jpeg(graph, encoded, "jpeg_decode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { encoded, decoded })
  assert_eq(result[1]:dtype(), "string")
  assert_true(#result[1]:totable() > 0)
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,3")
  session:close()
end)

test("decodes generic image bytes", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { 1, 2, 3 } } }, "image_x", "uint8")
  local encoded = tf.image.encode_png(graph, image, "image_encode")
  local decoded = tf.image.decode_image(graph, encoded, "image_decode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded })[1]
  assert_eq(result:dtype(), "uint8")
  assert_eq(table.concat(result:shape(), ","), "1,1,3")
  session:close()
end)

test("multiplies matrices with transposition", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { { 1, 2, 3 }, { 4, 5, 6 } }, "mmt_a",
    "float32")
  local b = tf.constant(graph, { { 1, 0, 1, 2 }, { 0, 1, 1, 2 } },
    "mmt_b", "float32")
  local result = tf.matmul(graph, a, b, "mmt", "float32", {
    transpose_a = true,
  })
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "3,4")
  assert_eq(output:totable()[1][1], 1)
  assert_eq(output:totable()[3][4], 18)
  session:close()
end)

test("contracts tensors with tensordot", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { { 1, 2, 3 }, { 4, 5, 6 } }, "tdot_a",
    "float32")
  local b = tf.constant(graph, {
    { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 },
  }, "tdot_b", "float32")
  local result = tf.tensordot(graph, a, b, 1, "tdot")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "2,4")
  assert_eq(output:totable()[1][1], 1)
  assert_eq(output:totable()[2][2], 5)
  session:close()
end)

test("transposes matrix dimensions", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 1, 2, 3 }, { 4, 5, 6 } }, "mt_x",
    "float32")
  local result = tf.matrix_transpose(graph, input, "mt")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "3,2")
  assert_eq(output:totable()[1][2], 4)
  session:close()
end)

test("resizes images with crop or pad", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "crop_pad_x", "float32")
  local enlarged = tf.image.resize_with_crop_or_pad(graph, image, 4, 4,
    "crop_pad_big")
  local reduced = tf.image.resize_with_crop_or_pad(graph, image, 1, 1,
    "crop_pad_small")
  local session = tf.Session.new(graph)
  local result = session:run({}, { enlarged, reduced })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,1")
  session:close()
end)

test("rotates images by 90 degrees", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } },
    "rot90_x", "float32")
  local result = tf.image.rot90(graph, image, 1, "rot90")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]:totable()[1]
  assert_eq(output[1][1][1], 2)
  assert_eq(output[1][2][1], 4)
  assert_eq(output[2][1][1], 1)
  session:close()
end)

test("resizes images with padding", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, {
    { { { 1 }, { 2 }, { 3 }, { 4 } }, { { 5 }, { 6 }, { 7 }, { 8 } } },
  }, "pad_resize_x", "float32")
  local result = tf.image.resize_with_pad(graph, image, 4, 4,
    "pad_resize")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "1,4,4,1")
  session:close()
end)

test("computes reciprocal without NaN", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0, 2 }, "recip_x", "float32")
  local result = tf.reciprocal_no_nan(graph, input, "recip")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1]) < 1e-6)
  assert_true(math.abs(values[2] - 0.5) < 1e-6)
  session:close()
end)

test("encodes and decodes WAV audio", function()
  local graph = tf.Graph.new()
  local audio = tf.constant(graph, { { 1 }, { 0 } }, "wav_x", "float32")
  local encoded = tf.signal.encode_wav(graph, audio, 16000, "wav_encode")
  local decoded = tf.signal.decode_wav(graph, encoded, "wav_decode")
  local session = tf.Session.new(graph)
  local result = session:run({}, { encoded, decoded[1], decoded[2] })
  assert_eq(result[1]:dtype(), "string")
  assert_eq(table.concat(result[2]:shape(), ","), "2,1")
  assert_eq(result[3]:totable(), 16000)
  session:close()
end)

test("samples distorted bounding boxes", function()
  local graph = tf.Graph.new()
  local boxes = tf.constant(graph, { { { 0, 0, 1, 1 } } }, "sdb_boxes",
    "float32")
  local outputs = tf.image.sample_distorted_bounding_box(graph,
    { 10, 10, 3 }, boxes, 0.1, "sdb", { seed = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { outputs[1], outputs[2], outputs[3] })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_eq(table.concat(result[2]:shape(), ","), "3")
  assert_eq(table.concat(result[3]:shape(), ","), "1,1,4")
  assert_true(result[2]:totable()[1] > 0)
  session:close()
end)

test("splits strings into bytes", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { "ab", "c" }, "bytes_x", "string")
  local split = tf.bytes_split(graph, input, "bytes")
  local session = tf.Session.new(graph)
  local values = session:run({}, { split })[1]:totable()
  assert_eq(table.concat(values, ","), "a,b,c")
  session:close()
end)

test("computes MFCCs from log-mel spectrograms", function()
  local graph = tf.Graph.new()
  local log_mel = tf.constant(graph, { { { 0, 0, 0, 0 } } }, "mfcc_x",
    "float32")
  local result = tf.signal.mfccs_from_log_mel_spectrograms(graph, log_mel, 2,
    "mfcc")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "1,1,2")
  assert_true(math.abs(output:totable()[1][1][1]) < 1e-6)
  session:close()
end)

test("multiplies tridiagonal matrices", function()
  local graph = tf.Graph.new()
  local superdiag = tf.constant(graph, { { { 1, 1 } } }, "tri_super",
    "float32")
  local diag = tf.constant(graph, { { { 2, 2 } } }, "tri_diag", "float32")
  local subdiag = tf.constant(graph, { { { 3, 3 } } }, "tri_sub",
    "float32")
  local rhs = tf.constant(graph, { { { 1, 2 }, { 3, 4 } } }, "tri_rhs",
    "float32")
  local result = tf.tridiagonal_matmul(graph, superdiag, diag, subdiag, rhs,
    "tri")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]:totable()[1]
  assert_eq(output[1][1], 5)
  assert_eq(output[2][1], 9)
  session:close()
end)

test("builds linear-to-mel weight matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.signal.linear_to_mel_weight_matrix(graph, 4, 8, 16000,
    0, 8000, "mel_matrix")
  local session = tf.Session.new(graph)
  local output = session:run({}, { matrix })[1]
  assert_eq(table.concat(output:shape(), ","), "8,4")
  local values = output:totable()
  local total = 0
  for row = 1, #values do
    for column = 1, #values[row] do
      assert_true(values[row][column] >= 0)
      total = total + values[row][column]
    end
  end
  assert_true(total > 0)
  session:close()
end)

test("computes matrix exponentials", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 0.1, 0 }, { 0, 0.2 } }, "matexp_x",
    "float32")
  local result = tf.matrix_exponential(graph, input, "matexp")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1][1] - math.exp(0.1)) < 1e-4)
  assert_true(math.abs(values[2][2] - math.exp(0.2)) < 1e-4)
  assert_true(math.abs(values[1][2]) < 1e-6)
  session:close()
end)

test("applies projective image transforms", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 7 } } } }, "transform_x",
    "float32")
  local transforms = tf.constant(graph, { { 1, 0, 0, 0, 1, 0, 0, 0 } },
    "transform_m", "float32")
  local result = tf.image.image_transform(graph, image, transforms, { 1, 1 },
    "transform")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(table.concat(output:shape(), ","), "1,1,1,1")
  assert_eq(output:totable()[1][1][1][1], 7)
  session:close()
end)

test("translates images", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 7 } } } }, "translate_x",
    "float32")
  local result = tf.image.image_translate(graph, image, 0, 0, { 1, 1 },
    "translate")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:totable()[1][1][1][1], 7)
  session:close()
end)

test("scales images through projective transforms", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 7 } } } }, "scale_img",
    "float32")
  local result = tf.image.image_scale(graph, image, 1, 1, { 1, 1 },
    "scale_img_op")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:totable()[1][1][1][1], 7)
  session:close()
end)

test("rotates images through projective transforms", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 7 } } } }, "rotate_img",
    "float32")
  local result = tf.image.image_rotate(graph, image, 0, { 1, 1 },
    "rotate_img_op")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:totable()[1][1][1][1], 7)
  session:close()
end)

test("generates stateless full-range integers", function()
  local graph = tf.Graph.new()
  local first = tf.stateless_random_uniform_full_int(graph, { 2, 2 },
    { 1, 2 }, "full_int_a")
  local second = tf.stateless_random_uniform_full_int(graph, { 2, 2 },
    { 1, 2 }, "full_int_b")
  local session = tf.Session.new(graph)
  local result = session:run({}, { first, second })
  assert_eq(result[1]:dtype(), "uint32")
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  local a, b = result[1]:totable(), result[2]:totable()
  assert_eq(a[1][1], b[1][1])
  session:close()
end)

test("generates stateless gamma samples", function()
  local graph = tf.Graph.new()
  local alpha = tf.constant(graph, 2, "gamma_alpha", "float32")
  local result = tf.stateless_random_gamma(graph, { 2, 2 }, { 1, 2 }, alpha,
    "gamma_sample")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:dtype(), "float32")
  assert_eq(table.concat(output:shape(), ","), "2,2")
  assert_true(output:totable()[1][1] >= 0)
  session:close()
end)

test("generates stateless Poisson samples", function()
  local graph = tf.Graph.new()
  local lam = tf.constant(graph, 2, "poisson_lam", "float32")
  local result = tf.stateless_random_poisson(graph, { 2, 2 }, { 1, 2 }, lam,
    "poisson_sample")
  local session = tf.Session.new(graph)
  local output = session:run({}, { result })[1]
  assert_eq(output:dtype(), "int32")
  assert_eq(table.concat(output:shape(), ","), "2,2")
  assert_true(output:totable()[1][1] >= 0)
  session:close()
end)

test("computes Moore-Penrose pseudoinverses", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { { 2, 0 }, { 0, 4 } }, "pinv_x",
    "float32")
  local result = tf.pinv(graph, input, "pinv")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1][1] - 0.5) < 1e-5)
  assert_true(math.abs(values[2][2] - 0.25) < 1e-5)
  assert_true(math.abs(values[1][2]) < 1e-6)
  session:close()
end)

test("solves with Cholesky factors", function()
  local graph = tf.Graph.new()
  local chol = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "chol_x",
    "float32")
  local rhs = tf.constant(graph, { { 2 }, { 3 } }, "chol_rhs", "float32")
  local result = tf.cholesky_solve(graph, chol, rhs, "chol_solve")
  local session = tf.Session.new(graph)
  local values = session:run({}, { result })[1]:totable()
  assert_true(math.abs(values[1][1] - 0.5) < 1e-5)
  assert_true(math.abs(values[2][1] - 1 / 3) < 1e-5)
  session:close()
end)

test("splits strings into Unicode characters", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { "ab", "c" }, "unicode_split_x",
    "string")
  local outputs = tf.unicode_split(graph, input, "unicode_split")
  local session = tf.Session.new(graph)
  local result = session:run({}, { outputs[1], outputs[2] })
  assert_eq(table.concat(result[1]:totable(), ","), "a,b,c")
  assert_eq(table.concat(result[2]:totable(), ","), "0,2,3")
  session:close()
end)

test("computes additional special functions", function()
  local graph = tf.Graph.new()
  local function c(value, name)
    return tf.constant(graph, value, name, "float32")
  end
  local erfinv = tf.erfinv(graph, c(0, "sf_erfinv_x"), "sf_erfinv")
  local zeta = tf.zeta(graph, c(2, "sf_zeta_a"), c(1, "sf_zeta_b"), "sf_zeta")
  local betainc = tf.betainc(graph, c(1, "sf_beta_a"), c(1, "sf_beta_b"),
    c(0.5, "sf_beta_x"), "sf_betainc")
  local igamma = tf.igamma(graph, c(1, "sf_igamma_a"), c(1, "sf_igamma_x"),
    "sf_igamma")
  local igammac = tf.igammac(graph, c(1, "sf_igammac_a"),
    c(1, "sf_igammac_x"), "sf_igammac")
  local polygamma = tf.polygamma(graph, c(0, "sf_poly_a"),
    c(1, "sf_poly_x"), "sf_polygamma")
  local session = tf.Session.new(graph)
  local result = session:run({}, { erfinv, zeta, betainc, igamma, igammac,
    polygamma })
  assert_true(math.abs(result[1]:totable()) < 1e-6)
  assert_true(math.abs(result[2]:totable() - math.pi ^ 2 / 6) < 1e-4)
  assert_true(math.abs(result[3]:totable() - 0.5) < 1e-6)
  assert_true(math.abs(result[4]:totable() - (1 - math.exp(-1))) < 1e-5)
  assert_true(math.abs(result[5]:totable() - math.exp(-1)) < 1e-5)
  assert_true(math.abs(result[6]:totable() + 0.5772156649) < 1e-5)
  session:close()
end)

test("builds zero/one tensors and stops gradients", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 2, 2 }, "like_x")
  local zeros = tf.zeros_like(graph, x, "like_zeros")
  local ones = tf.ones_like(graph, x, "like_ones")
  local same = tf.identity(graph, x, "like_identity")
  local stopped = tf.stop_gradient(graph, x, "like_stopped")
  local float64 = tf.placeholder(graph, "float64", { 2 }, "like_float64")
  local zeros64 = tf.zeros_like(graph, float64, "like_zeros64")
  local session = tf.Session.new(graph)
  local result = session:run({
    [x] = { { 1, 2 }, { 3, 4 } },
    [float64] = { 5, 6 },
  }, { zeros, ones, same, stopped, zeros64 })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[1]:totable()[1], ","), "0,0")
  assert_eq(table.concat(result[2]:totable()[2], ","), "1,1")
  assert_eq(result[3]:totable()[2][1], 3)
  assert_eq(result[4]:totable()[1][2], 2)
  assert_eq(result[5]:dtype(), "float64")
  assert_eq(table.concat(result[5]:totable(), ","), "0,0")
  session:close()
end)

test("builds diagonal matrices and extracts diagonals", function()
  local graph = tf.Graph.new()
  local vector = tf.placeholder(graph, "float32", { 3 }, "diag_x")
  local matrix = tf.placeholder(graph, "float32", { 3, 3 }, "diag_m")
  local diagonal = tf.diag(graph, vector, "diag")
  local extracted = tf.diag_part(graph, matrix, "diag_part")
  local session = tf.Session.new(graph)
  local result = session:run({
    [vector] = { 1, 2, 3 },
    [matrix] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } },
  }, { diagonal, extracted })
  assert_eq(table.concat(result[1]:shape(), ","), "3,3")
  assert_eq(result[1]:totable()[1][1], 1)
  assert_eq(result[1]:totable()[2][1], 0)
  assert_eq(result[1]:totable()[2][2], 2)
  assert_eq(result[1]:totable()[3][3], 3)
  assert_eq(table.concat(result[2]:shape(), ","), "3")
  assert_eq(table.concat(result[2]:totable(), ","), "1,5,9")
  session:close()
end)

test("builds batched diagonal matrices", function()
  local graph = tf.Graph.new()
  local batched = tf.placeholder(graph, "float32", { 2, 3 }, "mdiag_x")
  local matrix = tf.matrix_diag(graph, batched, "mdiag")
  local diagonal = tf.matrix_diag_part(graph, matrix, "mdiag_part")
  local session = tf.Session.new(graph)
  local result = session:run({ [batched] = { { 1, 2, 3 }, { 4, 5, 6 } } },
    { matrix, diagonal })
  assert_eq(table.concat(result[1]:shape(), ","), "2,3,3")
  assert_eq(result[1]:totable()[1][1][1], 1)
  assert_eq(result[1]:totable()[1][2][2], 2)
  assert_eq(result[1]:totable()[2][3][3], 6)
  assert_eq(table.concat(result[2]:shape(), ","), "2,3")
  assert_eq(table.concat(result[2]:totable()[2], ","), "4,5,6")
  session:close()
end)

test("builds identity matrices", function()
  local graph = tf.Graph.new()
  local identity = tf.eye(graph, 3, "eye", "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { identity })[1]
  assert_eq(table.concat(result:shape(), ","), "3,3")
  assert_eq(result:dtype(), "float32")
  assert_eq(table.concat(result:totable()[1], ","), "1,0,0")
  assert_eq(table.concat(result:totable()[2], ","), "0,1,0")
  assert_eq(table.concat(result:totable()[3], ","), "0,0,1")
  assert_error(function() tf.eye(graph, 0, "eye_bad") end, "positive")
  session:close()
end)

test("masks matrix bands and replaces diagonals", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 3, 3 }, "band_x")
  local band = tf.matrix_band_part(graph, matrix, -1, 0, "band")
  local diagonal = tf.placeholder(graph, "float32", { 3 }, "band_diag")
  local replaced = tf.matrix_set_diag(graph, matrix, diagonal, "band_set")
  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } },
    [diagonal] = { 9, 8, 7 },
  }, { band, replaced })
  assert_eq(table.concat(result[1]:totable()[2], ","), "4,5,0")
  assert_eq(table.concat(result[1]:totable()[3], ","), "7,8,9")
  assert_eq(table.concat(result[2]:totable()[1], ","), "9,2,3")
  assert_eq(table.concat(result[2]:totable()[2], ","), "4,8,6")
  assert_eq(table.concat(result[2]:totable()[3], ","), "7,8,7")
  assert_error(function()
    tf.matrix_band_part(graph, matrix, -2, 0, "band_bad")
  end, "num_lower")
  assert_error(function()
    tf.matrix_band_part(graph, matrix, -1, 0.5, "band_bad_upper")
  end, "num_upper")
  session:close()
end)

test("inverts, solves, and takes determinants of matrices", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "lin_x")
  local inverse = tf.matrix_inverse(graph, matrix, "lin_inverse")
  local determinant = tf.matrix_determinant(graph, matrix, "lin_det")
  local solve_matrix = tf.placeholder(graph, "float32", { 2, 2 }, "solve_m")
  local rhs = tf.placeholder(graph, "float32", { 2, 1 }, "solve_rhs")
  local solution = tf.matrix_solve(graph, solve_matrix, rhs, "solve")
  local least_squares = tf.matrix_solve_ls(graph, solve_matrix, rhs, 0,
    "solve_ls")
  local spd = tf.placeholder(graph, "float32", { 2, 2 }, "chol_x")
  local cholesky = tf.cholesky(graph, spd, "chol")
  local lower = tf.placeholder(graph, "float32", { 2, 2 }, "tri_l")
  local tri_rhs = tf.placeholder(graph, "float32", { 2, 1 }, "tri_rhs")
  local triangular = tf.matrix_triangular_solve(graph, lower, tri_rhs, true,
    false, "tri_solve")
  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 4, 7 }, { 2, 6 } },
    [solve_matrix] = { { 2, 0 }, { 0, 4 } },
    [rhs] = { { 2 }, { 8 } },
    [spd] = { { 4, 2 }, { 2, 3 } },
    [lower] = { { 2, 0 }, { 1, 2 } },
    [tri_rhs] = { { 2 }, { 3 } },
  }, { inverse, determinant, solution, cholesky, triangular, least_squares })
  assert_true(math.abs(result[1]:totable()[1][1] - 0.6) < 1e-5)
  assert_true(math.abs(result[1]:totable()[1][2] + 0.7) < 1e-5)
  assert_true(math.abs(result[1]:totable()[2][1] + 0.2) < 1e-5)
  assert_true(math.abs(result[1]:totable()[2][2] - 0.4) < 1e-5)
  assert_true(math.abs(result[2]:totable() - 10) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(result[3]:totable()[2][1] - 2) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1][1] - 2) < 1e-5)
  assert_true(math.abs(result[4]:totable()[2][1] - 1) < 1e-5)
  assert_true(math.abs(result[4]:totable()[2][2] - math.sqrt(2)) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(result[5]:totable()[2][1] - 1) < 1e-5)
  assert_true(math.abs(result[6]:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(result[6]:totable()[2][1] - 2) < 1e-5)
  assert_error(function()
    tf.matrix_solve_ls(graph, solve_matrix, rhs, -1, "solve_ls_bad")
  end, "non-negative")
  session:close()
end)

test("computes QR decompositions", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "qr_x")
  local qr = tf.qr(graph, matrix, true, "qr")
  local product = tf.matmul(graph, qr[1], qr[2], "qr_product")
  local session = tf.Session.new(graph)
  local result = session:run({ [matrix] = { { 1, 2 }, { 3, 4 } } },
    { qr[1], qr[2], product })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_true(math.abs(result[3]:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1][2] - 2) < 1e-5)
  assert_true(math.abs(result[3]:totable()[2][1] - 3) < 1e-5)
  assert_true(math.abs(result[3]:totable()[2][2] - 4) < 1e-5)
  session:close()
end)

test("computes self-adjoint eigen and SVD decompositions", function()
  local graph = tf.Graph.new()
  local spd = tf.placeholder(graph, "float32", { 2, 2 }, "eig_x")
  local eig = tf.self_adjoint_eig(graph, spd, true, "eig")
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "svd_x")
  local svd = tf.svd(graph, matrix, true, false, "svd")
  local session = tf.Session.new(graph)
  local result = session:run({
    [spd] = { { 4, 1 }, { 1, 3 } },
    [matrix] = { { 1, 2 }, { 3, 4 } },
  }, { eig[1], eig[2], svd[1], svd[2], svd[3] })
  assert_eq(#eig, 2)
  assert_eq(#svd, 3)
  local eigenvalues = result[1]:totable()
  assert_true(math.abs(eigenvalues[1] + eigenvalues[2] - 7) < 1e-5)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2")
  assert_eq(table.concat(result[5]:shape(), ","), "2,2")
  assert_true(result[3]:totable()[1] >= result[3]:totable()[2])
  session:close()
end)

test("converts between depth and spatial blocks", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 4 }, "space_x")
  local expanded = tf.depth_to_space(graph, input, 2, "space_expand")
  local restored = tf.space_to_depth(graph, expanded, 2, "space_restore")
  local session = tf.Session.new(graph)
  local source = {
    { { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } },
      { { 9, 10, 11, 12 }, { 13, 14, 15, 16 } } },
  }
  local result = session:run({ [input] = source }, { expanded, restored })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,4")
  local function flatten(value, output)
    output = output or {}
    if type(value) == "table" then
      for _, item in ipairs(value) do flatten(item, output) end
    else
      output[#output + 1] = value
    end
    return output
  end
  assert_eq(table.concat(flatten(result[2]:totable()), ","),
    table.concat(flatten(source), ","))
  assert_error(function()
    tf.depth_to_space(graph, input, 0, "space_bad_block")
  end, "positive")
  assert_error(function()
    tf.space_to_depth(graph, input, 2, "space_bad_format", nil, "XYZ")
  end, "NHWC or NCHW")
  session:close()
end)

test("moves blocks between batch and space", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 1, 2, 2, 1 }, "sbn_x")
  local blocked = tf.space_to_batch_nd(graph, input, { 2, 2 },
    { { 0, 0 }, { 0, 0 } }, "sbn_to_batch")
  local restored = tf.batch_to_space_nd(graph, blocked, { 2, 2 },
    { { 0, 0 }, { 0, 0 } }, "sbn_to_space")
  local session = tf.Session.new(graph)
  local source = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }
  local result = session:run({ [input] = source }, { blocked, restored })
  assert_eq(table.concat(result[1]:shape(), ","), "4,1,1,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  local function flatten(value, output)
    output = output or {}
    if type(value) == "table" then
      for _, item in ipairs(value) do flatten(item, output) end
    else
      output[#output + 1] = value
    end
    return output
  end
  assert_eq(table.concat(flatten(result[2]:totable()), ","),
    table.concat(flatten(source), ","))
  assert_error(function()
    tf.space_to_batch_nd(graph, input, { 2, 2 }, { { 0, 0 } }, "sbn_bad")
  end, "length")
  assert_error(function()
    tf.batch_to_space_nd(graph, blocked, { 0, 2 }, { { 0, 0 }, { 0, 0 } },
      "sbn_bad_block")
  end, "positive")
  session:close()
end)

test("clips values to a range", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 3 }, "clip_x")
  local clipped = tf.clip_by_value(graph, x, -1, 1, "clip")
  local session = tf.Session.new(graph)
  local result = session:run({ [x] = { -2, 0, 3 } }, { clipped })[1]:totable()
  assert_eq(result[1], -1)
  assert_eq(result[2], 0)
  assert_eq(result[3], 1)
  session:close()
end)

test("transposes, expands, squeezes, and gathers graph outputs", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 3 }, "rank_matrix")
  local transposed = tf.transpose(graph, matrix, { 1, 0 }, "rank_transpose")
  local expanded = tf.expand_dims(graph, matrix, 0, "rank_expand")
  local squeezed = tf.squeeze(graph, expanded, 0, "rank_squeeze")
  local values = tf.placeholder(graph, "float32", { 4 }, "rank_values")
  local indices = tf.placeholder(graph, "int32", { 2 }, "rank_indices")
  local gathered = tf.gather(graph, values, indices, 0, "rank_gather")
  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 1, 2, 3 }, { 4, 5, 6 } },
    [values] = { 10, 20, 30, 40 },
    [indices] = { 3, 1 },
  }, { transposed, expanded, squeezed, gathered })
  assert_eq(table.concat(result[1]:shape(), ","), "3,2")
  assert_eq(result[1]:totable()[1][2], 4)
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,3")
  assert_eq(table.concat(result[3]:shape(), ","), "2,3")
  assert_eq(result[3]:totable()[2][3], 6)
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(result[4]:totable()[1], 40)
  assert_eq(result[4]:totable()[2], 20)
  session:close()
end)

test("gathers and scatters with ND indices", function()
  local graph = tf.Graph.new()
  local params = tf.placeholder(graph, "float32", { 3, 2 }, "nd_params")
  local gather_indices = tf.placeholder(graph, "int32", { 2, 1 }, "nd_gi")
  local gathered = tf.gather_nd(graph, params, gather_indices, "nd_gather")
  local scatter_indices = tf.placeholder(graph, "int32", { 2, 1 }, "nd_si")
  local updates = tf.placeholder(graph, "float32", { 2, 2 }, "nd_updates")
  local scattered = tf.scatter_nd(graph, scatter_indices, updates, { 3, 2 },
    "nd_scatter")
  local session = tf.Session.new(graph)
  local result = session:run({
    [params] = { { 10, 11 }, { 20, 21 }, { 30, 31 } },
    [gather_indices] = { { 0 }, { 2 } },
    [scatter_indices] = { { 0 }, { 2 } },
    [updates] = { { 1, 2 }, { 3, 4 } },
  }, { gathered, scattered })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(result[1]:totable()[1][1], 10)
  assert_eq(result[1]:totable()[2][2], 31)
  assert_eq(table.concat(result[2]:shape(), ","), "3,2")
  assert_eq(result[2]:totable()[1][2], 2)
  assert_eq(result[2]:totable()[2][1], 0)
  assert_eq(result[2]:totable()[3][1], 3)
  assert_error(function()
    tf.scatter_nd(graph, scatter_indices, updates, {}, "nd_bad_shape")
  end, "non-empty")
  assert_error(function()
    tf.scatter_nd(graph, scatter_indices, updates, { -1, 2 }, "nd_negative")
  end, "non-negative")
  session:close()
end)

test("scatters update, add, sub, min, and max with ND indices", function()
  local graph = tf.Graph.new()
  local tensor = tf.placeholder(graph, "float32", { 3, 2 }, "ts_tensor")
  local indices = tf.placeholder(graph, "int32", { 1, 1 }, "ts_indices")
  local updates = tf.placeholder(graph, "float32", { 1, 2 }, "ts_updates")
  local updated = tf.tensor_scatter_nd_update(graph, tensor, indices, updates,
    "ts_update")
  local added = tf.tensor_scatter_nd_add(graph, tensor, indices, updates,
    "ts_add")
  local subtracted = tf.tensor_scatter_nd_sub(graph, tensor, indices, updates,
    "ts_sub")
  local minimal = tf.tensor_scatter_nd_min(graph, tensor, indices, updates,
    "ts_min")
  local maximal = tf.tensor_scatter_nd_max(graph, tensor, indices, updates,
    "ts_max")
  local session = tf.Session.new(graph)
  local result = session:run({
    [tensor] = { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    [indices] = { { 1 } },
    [updates] = { { 9, 9 } },
  }, { updated, added, subtracted, minimal, maximal })
  assert_eq(table.concat(result[1]:shape(), ","), "3,2")
  assert_eq(table.concat(result[1]:totable()[2], ","), "9,9")
  assert_eq(table.concat(result[1]:totable()[1], ","), "1,2")
  assert_eq(table.concat(result[2]:totable()[2], ","), "12,13")
  assert_eq(table.concat(result[2]:totable()[3], ","), "5,6")
  assert_eq(table.concat(result[3]:totable()[2], ","), "-6,-5")
  assert_eq(table.concat(result[4]:totable()[2], ","), "3,4")
  assert_eq(table.concat(result[5]:totable()[2], ","), "9,9")
  session:close()
end)

test("finds unique values, indices, and counts", function()
  local graph = tf.Graph.new()
  local value = tf.placeholder(graph, "int32", { 4 }, "unique_x")
  local unique = tf.unique(graph, value, "unique")
  local counted = tf.unique_with_counts(graph, value, "unique_counts")
  local session = tf.Session.new(graph)
  local result = session:run({ [value] = { 3, 1, 3, 2 } },
    { unique[1], unique[2], counted[1], counted[2], counted[3] })
  assert_eq(table.concat(result[1]:totable(), ","), "3,1,2")
  assert_eq(table.concat(result[2]:totable(), ","), "0,1,0,2")
  assert_eq(table.concat(result[3]:totable(), ","), "3,1,2")
  assert_eq(table.concat(result[4]:totable(), ","), "0,1,0,2")
  assert_eq(table.concat(result[5]:totable(), ","), "2,1,1")
  assert_eq(result[1]:dtype(), "int32")
  assert_eq(result[2]:dtype(), "int32")
  assert_eq(result[5]:dtype(), "int32")
  session:close()
end)

test("masks tensor rows with a boolean vector", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 3 }, "mask_x")
  local mask = tf.placeholder(graph, "bool", { 2 }, "mask_b")
  local masked = tf.boolean_mask(graph, matrix, mask, "mask")
  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 1, 2, 3 }, { 4, 5, 6 } },
    [mask] = { true, false },
  }, { masked })[1]
  assert_eq(table.concat(result:shape(), ","), "1,3")
  assert_eq(table.concat(result:totable()[1], ","), "1,2,3")
  session:close()
end)

test("builds sequence masks from lengths", function()
  local graph = tf.Graph.new()
  local lengths = tf.placeholder(graph, "int32", { 3 }, "sm_lengths")
  local mask = tf.sequence_mask(graph, lengths, 4, "sm_mask")
  local session = tf.Session.new(graph)
  local result = session:run({ [lengths] = { 2, 0, 3 } }, { mask })[1]
  assert_eq(table.concat(result:shape(), ","), "3,4")
  assert_eq(table.concat(result:totable()[1], ","), "1,1,0,0")
  assert_eq(table.concat(result:totable()[2], ","), "0,0,0,0")
  assert_eq(table.concat(result:totable()[3], ","), "1,1,1,0")
  assert_error(function()
    tf.sequence_mask(graph, lengths, 0, "sm_bad")
  end, "positive")
  session:close()
end)

test("splits tensors into equal and explicit parts", function()
  local graph = tf.Graph.new()
  local value = tf.placeholder(graph, "float32", { 6 }, "split_value")
  local equal = tf.split(graph, value, 3, 0, "split_equal")
  local uneven = tf.split(graph, value, { 1, 2, 3 }, 0, "split_sizes")
  assert_eq(#equal, 3)
  assert_eq(#uneven, 3)
  local session = tf.Session.new(graph)
  local parts = session:run({ [value] = { 1, 2, 3, 4, 5, 6 } },
    { equal[1], equal[2], equal[3], uneven[1], uneven[2], uneven[3] })
  assert_eq(table.concat(parts[1]:shape(), ","), "2")
  assert_eq(parts[1]:totable()[1], 1)
  assert_eq(parts[2]:totable()[2], 4)
  assert_eq(parts[3]:totable()[1], 5)
  assert_eq(table.concat(parts[4]:shape(), ","), "1")
  assert_eq(table.concat(parts[5]:shape(), ","), "2")
  assert_eq(table.concat(parts[6]:shape(), ","), "3")
  assert_eq(parts[6]:totable()[3], 6)
  assert_error(function() tf.split(graph, value, 0, 0, "bad_count") end,
    "positive")
  assert_error(function() tf.split(graph, value, { 1, -1 }, 0, "bad_size") end,
    "non-negative")
  assert_error(function() tf.split(graph, value, 1.5, 0, "bad_split") end,
    "split")
  session:close()
end)

test("pads, tiles, and selects graph tensors", function()
  local graph = tf.Graph.new()
  local matrix = tf.placeholder(graph, "float32", { 2, 2 }, "pad_matrix")
  local padded = tf.pad(graph, matrix, { { 1, 1 }, { 0, 1 } }, "CONSTANT",
    "pad_constant")
  local reflected = tf.pad(graph, matrix, { { 1, 1 }, { 1, 1 } }, "REFLECT",
    "pad_reflect")
  local vector = tf.placeholder(graph, "float32", { 2 }, "tile_vector")
  local tiled = tf.tile(graph, vector, { 3 }, "tile_value")
  local condition = tf.placeholder(graph, "bool", { 3 }, "where_condition")
  local choices = tf.placeholder(graph, "float32", { 3 }, "where_choices")
  local other = tf.constant(graph, { 10, 20, 30 }, "where_other")
  local selected = tf.where(graph, condition, choices, other, "where_value")

  local session = tf.Session.new(graph)
  local result = session:run({
    [matrix] = { { 1, 2 }, { 3, 4 } },
    [vector] = { 5, 6 },
    [condition] = { true, false, true },
    [choices] = { 1, 2, 3 },
  }, { padded, reflected, tiled, selected })
  assert_eq(table.concat(result[1]:shape(), ","), "4,3")
  assert_eq(result[1]:totable()[1][1], 0)
  assert_eq(result[1]:totable()[2][1], 1)
  assert_eq(result[1]:totable()[2][3], 0)
  assert_eq(result[1]:totable()[3][2], 4)
  assert_eq(table.concat(result[2]:shape(), ","), "4,4")
  assert_eq(table.concat(result[3]:shape(), ","), "6")
  assert_eq(result[3]:totable()[3], 5)
  assert_eq(result[3]:totable()[4], 6)
  assert_eq(result[4]:totable()[1], 1)
  assert_eq(result[4]:totable()[2], 20)
  assert_eq(result[4]:totable()[3], 3)

  assert_error(function()
    tf.pad(graph, matrix, { { 1 } }, "CONSTANT", "bad_pad")
  end, "pairs")
  assert_error(function()
    tf.pad(graph, matrix, { { 1, 1 }, { 1, 1 } }, "WRAP", "bad_mode")
  end, "mode")
  assert_error(function() tf.tile(graph, vector, {}, "bad_tile") end,
    "multiples")
  assert_error(function() tf.tile(graph, vector, { 1.5 }, "bad_multiple") end,
    "integers")
  session:close()
end)

test("gathers with batch dimensions", function()
  local graph = tf.Graph.new()
  local params = tf.placeholder(graph, "float32", { 2, 3 }, "bd_params")
  local indices = tf.placeholder(graph, "int32", { 2, 2 }, "bd_indices")
  local gathered = tf.gather(graph, params, indices, 1, "bd_gather", nil, nil,
    { batch_dims = 1 })
  local session = tf.Session.new(graph)
  local result = session:run({
    [params] = { { 10, 11, 12 }, { 20, 21, 22 } },
    [indices] = { { 0, 2 }, { 1, 0 } },
  }, { gathered })
  assert_eq(table.concat(result[1]:totable()[1], ","), "10,12")
  assert_eq(table.concat(result[1]:totable()[2], ","), "21,20")
  assert_error(function()
    tf.gather(graph, params, indices, 1, "bd_bad", nil, nil, -1)
  end, "non-negative")
  assert_error(function()
    tf.gather(graph, params, indices, 1, "bd_bad_type", nil, nil,
      { batch_dims = 0.5 })
  end, "integer")
  session:close()
end)

test("shifts FFT frequency bins", function()
  local graph = tf.Graph.new()
  local input = tf.placeholder(graph, "float32", { 5 }, "fftshift_x")
  local centered = tf.fftshift(graph, input, nil, "fftshift")
  local uncentered = tf.ifftshift(graph, input, nil, "ifftshift")
  local session = tf.Session.new(graph)
  local result = session:run({ [input] = { 1, 2, 3, 4, 5 } },
    { centered, uncentered })
  assert_eq(table.concat(result[1]:totable(), ","), "4,5,1,2,3")
  assert_eq(table.concat(result[2]:totable(), ","), "3,4,5,1,2")
  assert_error(function()
    tf.fftshift(graph, input, { 1 }, "fftshift_bad")
  end, "static dimension")
  session:close()
end)

test("broadcasts tensors and rolls elements", function()
  local graph = tf.Graph.new()
  local vector = tf.placeholder(graph, "float32", { 2 }, "br_x")
  local broadcast = tf.broadcast_to(graph, vector, { 3, 2 }, "br")
  local sequence = tf.placeholder(graph, "int32", { 4 }, "roll_x")
  local rolled = tf.roll(graph, sequence, 1, 0, "roll")
  local session = tf.Session.new(graph)
  local result = session:run({
    [vector] = { 7, 8 },
    [sequence] = { 1, 2, 3, 4 },
  }, { broadcast, rolled })
  assert_eq(table.concat(result[1]:shape(), ","), "3,2")
  assert_eq(table.concat(result[1]:totable()[2], ","), "7,8")
  assert_eq(result[1]:totable()[3][2], 8)
  assert_eq(table.concat(result[2]:totable(), ","), "4,1,2,3")
  assert_error(function()
    tf.broadcast_to(graph, vector, {}, "br_bad")
  end, "non-empty")
  assert_error(function()
    tf.roll(graph, sequence, { 1, 2 }, 0, "roll_bad")
  end, "match")
  session:close()
end)

test("squeezes all singleton dimensions and validates axes", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, { { { 1 }, { 2 }, { 3 } } }, "squeeze_value",
    "float32")
  local squeezed = tf.squeeze(graph, value, nil, "squeeze_all")
  local session = tf.Session.new(graph)
  local result = session:run({}, { squeezed })[1]
  assert_eq(table.concat(result:shape(), ","), "3")
  assert_eq(result:totable()[3], 3)
  assert_error(function() tf.squeeze(graph, value, 0.5, "bad_squeeze") end,
    "axes")
  assert_error(function() tf.transpose(graph, value, nil, "bad_transpose") end,
    "permutation")
  session:close()
end)

test("stacks, unstacks, slices, and reverses graph tensors", function()
  local graph = tf.Graph.new()
  local a = tf.placeholder(graph, "float32", { 2 }, "st_a")
  local b = tf.placeholder(graph, "float32", { 2 }, "st_b")
  local rows = tf.stack(graph, { a, b }, 0, "st_rows")
  local columns = tf.stack(graph, { a, b }, 1, "st_columns")
  local matrix = tf.placeholder(graph, "float32", { 2, 3 }, "st_matrix")
  local row_parts = tf.unstack(graph, matrix, 2, 0, "st_row_parts")
  local column_parts = tf.unstack(graph, matrix, 3, 1, "st_column_parts")
  local sliced = tf.slice(graph, matrix, { 1, 1 }, { 1, 2 }, "st_slice")
  local vector = tf.placeholder(graph, "float32", { 4 }, "st_vector")
  local reversed = tf.reverse(graph, vector, { 0 }, "st_reverse")
  local row_reversed = tf.reverse(graph, matrix, { 1 }, "st_row_reverse")

  local session = tf.Session.new(graph)
  local result = session:run({
    [a] = { 1, 2 },
    [b] = { 10, 20 },
    [matrix] = { { 1, 2, 3 }, { 4, 5, 6 } },
    [vector] = { 1, 2, 3, 4 },
  }, { rows, columns, row_parts[1], row_parts[2], column_parts[1],
    column_parts[2], column_parts[3], sliced, reversed, row_reversed })

  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(result[1]:totable()[1][1], 1)
  assert_eq(result[1]:totable()[2][2], 20)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(result[2]:totable()[1][1], 1)
  assert_eq(result[2]:totable()[1][2], 10)
  assert_eq(result[2]:totable()[2][1], 2)
  assert_eq(table.concat(result[3]:shape(), ","), "3")
  assert_eq(result[3]:totable()[1], 1)
  assert_eq(result[4]:totable()[3], 6)
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  assert_eq(result[5]:totable()[1], 1)
  assert_eq(result[5]:totable()[2], 4)
  assert_eq(result[6]:totable()[1], 2)
  assert_eq(result[6]:totable()[2], 5)
  assert_eq(result[7]:totable()[2], 6)
  assert_eq(table.concat(result[8]:shape(), ","), "1,2")
  assert_eq(result[8]:totable()[1][1], 5)
  assert_eq(result[8]:totable()[1][2], 6)
  assert_eq(table.concat(result[9]:totable(), ","), "4,3,2,1")
  assert_eq(result[10]:totable()[1][1], 3)
  assert_eq(result[10]:totable()[2][3], 4)

  assert_error(function() tf.stack(graph, {}, 0, "bad_stack_empty") end,
    "non-empty")
  assert_error(function() tf.stack(graph, { a }, 0.5, "bad_stack_axis") end,
    "axis")
  assert_error(function() tf.unstack(graph, matrix, 0, 0, "bad_unstack") end,
    "positive")
  assert_error(function()
    tf.slice(graph, matrix, {}, { 1, 1 }, "bad_slice_begin")
  end, "matching")
  assert_error(function()
    tf.slice(graph, matrix, { 0, 0 }, { 1 }, "bad_slice_size")
  end, "matching")
  assert_error(function()
    tf.slice(graph, matrix, { 0, 0 }, { -2, 1 }, "bad_slice_negative")
  end, "greater")
  assert_error(function() tf.reverse(graph, vector, {}, "bad_reverse") end,
    "axis")
  assert_error(function()
    tf.reverse(graph, vector, { 0.5 }, "bad_reverse_axis")
  end, "integers")
  session:close()
end)

test("inverts permutations and reverses sequences", function()
  local graph = tf.Graph.new()
  local permutation = tf.placeholder(graph, "int32", { 3 }, "perm_x")
  local inverse = tf.invert_permutation(graph, permutation, "perm_inverse")
  local sequence = tf.placeholder(graph, "float32", { 2, 3, 2 }, "seq_x")
  local lengths = tf.placeholder(graph, "int32", { 2 }, "seq_lengths")
  local reversed = tf.reverse_sequence(graph, sequence, lengths, 1, 0,
    "seq_reverse")
  local session = tf.Session.new(graph)
  local result = session:run({
    [permutation] = { 2, 0, 1 },
    [sequence] = {
      { { 1, 2 }, { 3, 4 }, { 5, 6 } },
      { { 7, 8 }, { 9, 10 }, { 11, 12 } },
    },
    [lengths] = { 2, 3 },
  }, { inverse, reversed })
  assert_eq(result[1]:dtype(), "int32")
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,0")
  assert_eq(table.concat(result[2]:shape(), ","), "2,3,2")
  assert_eq(table.concat(result[2]:totable()[1][1], ","), "3,4")
  assert_eq(table.concat(result[2]:totable()[1][2], ","), "1,2")
  assert_eq(table.concat(result[2]:totable()[2][1], ","), "11,12")
  assert_eq(table.concat(result[2]:totable()[2][3], ","), "7,8")
  assert_error(function()
    tf.reverse_sequence(graph, sequence, lengths, -1, 0, "bad_seq_dim")
  end, "non-negative")
  assert_error(function()
    tf.reverse_sequence(graph, sequence, lengths, 1, 0.5, "bad_batch_dim")
  end, "non-negative")
  session:close()
end)

test("compares values and evaluates logical graph ops", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "int32", { 3 }, "cmp_x")
  local y = tf.placeholder(graph, "int32", { 3 }, "cmp_y")
  local equal = tf.equal(graph, x, y, "cmp_equal")
  local not_equal = tf.not_equal(graph, x, y, "cmp_not_equal")
  local greater = tf.greater(graph, x, y, "cmp_greater")
  local greater_equal = tf.greater_equal(graph, x, y, "cmp_greater_equal")
  local less = tf.less(graph, x, y, "cmp_less")
  local less_equal = tf.less_equal(graph, x, y, "cmp_less_equal")
  local a = tf.placeholder(graph, "bool", { 3 }, "logic_a")
  local b = tf.placeholder(graph, "bool", { 3 }, "logic_b")
  local conjunction = tf.logical_and(graph, a, b, "logic_and")
  local disjunction = tf.logical_or(graph, a, b, "logic_or")
  local exclusive = tf.logical_xor(graph, a, b, "logic_xor")
  local negation = tf.logical_not(graph, a, "logic_not")
  local session = tf.Session.new(graph)
  local result = session:run({
    [x] = { 1, 2, 3 },
    [y] = { 2, 2, 2 },
    [a] = { true, true, false },
    [b] = { true, false, false },
  }, { equal, not_equal, greater, greater_equal, less, less_equal,
    conjunction, disjunction, exclusive, negation })

  local function bits(values)
    local text = {}
    for i, value in ipairs(values) do text[i] = tostring(value) end
    return table.concat(text, ",")
  end
  assert_eq(result[1]:dtype(), "bool")
  assert_eq(bits(result[1]:totable()), "false,true,false")
  assert_eq(bits(result[2]:totable()), "true,false,true")
  assert_eq(bits(result[3]:totable()), "false,false,true")
  assert_eq(bits(result[4]:totable()), "false,true,true")
  assert_eq(bits(result[5]:totable()), "true,false,false")
  assert_eq(bits(result[6]:totable()), "true,true,false")
  assert_eq(bits(result[7]:totable()), "true,false,false")
  assert_eq(bits(result[8]:totable()), "true,true,false")
  assert_eq(bits(result[9]:totable()), "false,true,false")
  assert_eq(bits(result[10]:totable()), "false,false,true")
  session:close()
end)

test("reduces products and boolean tensors and squares differences", function()
  local graph = tf.Graph.new()
  local values = tf.placeholder(graph, "float32", { 2, 3 }, "ext_values")
  local product = tf.reduce_prod(graph, values, { 1 }, "ext_product")
  local expected = tf.placeholder(graph, "float32", { 2, 3 }, "ext_expected")
  local difference = tf.squared_difference(graph, values, expected,
    "ext_difference")
  local flags = tf.placeholder(graph, "bool", { 2, 3 }, "ext_flags")
  local all_rows = tf.reduce_all(graph, flags, { 1 }, "ext_all_rows")
  local any_rows = tf.reduce_any(graph, flags, { 1 }, "ext_any_rows")
  local all_values = tf.reduce_all(graph, flags, { 0, 1 }, "ext_all_values")
  local session = tf.Session.new(graph)
  local result = session:run({
    [values] = { { 1, 2, 3 }, { 4, 5, 6 } },
    [expected] = { { 1, 1, 1 }, { 4, 4, 4 } },
    [flags] = { { true, true, false }, { true, true, true } },
  }, { product, difference, all_rows, any_rows, all_values })

  assert_eq(table.concat(result[1]:totable(), ","), "6,120")
  assert_eq(result[2]:totable()[1][3], 4)
  assert_eq(result[2]:totable()[2][3], 4)
  assert_eq(result[3]:dtype(), "bool")
  assert_eq(result[3]:totable()[1], false)
  assert_eq(result[3]:totable()[2], true)
  assert_eq(result[4]:totable()[1], true)
  assert_eq(result[4]:totable()[2], true)
  assert_eq(result[5]:totable(), false)
  session:close()
end)

test("applies random image flips and adjustments", function()
  local graph = tf.Graph.new()
  local images = tf.ones(graph, { 1, 2, 2, 3 }, "random_image_x", "float32")
  local horizontal = tf.image.random_flip_left_right(graph, images,
    "random_lr", "float32", 1)
  local vertical = tf.image.random_flip_up_down(graph, images, "random_ud",
    "float32", 2)
  local brightness = tf.image.random_brightness(graph, images, 0.1,
    "random_bright", "float32", 3)
  local contrast = tf.image.random_contrast(graph, images, 0.8, 1.2,
    "random_contrast", "float32", 4)
  local saturation = tf.image.random_saturation(graph, images, 0.8, 1.2,
    "random_saturation", "float32", 5)
  local session = tf.Session.new(graph)
  local result = session:run({}, { horizontal, vertical, brightness, contrast,
    saturation })
  for i = 1, #result do
    assert_eq(table.concat(result[i]:shape(), ","), "1,2,2,3")
  end
  session:close()
end)

test("applies random hue, JPEG quality, and crop ops", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 4, 4, 3 }, "jpeg_x", "uint8")
  local float_image = tf.cast(graph, image, "uint8", "float32",
    "float_image")
  local hue = tf.image.random_hue(graph, float_image, 0.1, "hue_x",
    "float32", 1)
  local adjusted = tf.image.adjust_jpeg_quality(graph, image, 80,
    "adjust_jpeg_x")
  local random_jpeg = tf.image.random_jpeg_quality(graph, image, 60, 90,
    "random_jpeg_x", "float32", 2)
  local cropped = tf.image.random_crop(graph, image, 2, 2, "crop_x",
    "uint8", 3)
  local session = tf.Session.new(graph)
  local result = session:run({}, { hue, adjusted, random_jpeg, cropped })
  assert_eq(table.concat(result[1]:shape(), ","), "4,4,3")
  assert_eq(table.concat(result[2]:shape(), ","), "4,4,3")
  assert_eq(table.concat(result[3]:shape(), ","), "4,4,3")
  assert_eq(table.concat(result[4]:shape(), ","), "2,2,3")
  session:close()
end)

test("computes GELU, Swish, Mish, and hard activations", function()
  local graph = tf.Graph.new()
  local x = tf.placeholder(graph, "float32", { 2 }, "activation_x")
  local gelu = tf.nn.gelu(graph, x, "gelu_x")
  local swish = tf.nn.swish(graph, x, "swish_x")
  local mish = tf.nn.mish(graph, x, "mish_x")
  local hard = tf.nn.hard_sigmoid(graph, x, "hard_x")
  local hard_swish = tf.nn.hard_swish(graph, x, "hard_swish_x")
  local session = tf.Session.new(graph)
  local values = session:run({ [x] = { -1, 1 } },
    { gelu, swish, mish, hard, hard_swish })
  assert_true(math.abs(values[1]:totable()[2] - 0.8413447) < 1e-5)
  assert_true(math.abs(values[2]:totable()[2] - 0.7310586) < 1e-5)
  assert_true(math.abs(values[3]:totable()[2] - 0.8650984) < 1e-5)
  assert_true(math.abs(values[4]:totable()[1] - 0.3) < 1e-6)
  assert_true(math.abs(values[4]:totable()[2] - 0.7) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1] + 0.3) < 1e-6)
  assert_true(math.abs(values[5]:totable()[2] - 0.7) < 1e-6)
  session:close()
end)

test("computes bias, L2, CReLU, dropout, and weighted CE", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, { { 1, 2 } }, "bias_value", "float32")
  local bias = tf.constant(graph, { 1, 1 }, "bias_bias", "float32")
  local biased = tf.nn.bias_add(graph, value, bias)
  local squared = tf.constant(graph, { 3, 4 }, "l2_input", "float32")
  local l2 = tf.nn.l2_loss(graph, squared)
  local crelu_input = tf.constant(graph, { -1, 2 }, "crelu_input", "float32")
  local crelu = tf.nn.crelu(graph, crelu_input)
  local dropped = tf.nn.dropout(graph, crelu_input, 0.5,
    { training = false })
  local logits = tf.constant(graph, { 0 }, "wce_logits", "float32")
  local targets = tf.constant(graph, { 1 }, "wce_targets", "float32")
  local wce = tf.nn.weighted_cross_entropy_with_logits(graph, logits, targets,
    2)
  local session = tf.Session.new(graph)
  local values = session:run({}, { biased, l2, crelu, dropped, wce })
  assert_eq(table.concat(values[1]:totable()[1], ","), "2,3")
  assert_true(math.abs(values[2]:totable() - 12.5) < 1e-6)
  assert_eq(table.concat(values[3]:totable(), ","), "0,2,1,0")
  assert_eq(table.concat(values[4]:totable(), ","), "-1,2")
  assert_true(math.abs(values[5]:totable()[1] - 2 * math.log(2)) < 1e-5)
  session:close()
end)

test("computes nn normalization, moments, LRN, lookup, and CE", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 3, 4 }, "nn_vector", "float32")
  local normalized = tf.nn.l2_normalize(graph, vector, { 0 }, "nn_l2")
  local moments = tf.nn.moments(graph,
    tf.constant(graph, { 1, 2, 3 }, "nn_moments", "float32"), { 0 },
    "nn_moments_op")
  local mean, variance = moments[1], moments[2]
  local lrn = tf.nn.lrn(graph,
    tf.constant(graph, { { { { 1, 2, 3 } } } }, "nn_lrn", "float32"),
    "nn_lrn_op")
  local table_input = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "nn_table",
    "float32")
  local lookup = tf.nn.embedding_lookup(graph, table_input,
    tf.constant(graph, { 1, 0 }, "nn_ids", "int32"), "nn_lookup")
  local logits = tf.constant(graph, { { 1, 0 } }, "nn_logits", "float32")
  local labels = tf.constant(graph, { { 1, 0 } }, "nn_labels", "float32")
  local ce = tf.nn.softmax_cross_entropy_with_logits(graph, logits, labels,
    "nn_ce")
  local session = tf.Session.new(graph)
  local values = session:run({}, { normalized, mean, variance, lrn, lookup,
    ce })
  assert_true(math.abs(values[1]:totable()[1] - 0.6) < 1e-5)
  assert_true(math.abs(values[1]:totable()[2] - 0.8) < 1e-5)
  assert_true(math.abs(values[2]:totable() - 2) < 1e-6)
  assert_true(math.abs(values[3]:totable() - 2 / 3) < 1e-6)
  assert_eq(table.concat(values[4]:shape(), ","), "1,1,1,3")
  assert_eq(table.concat(values[5]:totable()[1], ","), "3,4")
  assert_true(math.abs(values[6]:totable()[1] - math.log(1 + math.exp(-1))) <
    1e-5)
  session:close()
end)

test("computes raw convolution and pooling ops", function()
  local graph = tf.Graph.new()
  local image = tf.constant(graph, { { { { 2 } } } }, "nn_image", "float32")
  local filter = tf.constant(graph, { { { { 3 } } } }, "nn_filter",
    "float32")
  local convolved = tf.nn.conv2d(graph, image, filter, 1, "VALID",
    "nn_conv")
  local depthwise = tf.nn.depthwise_conv2d(graph, image, filter, 1, "VALID",
    "nn_depthwise")
  local pointwise = tf.constant(graph, { { { { 1 } } } }, "nn_pointwise",
    "float32")
  local separable = tf.nn.separable_conv2d(graph, image, filter, pointwise,
    1, "VALID", "nn_separable")
  local pooled = tf.constant(graph,
    { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }, "nn_pool", "float32")
  local average = tf.nn.avg_pool(graph, pooled, 2, 2, "VALID", "nn_avg")
  local maximum = tf.nn.max_pool(graph, pooled, 2, 2, "VALID", "nn_max")
  local session = tf.Session.new(graph)
  local values = session:run({}, { convolved, depthwise, separable, average,
    maximum })
  assert_true(math.abs(values[1]:totable()[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(values[2]:totable()[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(values[3]:totable()[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(values[4]:totable()[1][1][1][1] - 2.5) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1][1][1][1] - 4) < 1e-6)
  session:close()
end)

test("computes nn loss and normalization helpers", function()
  local graph = tf.Graph.new()
  local logits = tf.constant(graph, { 0 }, "loss_logits", "float32")
  local labels = tf.constant(graph, { 1 }, "loss_labels", "float32")
  local sigmoid_ce = tf.nn.sigmoid_cross_entropy_with_logits(graph, logits,
    labels)
  local sparse_logits = tf.constant(graph, { { 1, 0 } }, "sparse_logits",
    "float32")
  local sparse_labels = tf.constant(graph, { 0 }, "sparse_labels", "int32")
  local sparse_ce = tf.nn.sparse_softmax_cross_entropy_with_logits(graph,
    sparse_logits, sparse_labels)
  local poisson = tf.nn.log_poisson_loss(graph, logits,
    tf.constant(graph, { 0 }, "poisson_target", "float32"))
  local average = tf.nn.compute_average_loss(graph,
    tf.constant(graph, { 1, 2, 3 }, "loss_values", "float32"), 3)
  local normalized = tf.nn.batch_normalization(graph,
    tf.constant(graph, { 1, 2 }, "bn_input", "float32"),
    tf.constant(graph, 1, "bn_mean", "float32"),
    tf.constant(graph, 1, "bn_variance", "float32"),
    tf.constant(graph, 0, "bn_offset", "float32"),
    tf.constant(graph, 1, "bn_scale", "float32"))
  local session = tf.Session.new(graph)
  local values = session:run({}, { sigmoid_ce, sparse_ce, poisson, average,
    normalized })
  assert_true(math.abs(values[1]:totable()[1] - math.log(2)) < 1e-5)
  assert_true(math.abs(values[2]:totable()[1] - math.log(1 + math.exp(-1))) <
    1e-5)
  assert_true(math.abs(values[3]:totable()[1] - 1) < 1e-5)
  assert_true(math.abs(values[4]:totable() - 2) < 1e-6)
  assert_true(math.abs(values[5]:totable()[1]) < 1e-4)
  assert_true(math.abs(values[5]:totable()[2] - 1) < 1e-3)
  session:close()
end)

test("computes nextafter, xlog1py, lbeta, and monotonic checks", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, 1, "math_one", "float32")
  local two = tf.constant(graph, 2, "math_two", "float32")
  local next_value = tf.nextafter(graph, one, two, "math_next")
  local xlog1py = tf.xlog1py(graph, one,
    tf.constant(graph, 0, "math_zero", "float32"), "math_xlog1py")
  local lbeta = tf.lbeta(graph, one, one, "math_lbeta")
  local increasing = tf.is_non_decreasing(graph,
    tf.constant(graph, { 1, 2, 2 }, "math_nondecreasing", "float32"),
    "math_nondecreasing_op")
  local strict = tf.is_strictly_increasing(graph,
    tf.constant(graph, { 1, 2, 3 }, "math_strict", "float32"),
    "math_strict_op")
  local not_strict = tf.is_strictly_increasing(graph,
    tf.constant(graph, { 1, 1 }, "math_flat", "float32"),
    "math_flat_op")
  local session = tf.Session.new(graph)
  local values = session:run({}, { next_value, xlog1py, lbeta, increasing,
    strict, not_strict })
  assert_true(values[1]:totable() > 1)
  assert_true(math.abs(values[2]:totable()) < 1e-6)
  assert_true(math.abs(values[3]:totable()) < 1e-6)
  assert_eq(values[4]:totable(), true)
  assert_eq(values[5]:totable(), true)
  assert_eq(values[6]:totable(), false)
  session:close()
end)

test("computes log sigmoid", function()
  local graph = tf.Graph.new()
  local value = tf.nn.log_sigmoid(graph,
    tf.constant(graph, { 0 }, "log_sigmoid_x", "float32"), "log_sigmoid_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { value })[1]:totable()
  assert_true(math.abs(result[1] + math.log(2)) < 1e-6)
  session:close()
end)

test("computes spectrogram, dB, mel, and MFCC transforms", function()
  local graph = tf.Graph.new()
  local audio = tf.constant(graph, {
    { 1 }, { 2 }, { 3 }, { 4 }, { 5 }, { 6 }, { 7 }, { 8 },
  }, "signal_x", "float32")
  local spectrogram = tf.signal.spectrogram(graph, audio, 4, 2)
  local power = tf.signal.power_to_db(graph,
    tf.constant(graph, 10, "power_x", "float32"), 1)
  local amplitude = tf.signal.amplitude_to_db(graph,
    tf.constant(graph, 10, "amplitude_x", "float32"), 1)
  local log_mel = tf.signal.log_mel_spectrogram(graph, spectrogram, 3, 8000,
    0, 4000)
  local mfccs = tf.signal.mfccs(graph, spectrogram, 3, 2, 8000, 0, 4000)
  local session = tf.Session.new(graph)
  local values = session:run({}, { spectrogram, power, amplitude, log_mel,
    mfccs })
  assert_eq(table.concat(values[1]:shape(), ","), "1,3,3")
  assert_true(math.abs(values[2]:totable() - 10) < 1e-5)
  assert_true(math.abs(values[3]:totable() - 20) < 1e-5)
  assert_eq(table.concat(values[4]:shape(), ","), "3,3")
  assert_eq(table.concat(values[5]:shape(), ","), "3,2")
  session:close()
end)

test("quantizes and fake-quantizes tensors", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 0.5, 1 }, "quant_x", "float32")
  local low = tf.constant(graph, 0, "quant_min", "float32")
  local high = tf.constant(graph, 1, "quant_max", "float32")
  local quantized = tf.quantize(graph, values, low, high)
  local restored = tf.dequantize(graph, quantized[1], quantized[2],
    quantized[3])
  local fake_args = tf.fake_quant_with_min_max_args(graph, values,
    "fake_args", { min = 0, max = 1 })
  local fake_vars = tf.fake_quant_with_min_max_vars(graph, values, low, high)
  local per_channel = tf.fake_quant_with_min_max_vars_per_channel(graph,
    tf.constant(graph, { 1, 1 }, "per_channel_x", "float32"),
    tf.constant(graph, { 0, 0 }, "per_channel_min", "float32"),
    tf.constant(graph, { 1, 1 }, "per_channel_max", "float32"))
  local session = tf.Session.new(graph)
  local result = session:run({}, { restored, fake_args, fake_vars,
    per_channel })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_true(math.abs(result[1]:totable()[2] - 0.5) < 0.01)
  assert_true(math.abs(result[2]:totable()[3] - 1) < 0.01)
  assert_true(math.abs(result[3]:totable()[2] - 0.5) < 0.01)
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  session:close()
end)

test("runs debugging assertions", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, 1, "assert_one", "float32")
  local two = tf.constant(graph, 2, "assert_two", "float32")
  local targets = {
    tf.debugging.assert_equal(graph, one, one),
    tf.debugging.assert_near(graph, one, one, 1e-5),
    tf.debugging.assert_positive(graph, one),
    tf.debugging.assert_non_negative(graph, one),
    tf.debugging.assert_less(graph, one, two),
  }
  local session = tf.Session.new(graph)
  session:run({}, {}, targets)
  session:close()

  local bad_graph = tf.Graph.new()
  local bad = tf.debugging.assert_equal(bad_graph,
    tf.constant(bad_graph, 1, "bad_one", "float32"),
    tf.constant(bad_graph, 2, "bad_two", "float32"))
  local bad_session = tf.Session.new(bad_graph)
  assert_error(function() bad_session:run({}, {}, { bad }) end, "assert")
  bad_session:close()
end)

test("validates assertion static and runtime checks", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, 1, "assert_static_one", "float32")
  local two = tf.constant(graph, 2, "assert_static_two", "float32")
  local matrix = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "assert_matrix",
    "float32")
  local targets = {
    tf.debugging.assert_greater(graph, two, one),
    tf.debugging.assert_less_equal(graph, one, one),
  }
  assert_eq(tf.debugging.assert_rank(graph, matrix, 2), matrix)
  assert_eq(tf.debugging.assert_shapes(graph, matrix, { 2, 2 }), matrix)
  local integers = tf.constant(graph, { 1, 2 }, "assert_integers", "int32")
  assert_eq(tf.debugging.assert_integer(graph, integers), integers)
  local session = tf.Session.new(graph)
  session:run({}, {}, targets)
  session:close()

  assert_error(function()
    tf.debugging.assert_rank(graph, matrix, 1)
  end, "rank")
  assert_error(function()
    tf.debugging.assert_shapes(graph, matrix, { 2, 3 })
  end, "dimension")
  assert_error(function()
    tf.debugging.assert_integer(graph, matrix)
  end, "integer")
end)

test("computes raw 1-D and 3-D convolution and pooling", function()
  local graph = tf.Graph.new()
  local sequence = tf.ones(graph, { 1, 3, 1 }, "raw_seq", "float32")
  local filter1 = tf.ones(graph, { 1, 2, 1, 1 }, "raw_filter1", "float32")
  local conv1 = tf.nn.conv1d(graph, sequence, filter1, 1, "VALID", "raw_conv1")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "raw_volume", "float32")
  local filter3 = tf.ones(graph, { 1, 1, 1, 1, 1 }, "raw_filter3", "float32")
  local conv3 = tf.nn.conv3d(graph, volume, filter3, 1, "SAME", "raw_conv3")
  local transposed = tf.nn.conv3d_transpose(graph, volume, filter3,
    { 1, 2, 2, 2, 1 }, 1, "SAME", "raw_conv3_t")
  local maximum = tf.nn.max_pool3d(graph, volume, 2, 2, "VALID", "raw_max3")
  local average = tf.nn.avg_pool3d(graph, volume, 2, 2, "VALID", "raw_avg3")
  local session = tf.Session.new(graph)
  local result = session:run({}, { conv1, conv3, transposed, maximum,
    average })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1,1")
  session:close()
end)

test("computes Unicode scripts, offsets, and segment joins", function()
  local graph = tf.Graph.new()
  local scripts = tf.unicode_script(graph,
    tf.constant(graph, { 65, 48 }, "script_codes", "int32"), "script_op")
  local decoded = tf.unicode_decode_with_offsets(graph,
    tf.constant(graph, { "ab" }, "offset_text", "string"), "offset_op")
  local joined = tf.unsorted_segment_join(graph,
    tf.constant(graph, { "a", "b", "c" }, "join_inputs", "string"),
    tf.constant(graph, { 0, 1, 0 }, "join_segments", "int32"), 2, "-",
    "join_op")
  local session = tf.Session.new(graph)
  local values = session:run({}, { scripts, decoded[2], decoded[3], joined })
  assert_eq(table.concat(values[1]:shape(), ","), "2")
  assert_eq(table.concat(values[2]:totable(), ","), "97,98")
  assert_eq(table.concat(values[3]:totable(), ","), "0,1")
  assert_eq(table.concat(values[4]:totable(), ","), "a-c,b")
  session:close()
end)

test("computes stateless binomial, truncated, and shuffle", function()
  local graph = tf.Graph.new()
  local binomial = tf.stateless_random_binomial(graph, { 2 }, { 1, 2 },
    tf.constant(graph, 10, "binom_counts", "float32"),
    tf.constant(graph, 0.5, "binom_probs", "float32"), "binom_op")
  local truncated = tf.stateless_truncated_normal(graph, { 2 }, { 3, 4 },
    "trunc_op")
  local shuffled = tf.stateless_shuffle(graph,
    tf.constant(graph, { 1, 2, 3 }, "shuffle_x", "float32"), 1, 2, "shuffle_op")
  local session = tf.Session.new(graph)
  local values = session:run({}, { binomial, truncated, shuffled })
  local counts = values[1]:totable()
  assert_eq(#counts, 2)
  assert_true(counts[1] >= 0 and counts[1] <= 10)
  assert_eq(table.concat(values[2]:shape(), ","), "2")
  assert_eq(table.concat(values[3]:shape(), ","), "3")
  session:close()
end)

test("computes convolution backprop and argmax pooling", function()
  local graph = tf.Graph.new()
  local gradient = tf.ones(graph, { 1, 2, 2, 1 }, "bp_gradient", "float32")
  local filter = tf.ones(graph, { 1, 1, 1, 1 }, "bp_filter", "float32")
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "bp_input", "float32")
  local input_grad = tf.nn.conv2d_backprop_input(graph, { 1, 2, 2, 1 },
    filter, gradient, 1, "SAME", "bp_input_op")
  local filter_grad = tf.nn.conv2d_backprop_filter(graph, input, { 1, 1, 1, 1 },
    gradient, 1, "SAME", "bp_filter_op")
  local depthwise_grad = tf.nn.depthwise_conv2d_backprop_input(graph,
    { 1, 2, 2, 1 }, filter, gradient, 1, "SAME", "bp_depth_input_op")
  local depthwise_filter = tf.nn.depthwise_conv2d_backprop_filter(graph, input,
    { 1, 1, 1, 1 }, gradient, 1, "SAME", "bp_depth_filter_op")
  local pooled = tf.nn.max_pool_with_argmax(graph, input, 2, 2, "VALID",
    "bp_pool_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { input_grad, filter_grad, depthwise_grad,
    depthwise_filter, pooled[1], pooled[2] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[6]:shape(), ","), "1,1,1,1")
  session:close()
end)

test("computes convolution and pooling gradients", function()
  local graph = tf.Graph.new()
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "grad_volume", "float32")
  local small_volume = tf.ones(graph, { 1, 1, 1, 1, 1 }, "grad_small_volume",
    "float32")
  local conv_filter = tf.nn.conv3d_backprop_filter(graph, volume,
    { 1, 1, 1, 1, 1 }, volume, 1, "SAME", "grad_conv_filter")
  local avg3 = tf.nn.avg_pool3d_grad(graph, { 1, 2, 2, 2, 1 },
    small_volume, 2, 2, "VALID", "grad_avg3")
  local max3 = tf.nn.max_pool3d_grad(graph, volume, small_volume,
    small_volume, 2, 2, "VALID", "grad_max3")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "grad_image", "float32")
  local small_image = tf.ones(graph, { 1, 1, 1, 1 }, "grad_small_image",
    "float32")
  local avg2 = tf.nn.avg_pool_grad(graph, { 1, 2, 2, 1 }, small_image, 2, 2,
    "VALID", "grad_avg2")
  local max2 = tf.nn.max_pool_grad(graph, image, small_image, small_image, 2,
    2, "VALID", "grad_max2")
  local session = tf.Session.new(graph)
  local result = session:run({}, { conv_filter, avg3, max3, avg2, max2 })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("computes fused batch normalization and gradients", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "fused_x", "float32")
  local scale = tf.ones(graph, { 1 }, "fused_scale", "float32")
  local offset = tf.zeros(graph, { 1 }, "fused_offset", "float32")
  local mean = tf.zeros(graph, { 1 }, "fused_mean", "float32")
  local variance = tf.ones(graph, { 1 }, "fused_variance", "float32")
  local fused = tf.nn.fused_batch_norm(graph, input, scale, offset, mean,
    variance, "fused_op")
  local fused3 = tf.nn.fused_batch_norm_v3(graph, input, scale, offset, mean,
    variance, "fused3_op")
  local grad = tf.nn.fused_batch_norm_grad(graph, input, input, scale, mean,
    variance, "fused_grad_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { fused[1], fused3[1], grad[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("computes CTC and sampled softmax losses", function()
  local graph = tf.Graph.new()
  local ctc_inputs = tf.ones(graph, { 2, 1, 3 }, "ctc_inputs", "float32")
  local indices = tf.constant(graph, { { 0, 0 } }, "ctc_indices", "int64")
  local values = tf.constant(graph, { 1 }, "ctc_values", "int32")
  local lengths = tf.constant(graph, { 2 }, "ctc_lengths", "int32")
  local ctc = tf.nn.ctc_loss(graph, ctc_inputs, indices, values, lengths,
    "ctc_op")
  local greedy = tf.nn.ctc_greedy_decoder(graph, ctc_inputs, lengths,
    "ctc_greedy")
  local beam = tf.nn.ctc_beam_search_decoder(graph, ctc_inputs, lengths, 1, 1,
    "ctc_beam")
  local nce_inputs = tf.ones(graph, { 1, 2 }, "nce_inputs", "float32")
  local nce_weights = tf.ones(graph, { 3, 2 }, "nce_weights", "float32")
  local nce_biases = tf.zeros(graph, { 3 }, "nce_biases", "float32")
  local nce_labels = tf.constant(graph, { { 0 } }, "nce_labels", "int32")
  local nce = tf.nn.nce_loss(graph, nce_inputs, nce_weights, nce_biases,
    nce_labels, 1, "nce_op")
  local sampled = tf.nn.sampled_softmax_loss(graph, nce_inputs, nce_weights,
    nce_biases, nce_labels, 1, "sampled_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { ctc[1], greedy[1], beam[1], nce, sampled })
  assert_eq(table.concat(result[1]:shape(), ","), "1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2")
  assert_eq(#result[3]:shape(), 2)
  assert_eq(table.concat(result[4]:shape(), ","), "")
  assert_eq(table.concat(result[5]:shape(), ","), "")
  session:close()
end)

test("builds complex tensors and operations", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { 1, 3 }, "complex_real", "float32")
  local imaginary = tf.constant(graph, { 2, 4 }, "complex_imag", "float32")
  local value = tf.complex_tensor(graph, real, imaginary, "complex_op")
  local conjugate = tf.conj(graph, value, "complex_conj")
  local magnitude = tf.complex_abs(graph, value, "complex_abs_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { tf.real(graph, value, "complex_re"),
    tf.imag(graph, value, "complex_im"), tf.imag(graph, conjugate,
      "complex_conj_im"), magnitude })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2,4")
  assert_eq(table.concat(result[3]:totable(), ","), "-2,-4")
  assert_true(math.abs(result[4]:totable()[1] - math.sqrt(5)) < 1e-5)
  session:close()
end)

test("computes bitwise operations", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { 6 }, "bit_a", "int32")
  local b = tf.constant(graph, { 3 }, "bit_b", "int32")
  local and_op = tf.bitwise_and(graph, a, b, "bit_and")
  local or_op = tf.bitwise_or(graph, a, b, "bit_or")
  local xor_op = tf.bitwise_xor(graph, a, b, "bit_xor")
  local invert = tf.invert(graph, tf.constant(graph, { 0 }, "bit_zero",
    "int32"), "bit_invert")
  local shift = tf.left_shift(graph, tf.constant(graph, { 1 }, "bit_one",
    "int32"), tf.constant(graph, { 2 }, "bit_two", "int32"), "bit_shift")
  local session = tf.Session.new(graph)
  local result = session:run({}, { and_op, or_op, xor_op, invert, shift })
  assert_eq(result[1]:totable()[1], 2)
  assert_eq(result[2]:totable()[1], 7)
  assert_eq(result[3]:totable()[1], 5)
  assert_eq(result[4]:totable()[1], -1)
  assert_eq(result[5]:totable()[1], 4)
  session:close()
end)

test("computes integer division variants", function()
  local graph = tf.Graph.new()
  local seven = tf.constant(graph, { 7 }, "div_seven", "int32")
  local minus_seven = tf.constant(graph, { -7 }, "div_minus_seven", "int32")
  local two = tf.constant(graph, { 2 }, "div_two", "int32")
  local floor_div = tf.floor_div(graph, seven, two, "div_floor")
  local truncate_div = tf.truncate_div(graph, minus_seven, two, "div_truncate")
  local truncate_mod = tf.truncate_mod(graph, minus_seven, two, "div_mod")
  local session = tf.Session.new(graph)
  local result = session:run({}, { floor_div, truncate_div, truncate_mod })
  assert_eq(result[1]:totable()[1], 3)
  assert_eq(result[2]:totable()[1], -3)
  assert_eq(result[3]:totable()[1], -1)
  session:close()
end)

test("computes bias add and leaky/selu gradients", function()
  local graph = tf.Graph.new()
  local matrix = tf.ones(graph, { 2, 3 }, "bias_grad_x", "float32")
  local bias_grad = tf.bias_add_grad(graph, matrix, "bias_grad_op")
  local one = tf.constant(graph, { 1 }, "lrelu_grad_g", "float32")
  local positive = tf.constant(graph, { 1 }, "lrelu_grad_p", "float32")
  local negative = tf.constant(graph, { -1 }, "lrelu_grad_n", "float32")
  local leaky_pos = tf.leaky_relu_grad(graph, one, positive, "lrelu_grad_pos",
    "float32", 0.1)
  local leaky_neg = tf.leaky_relu_grad(graph, one, negative, "lrelu_grad_neg",
    "float32", 0.1)
  local selu = tf.selu_grad(graph, one, positive, "selu_grad_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { bias_grad, leaky_pos, leaky_neg, selu })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 0.1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 1.0507009) < 1e-5)
  session:close()
end)

test("extracts JPEG shape from encoded image", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 2, 2, 3 }, "jpeg_shape_x", "uint8")
  local encoded = tf.image.encode_jpeg(graph, image, "jpeg_shape_enc")
  local shape = tf.image.extract_jpeg_shape(graph, encoded, "jpeg_shape_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { shape })
  assert_eq(table.concat(result[1]:totable(), ","), "2,2,3")
  session:close()
end)

test("decodes and crops JPEG windows", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 2, 2, 3 }, "crop_jpeg_x", "uint8")
  local encoded = tf.image.encode_jpeg(graph, image, "crop_jpeg_enc")
  local cropped = tf.image.decode_and_crop_jpeg(graph, encoded,
    { 0, 0, 1, 1 }, "crop_jpeg_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { cropped })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,3")
  session:close()
end)

test("hashes strings into buckets", function()
  local graph = tf.Graph.new()
  local text = tf.constant(graph, { "a", "b" }, "hash_bucket_text", "string")
  local hashed = tf.string_to_hash_bucket(graph, text, 10, "hash_bucket_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { hashed })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  local values = result[1]:totable()
  assert_true(values[1] >= 0 and values[1] < 10)
  assert_true(values[2] >= 0 and values[2] < 10)
  session:close()
end)

test("serializes and parses tensors", function()
  local graph = tf.Graph.new()
  local value = tf.constant(graph, { 1, 2 }, "tensor_io_value", "float32")
  local serialized = tf.io.serialize_tensor(graph, value, "tensor_io_ser")
  local parsed = tf.io.parse_tensor(graph, serialized, "tensor_io_parse",
    "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { parsed })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2")
  session:close()
end)

test("supports bitcast, approximate equality, identity_n, and prevent_gradient", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "utility_one", "float32")
  local bits = tf.bitcast(graph, one, "int32", "utility_bitcast")
  local near = tf.approximate_equal(graph, one,
    tf.constant(graph, { 1.000001 }, "utility_near", "float32"),
    "utility_equal", 1e-4)
  local identity = tf.identity_n(graph, { one,
    tf.constant(graph, { 2 }, "utility_two", "float32") }, "utility_identity")
  local prevented = tf.prevent_gradient(graph, one, "stop", "utility_prevent")
  local session = tf.Session.new(graph)
  local result = session:run({}, { bits, near, identity[1], identity[2],
    prevented })
  assert_eq(result[1]:totable()[1], 1065353216)
  assert_eq(result[2]:totable()[1], true)
  assert_true(math.abs(result[3]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("computes matrix determinant and symmetric eigendecomposition", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "eigh_x",
    "float64")
  local determinant = tf.matrix_determinant(graph, matrix,
    "eigh_determinant")
  local decomposition = tf.eigh(graph, matrix, "eigh_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { determinant, decomposition[1],
    decomposition[2] })
  assert_true(math.abs(result[1]:totable() - 6) < 1e-6)
  assert_eq(table.concat(result[2]:totable(), ","), "2,3")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2")
  session:close()
end)

test("computes symmetric eigenvalues only", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "eigvalsh_x",
    "float64")
  local values = tf.eigvalsh(graph, matrix, "eigvalsh_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { values })
  assert_eq(table.concat(result[1]:totable(), ","), "2,3")
  session:close()
end)

test("solves banded triangular systems", function()
  local graph = tf.Graph.new()
  local matrix = tf.constant(graph, { { 2, 4 }, { 0, 1 } }, "banded_x",
    "float64")
  local rhs = tf.constant(graph, { { 2 }, { 8 } }, "banded_rhs", "float64")
  local solved = tf.banded_triangular_solve(graph, matrix, rhs, "banded_op",
    "float64")
  local session = tf.Session.new(graph)
  local result = session:run({}, { solved })
  local values = result[1]:totable()
  assert_true(math.abs(values[1][1] - 1) < 1e-6)
  assert_true(math.abs(values[2][1] - 1.75) < 1e-6)
  session:close()
end)

test("computes resize gradients", function()
  local graph = tf.Graph.new()
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "resize_grad_small",
    "float32")
  local original = tf.ones(graph, { 1, 2, 2, 1 }, "resize_grad_original",
    "float32")
  local bilinear = tf.image.resize_bilinear_grad(graph, small, original,
    "resize_grad_bilinear")
  local nearest = tf.image.resize_nearest_neighbor_grad(graph, small,
    { 2, 2 }, "resize_grad_nearest")
  local session = tf.Session.new(graph)
  local result = session:run({}, { bilinear, nearest })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("computes crop-and-resize gradients", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "crop_grad_image", "float32")
  local boxes = tf.constant(graph, { { 0, 0, 1, 1 } }, "crop_grad_boxes",
    "float32")
  local box_ind = tf.constant(graph, { 0 }, "crop_grad_ind", "int32")
  local crop = tf.image.crop_and_resize(graph, image, boxes, box_ind,
    { 1, 1 }, "crop_grad_crop")
  local grads = tf.ones(graph, { 1, 1, 1, 1 }, "crop_grad_grads", "float32")
  local grad_image = tf.image.crop_and_resize_grad_image(graph, grads, boxes,
    box_ind, { 1, 2, 2, 1 }, "crop_grad_img")
  local grad_boxes = tf.image.crop_and_resize_grad_boxes(graph, grads, image,
    boxes, box_ind, "crop_grad_box")
  local session = tf.Session.new(graph)
  local result = session:run({}, { crop, grad_image, grad_boxes })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,4")
  session:close()
end)

test("builds transposed and top-level conv2d ops", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "conv_t_x", "float32")
  local filter = tf.ones(graph, { 2, 2, 1, 1 }, "conv_t_filter", "float32")
  local transposed = tf.conv2d_transpose(graph, input, filter,
    { 1, 4, 4, 1 }, 2, "SAME", "conv_t_op")
  local convolved = tf.conv2d(graph, input, filter, 1, "SAME", "conv_t_plain")
  local depthwise_filter = tf.ones(graph, { 2, 2, 1, 1 }, "conv_t_dw_filter",
    "float32")
  local depthwise = tf.depthwise_conv2d(graph, input, depthwise_filter, 1,
    "SAME", "conv_t_dw")
  local session = tf.Session.new(graph)
  local result = session:run({}, { transposed, convolved, depthwise })
  assert_eq(table.concat(result[1]:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("computes Cholesky and max-pool second-order gradients", function()
  local graph = tf.Graph.new()
  local identity = tf.eye(graph, 2, "chol_grad_eye", "float32")
  local cholesky_grad = tf.cholesky_grad(graph, identity, identity,
    "chol_grad_op")
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "pool_gg_small", "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "pool_gg_x", "float32")
  local pool_grad_grad = tf.nn.max_pool_grad_grad(graph, image, small, image,
    2, 2, "VALID", "pool_gg_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { cholesky_grad, pool_grad_grad })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,1")
  session:close()
end)

test("computes 3-D and V2 max-pool second-order gradients", function()
  local graph = tf.Graph.new()
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "pool_gg2_small", "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "pool_gg2_x", "float32")
  local v2 = tf.nn.max_pool_grad_grad_v2(graph, image, small, image,
    { 1, 2, 2, 1 }, { 1, 2, 2, 1 }, "VALID", "pool_gg2_v2")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "pool_gg3_x", "float32")
  local small_volume = tf.ones(graph, { 1, 1, 1, 1, 1 }, "pool_gg3_small",
    "float32")
  local v3 = tf.nn.max_pool3d_grad_grad(graph, volume, small_volume, volume,
    2, 2, "VALID", "pool_gg3_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { v2, v3 })
  assert_eq(#result[1]:shape(), 4)
  assert_eq(#result[2]:shape(), 5)
  session:close()
end)

test("exposes top-level activation aliases", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0, 0 }, "top_act_zero", "float32")
  local mixed = tf.constant(graph, { -1, 2 }, "top_act_mixed", "float32")
  local large = tf.constant(graph, { -1, 7 }, "top_act_large", "float32")
  local softmax = tf.softmax(graph, zero, "top_act_softmax")
  local log_softmax = tf.log_softmax(graph, zero, "top_act_log_softmax")
  local relu = tf.relu(graph, mixed, "top_act_relu")
  local relu6 = tf.relu6(graph, large, "top_act_relu6")
  local elu = tf.elu(graph, zero, "top_act_elu")
  local session = tf.Session.new(graph)
  local result = session:run({}, { softmax, log_softmax, relu, relu6, elu })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] + math.log(2)) < 1e-5)
  assert_eq(table.concat(result[3]:totable(), ","), "0,2")
  assert_eq(table.concat(result[4]:totable(), ","), "0,6")
  assert_true(math.abs(result[5]:totable()[1]) < 1e-6)
  session:close()
end)

test("exposes additional top-level nn aliases", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "top_nn_zero", "float32")
  local pair = tf.constant(graph, { 3, 4 }, "top_nn_pair", "float32")
  local selu = tf.selu(graph, zero, "top_nn_selu")
  local gelu = tf.gelu(graph, zero, "top_nn_gelu")
  local softplus = tf.softplus(graph, zero, "top_nn_softplus")
  local dropout = tf.dropout(graph, zero, 0.5, "top_nn_dropout", { seed = 1 })
  local l2 = tf.l2_loss(graph, pair, "top_nn_l2")
  local session = tf.Session.new(graph)
  local result = session:run({}, { selu, gelu, softplus, dropout, l2 })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - math.log(2)) < 1e-5)
  assert_eq(table.concat(result[4]:shape(), ","), "1")
  assert_true(math.abs(result[5]:totable() - 12.5) < 1e-6)
  session:close()
end)

test("exposes nn structural aliases at top level", function()
  local graph = tf.Graph.new()
  local matrix = tf.ones(graph, { 2, 2 }, "top_nn2_matrix", "float32")
  local bias = tf.constant(graph, { 1, 2 }, "top_nn2_bias", "float32")
  local added = tf.bias_add(graph, matrix, bias, "top_nn2_add")
  local moments = tf.moments(graph, matrix, { 0 }, "top_nn2_moments")
  local volume = tf.ones(graph, { 1, 2, 2, 1 }, "top_nn2_volume", "float32")
  local normalized = tf.lrn(graph, volume, "top_nn2_lrn", "float32")
  local embedding = tf.embedding_lookup(graph,
    tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "top_nn2_table", "float32"),
    tf.constant(graph, { 0 }, "top_nn2_ids", "int32"), "top_nn2_lookup")
  local crelu = tf.crelu(graph, matrix, "top_nn2_crelu")
  local session = tf.Session.new(graph)
  local result = session:run({}, { added, moments[1], normalized, embedding,
    crelu })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2")
  assert_eq(table.concat(result[5]:shape(), ","), "2,4")
  session:close()
end)

test("exposes nn loss aliases at top level", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "top_loss_zero", "float32")
  local one = tf.constant(graph, { 1 }, "top_loss_one", "float32")
  local logits = tf.constant(graph, { { 0, 0 } }, "top_loss_logits",
    "float32")
  local one_hot = tf.constant(graph, { { 1, 0 } }, "top_loss_one_hot",
    "float32")
  local sparse = tf.constant(graph, { 0 }, "top_loss_sparse", "int32")
  local log_sigmoid = tf.log_sigmoid(graph, zero, "top_loss_ls")
  local sigmoid = tf.sigmoid_cross_entropy_with_logits(graph, zero, one,
    "top_loss_sce")
  local softmax = tf.softmax_cross_entropy_with_logits(graph, logits, one_hot,
    "top_loss_smce")
  local sparse_softmax = tf.sparse_softmax_cross_entropy_with_logits(graph,
    logits, sparse, "top_loss_sparse_ce")
  local weighted = tf.weighted_cross_entropy_with_logits(graph, zero, one,
    one, "top_loss_weighted")
  local session = tf.Session.new(graph)
  local result = session:run({}, { log_sigmoid, sigmoid, softmax,
    sparse_softmax, weighted })
  local expected = math.log(2)
  assert_true(math.abs(result[1]:totable()[1] + expected) < 1e-5)
  assert_true(math.abs(result[2]:totable()[1] - expected) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1] - expected) < 1e-5)
  assert_true(math.abs(result[4]:totable()[1] - expected) < 1e-5)
  assert_true(math.abs(result[5]:totable()[1] - expected) < 1e-5)
  session:close()
end)

test("exposes sigmoid-family aliases at top level", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "top_sig_zero", "float32")
  local negative = tf.constant(graph, { -1 }, "top_sig_neg", "float32")
  local one = tf.constant(graph, { 1 }, "top_sig_one", "float32")
  local sigmoid = tf.sigmoid(graph, zero, "top_sig_op")
  local tanh = tf.tanh(graph, zero, "top_sig_tanh")
  local leaky = tf.leaky_relu(graph, negative, "top_sig_leaky", "float32", 0.1)
  local softsign = tf.softsign(graph, one, "top_sig_softsign")
  local hard = tf.hard_sigmoid(graph, zero, "top_sig_hard")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sigmoid, tanh, leaky, softsign, hard })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] + 0.1) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 0.5) < 1e-6)
  session:close()
end)

test("exposes pooling aliases at top level", function()
  local graph = tf.Graph.new()
  local image = tf.ones(graph, { 1, 4, 4, 1 }, "top_pool_x", "float32")
  local average = tf.avg_pool(graph, image, 2, 2, "VALID", "top_pool_avg")
  local maximum = tf.max_pool(graph, image, 2, 2, "VALID", "top_pool_max")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "top_pool_vol", "float32")
  local average3 = tf.avg_pool3d(graph, volume, 2, 2, "VALID", "top_pool_avg3")
  local maximum3 = tf.max_pool3d(graph, volume, 2, 2, "VALID", "top_pool_max3")
  local argmax = tf.max_pool_with_argmax(graph, image, 2, 2, "VALID",
    "top_pool_argmax")
  local session = tf.Session.new(graph)
  local result = session:run({}, { average, maximum, average3, maximum3,
    argmax[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("exposes convolution and sampled-loss aliases at top level", function()
  local graph = tf.Graph.new()
  local sequence = tf.ones(graph, { 1, 3, 1 }, "top_conv1_seq", "float32")
  local filter1 = tf.ones(graph, { 1, 2, 1, 1 }, "top_conv1_filter", "float32")
  local conv1 = tf.conv1d(graph, sequence, filter1, 1, "VALID", "top_conv1")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "top_conv3_vol", "float32")
  local filter3 = tf.ones(graph, { 1, 1, 1, 1, 1 }, "top_conv3_filter", "float32")
  local conv3 = tf.conv3d(graph, volume, filter3, 1, "SAME", "top_conv3")
  local image = tf.constant(graph, { { { { 2 } } } }, "top_sep_x", "float32")
  local filter = tf.constant(graph, { { { { 3 } } } }, "top_sep_f",
    "float32")
  local pointwise = tf.constant(graph, { { { { 1 } } } }, "top_sep_p",
    "float32")
  local separable = tf.separable_conv2d(graph, image, filter, pointwise, 1,
    "VALID", "top_sep")
  local ctc_inputs = tf.ones(graph, { 2, 1, 3 }, "top_ctc_inputs", "float32")
  local indices = tf.constant(graph, { { 0, 0 } }, "top_ctc_indices", "int64")
  local values = tf.constant(graph, { 1 }, "top_ctc_values", "int32")
  local lengths = tf.constant(graph, { 2 }, "top_ctc_lengths", "int32")
  local ctc = tf.ctc_loss(graph, ctc_inputs, indices, values, lengths,
    "top_ctc")
  local nce_inputs = tf.ones(graph, { 1, 2 }, "top_nce_x", "float32")
  local nce_weights = tf.ones(graph, { 3, 2 }, "top_nce_w", "float32")
  local nce_biases = tf.zeros(graph, { 3 }, "top_nce_b", "float32")
  local nce_labels = tf.constant(graph, { { 0 } }, "top_nce_l", "int32")
  local nce = tf.nce_loss(graph, nce_inputs, nce_weights, nce_biases,
    nce_labels, 1, "top_nce")
  local session = tf.Session.new(graph)
  local result = session:run({}, { conv1, conv3, separable, ctc[1], nce })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1")
  assert_eq(#result[5]:shape(), 0)
  session:close()
end)

test("exposes pooling, conv gradient, and batch-norm aliases", function()
  local graph = tf.Graph.new()
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "top_grad_small", "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "top_grad_image", "float32")
  local avg_grad = tf.avg_pool_grad(graph, { 1, 2, 2, 1 }, small, 2, 2,
    "VALID", "top_grad_avg")
  local max_grad = tf.max_pool_grad(graph, image, small, small, 2, 2,
    "VALID", "top_grad_max")
  local input_grad = tf.conv2d_backprop_input(graph, { 1, 2, 2, 1 }, small,
    image, 1, "SAME", "top_grad_conv_in")
  local filter_grad = tf.conv2d_backprop_filter(graph, image,
    { 1, 1, 1, 1 }, image, 1, "SAME", "top_grad_conv_filter")
  local vector = tf.ones(graph, { 1 }, "top_grad_vector", "float32")
  local normalized = tf.fused_batch_norm(graph, image, vector, vector,
    vector, vector, "top_grad_bn")
  local session = tf.Session.new(graph)
  local result = session:run({}, { avg_grad, max_grad, input_grad,
    filter_grad, normalized[1] })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,1")
  session:close()
end)

test("exposes normalization and average-loss aliases", function()
  local graph = tf.Graph.new()
  local losses = tf.constant(graph, { 1, 3 }, "top_bn_losses", "float32")
  local average = tf.compute_average_loss(graph, losses, 2, "top_bn_avg")
  local input = tf.constant(graph, { { 1, 2 }, { 3, 4 } }, "top_bn_input",
    "float32")
  local zeros = tf.zeros(graph, { 2 }, "top_bn_zeros", "float32")
  local ones = tf.ones(graph, { 2 }, "top_bn_ones", "float32")
  local normalized = tf.batch_normalization(graph, input, zeros, ones, zeros,
    ones, "top_bn_norm")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "top_bn_image", "float32")
  local vector = tf.ones(graph, { 1 }, "top_bn_vector", "float32")
  local fused3 = tf.fused_batch_norm_v3(graph, image, vector, vector, vector,
    vector, "top_bn_fused3")
  local grad = tf.fused_batch_norm_grad(graph, image, image, vector, vector,
    vector, "top_bn_grad")
  local volume_grad = tf.ones(graph, { 1, 1, 1, 1, 1 }, "top_bn_vol_grad",
    "float32")
  local avg3 = tf.avg_pool3d_grad(graph, { 1, 2, 2, 2, 1 }, volume_grad, 2, 2,
    "VALID", "top_bn_avg3")
  local session = tf.Session.new(graph)
  local result = session:run({}, { average, normalized, fused3[1],
    grad[1], avg3 })
  assert_true(math.abs(result[1]:totable() - 2) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[3]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,2,1")
  session:close()
end)

test("exposes depthwise and pooling gradient aliases", function()
  local graph = tf.Graph.new()
  local gradient = tf.ones(graph, { 1, 2, 2, 1 }, "top_dw_gradient",
    "float32")
  local filter = tf.ones(graph, { 1, 1, 1, 1 }, "top_dw_filter", "float32")
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "top_dw_input", "float32")
  local depthwise_input = tf.depthwise_conv2d_backprop_input(graph,
    { 1, 2, 2, 1 }, filter, gradient, 1, "SAME", "top_dw_in")
  local depthwise_filter = tf.depthwise_conv2d_backprop_filter(graph, input,
    { 1, 1, 1, 1 }, gradient, 1, "SAME", "top_dw_filter_op")
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "top_dw_small", "float32")
  local max2_grad = tf.max_pool_grad_grad(graph, input, small, input, 2, 2,
    "VALID", "top_dw_max2_gg")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "top_dw_volume", "float32")
  local small_volume = tf.ones(graph, { 1, 1, 1, 1, 1 }, "top_dw_small_vol",
    "float32")
  local max3_grad = tf.max_pool3d_grad(graph, volume, small_volume,
    small_volume, 2, 2, "VALID", "top_dw_max3")
  local max3_gg = tf.max_pool3d_grad_grad(graph, volume, small_volume, volume,
    2, 2, "VALID", "top_dw_max3_gg")
  local session = tf.Session.new(graph)
  local result = session:run({}, { depthwise_input, depthwise_filter,
    max2_grad, max3_grad, max3_gg })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,1,1")
  assert_eq(#result[3]:shape(), 4)
  assert_eq(#result[4]:shape(), 5)
  assert_eq(#result[5]:shape(), 5)
  session:close()
end)

test("exposes CTC decoder, sampled softmax, and 3-D conv aliases", function()
  local graph = tf.Graph.new()
  local ctc_inputs = tf.ones(graph, { 2, 1, 3 }, "top_ctc2_inputs", "float32")
  local lengths = tf.constant(graph, { 2 }, "top_ctc2_lengths", "int32")
  local greedy = tf.ctc_greedy_decoder(graph, ctc_inputs, lengths,
    "top_ctc2_greedy")
  local beam = tf.ctc_beam_search_decoder(graph, ctc_inputs, lengths, 1, 1,
    "top_ctc2_beam")
  local inputs = tf.ones(graph, { 1, 2 }, "top_ss_inputs", "float32")
  local weights = tf.ones(graph, { 3, 2 }, "top_ss_weights", "float32")
  local biases = tf.zeros(graph, { 3 }, "top_ss_biases", "float32")
  local labels = tf.constant(graph, { { 0 } }, "top_ss_labels", "int32")
  local sampled = tf.sampled_softmax_loss(graph, inputs, weights, biases,
    labels, 1, "top_ss_loss")
  local volume = tf.ones(graph, { 1, 2, 2, 2, 1 }, "top_c3_volume", "float32")
  local filter = tf.ones(graph, { 1, 1, 1, 1, 1 }, "top_c3_filter", "float32")
  local transposed = tf.conv3d_transpose(graph, volume, filter,
    { 1, 2, 2, 2, 1 }, 1, "SAME", "top_c3_t")
  local backprop = tf.conv3d_backprop_filter(graph, volume,
    { 1, 1, 1, 1, 1 }, volume, 1, "SAME", "top_c3_bp")
  local session = tf.Session.new(graph)
  local result = session:run({}, { greedy[1], beam[1], sampled, transposed,
    backprop })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2")
  assert_eq(table.concat(result[2]:shape(), ","), "0,2")
  assert_eq(#result[3]:shape(), 0)
  assert_eq(table.concat(result[4]:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(result[5]:shape(), ","), "1,1,1,1,1")
  session:close()
end)

test("exposes final nn aliases at top level", function()
  local graph = tf.Graph.new()
  local zero = tf.constant(graph, { 0 }, "top_final_zero", "float32")
  local one = tf.constant(graph, { 1 }, "top_final_one", "float32")
  local hard = tf.hard_swish(graph, zero, "top_final_hard")
  local poisson = tf.log_poisson_loss(graph, zero, one, "top_final_poisson")
  local mish = tf.mish(graph, zero, "top_final_mish")
  local swish = tf.swish(graph, zero, "top_final_swish")
  local small = tf.ones(graph, { 1, 1, 1, 1 }, "top_final_small", "float32")
  local image = tf.ones(graph, { 1, 2, 2, 1 }, "top_final_image", "float32")
  local pool = tf.max_pool_grad_grad_v2(graph, image, small, image,
    { 1, 2, 2, 1 }, { 1, 2, 2, 1 }, "VALID", "top_final_pool")
  local session = tf.Session.new(graph)
  local result = session:run({}, { hard, poisson, mish, swish, pool })
  assert_true(math.abs(result[1]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1]) < 1e-6)
  assert_eq(#result[5]:shape(), 4)
  session:close()
end)

test("samples truncated normal distributions", function()
  local graph = tf.Graph.new()
  local normal = tf.truncated_normal(graph, { 4 }, "trunc_graph_normal",
    "float32", { 1, 2 })
  local means = tf.constant(graph, { 1, 1, 1, 1 }, "trunc_means", "float32")
  local stdevs = tf.constant(graph, { 0.1, 0.1, 0.1, 0.1 }, "trunc_stdevs",
    "float32")
  local mins = tf.zeros(graph, { 4 }, "trunc_mins", "float32")
  local maxs = tf.constant(graph, { 2, 2, 2, 2 }, "trunc_maxs", "float32")
  local bounded = tf.parameterized_truncated_normal(graph, { 4 }, means,
    stdevs, mins, maxs, "trunc_graph_bounded", "float32", { 3, 4 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { normal, bounded })
  assert_eq(table.concat(result[1]:shape(), ","), "4")
  assert_eq(table.concat(result[2]:shape(), ","), "4")
  local values = result[2]:totable()
  for index = 1, #values do
    assert_true(values[index] >= 0 and values[index] <= 2)
  end
  session:close()
end)

test("searches sorted sequences and bounds", function()
  local graph = tf.Graph.new()
  local sorted = tf.constant(graph, { 1, 3, 5 }, "search_sorted", "float32")
  local values = tf.constant(graph, { 0, 3, 6 }, "search_values", "float32")
  local left = tf.searchsorted(graph, sorted, values, "search_left", "left")
  local right = tf.searchsorted(graph, sorted, values, "search_right", "right")
  local matrix = tf.constant(graph, { { 1, 3, 5 } }, "search_matrix",
    "float32")
  local queries = tf.constant(graph, { { 0, 3, 6 } }, "search_queries",
    "float32")
  local lower = tf.lower_bound(graph, matrix, queries, "search_lower")
  local upper = tf.upper_bound(graph, matrix, queries, "search_upper")
  local session = tf.Session.new(graph)
  local result = session:run({}, { left, right, lower, upper })
  assert_eq(table.concat(result[1]:totable(), ","), "0,1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "0,2,3")
  assert_eq(table.concat(result[3]:totable()[1], ","), "0,1,3")
  assert_eq(table.concat(result[4]:totable()[1], ","), "0,2,3")
  session:close()
end)

test("builds meshgrid and unravels indices", function()
  local graph = tf.Graph.new()
  local x = tf.constant(graph, { 0, 1 }, "mesh_x", "float32")
  local y = tf.constant(graph, { 10, 20 }, "mesh_y", "float32")
  local grid = tf.meshgrid(graph, { x, y }, "ij", "mesh_graph")
  local indices = tf.constant(graph, { 1 }, "unravel_indices", "int32")
  local unraveled = tf.unravel_index(graph, indices, { 2, 3 }, "unravel_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { grid[1], grid[2], unraveled })
  assert_eq(table.concat(result[1]:shape(), ","), "2,2")
  assert_eq(table.concat(result[2]:shape(), ","), "2,2")
  assert_eq(table.concat(result[1]:totable()[1], ","), "0,0")
  assert_eq(table.concat(result[2]:totable()[1], ","), "10,20")
  assert_eq(table.concat(result[3]:shape(), ","), "2,1")
  assert_eq(result[3]:totable()[1][1], 0)
  assert_eq(result[3]:totable()[2][1], 1)
  session:close()
end)

test("counts nonzeros and computes zero fractions", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 2, 0 }, "zero_frac_values",
    "float32")
  local count = tf.count_nonzero(graph, values, nil, "zero_frac_count")
  local fraction = tf.zero_fraction(graph, values, "zero_frac_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { count, fraction })
  assert_true(math.abs(result[1]:totable() - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 0.5) < 1e-6)
  session:close()
end)

test("computes dynamic broadcast shapes", function()
  local graph = tf.Graph.new()
  local first = tf.constant(graph, { 2, 1 }, "broadcast_first", "int32")
  local second = tf.constant(graph, { 3 }, "broadcast_second", "int32")
  local args = tf.broadcast_args(graph, first, second, "broadcast_args_op")
  local dynamic = tf.broadcast_dynamic_shape(graph, first, second,
    "broadcast_dynamic_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { args, dynamic })
  assert_eq(table.concat(result[1]:totable(), ","), "2,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2,3")
  session:close()
end)

test("derives stateless random keys, counters, and algorithms", function()
  local graph = tf.Graph.new()
  local seed = tf.constant(graph, { 1, 2 }, "key_seed", "int32")
  local pair = tf.stateless_random_get_key_counter(graph, seed, "key_pair")
  local triple = tf.stateless_random_get_key_counter_alg(graph, seed,
    "key_triple")
  local algorithm = tf.stateless_random_get_alg(graph, "key_alg")
  local session = tf.Session.new(graph)
  local result = session:run({}, { pair[1], pair[2], triple[1], triple[2],
    triple[3], algorithm })
  assert_eq(result[1]:dtype(), "uint64")
  assert_eq(result[2]:dtype(), "uint64")
  assert_eq(result[3]:dtype(), "uint64")
  assert_eq(result[4]:dtype(), "uint64")
  assert_eq(result[5]:dtype(), "int32")
  assert_eq(result[6]:dtype(), "int32")
  session:close()
end)

test("pads tensors with constant values and mirrors", function()
  local graph = tf.Graph.new()
  local vector = tf.constant(graph, { 1, 2 }, "pad_vector", "float32")
  local constant = tf.pad_constant(graph, vector, { { 1, 1 } }, 5,
    "pad_constant_op")
  local source = tf.constant(graph, { 1, 2, 3 }, "mirror_source", "float32")
  local mirrored = tf.mirror_pad(graph, source, { { 0, 2 } }, "REFLECT",
    "mirror_pad_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { constant, mirrored })
  assert_eq(table.concat(result[1]:totable(), ","), "5,1,2,5")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2,3,2,1")
  session:close()
end)

test("provides math, linalg, strings, random, and audio namespaces", function()
  local graph = tf.Graph.new()
  local four = tf.constant(graph, { 4 }, "ns_four", "float32")
  local square_root = tf.math.sqrt(graph, four, "ns_sqrt")
  local matrix = tf.constant(graph, { { 2, 0 }, { 0, 3 } }, "ns_matrix",
    "float64")
  local determinant = tf.linalg.determinant(graph, matrix, "ns_det")
  local text = tf.constant(graph, { "ab" }, "ns_text", "string")
  local length = tf.strings.length(graph, text, "ns_length")
  local noise = tf.random.uniform(graph, { 2 }, "ns_random", "float32")
  assert_true(type(tf.audio.encode_wav) == "function")
  assert_true(type(tf.audio.decode_wav) == "function")
  local session = tf.Session.new(graph)
  local result = session:run({}, { square_root, determinant, length, noise })
  assert_true(math.abs(result[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 6) < 1e-6)
  assert_eq(result[3]:totable()[1], 2)
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  session:close()
end)

test("provides bitwise, quantization, dtypes, special, and stateless namespaces", function()
  local graph = tf.Graph.new()
  local three = tf.constant(graph, { 3 }, "ns2_three", "int32")
  local one = tf.constant(graph, { 1 }, "ns2_one", "int32")
  local masked = tf.bitwise.bitwise_and(graph, three, one, "ns2_and")
  local zero = tf.constant(graph, 0, "ns2_min", "float32")
  local one_f = tf.constant(graph, 1, "ns2_max", "float32")
  local values = tf.constant(graph, { 0, 0.5, 1 }, "ns2_values", "float32")
  local quantized = tf.quantization.quantize(graph, values, zero, one_f)
  local restored = tf.quantization.dequantize(graph, quantized[1],
    quantized[2], quantized[3], "ns2_dequant")
  local casted = tf.dtypes.cast(graph, one_f, "float32", "int32", "ns2_cast")
  local special = tf.math.special.erf(graph,
    tf.constant(graph, { 0 }, "ns2_zero", "float32"), "ns2_erf")
  local sample = tf.random.stateless.normal(graph, { 2 }, { 1, 2 },
    "ns2_stateless", "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { masked, restored, casted, special, sample })
  assert_eq(result[1]:totable()[1], 1)
  assert_true(math.abs(result[2]:totable()[2] - 0.5) < 0.2)
  assert_eq(result[3]:totable(), 1)
  assert_true(math.abs(result[4]:totable()[1]) < 1e-6)
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  session:close()
end)

test("densifies sparse tensors and reduces sparse sums", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "sparse_indices",
    "int32")
  local values = tf.constant(graph, { 1, 2 }, "sparse_values", "float32")
  local dense = tf.sparse_to_dense(graph, indices, { 2, 2 }, values, 0,
    "sparse_dense")
  local reduced = tf.sparse_reduce_sum(graph, indices, values, { 2, 2 },
    { 0, 1 }, "sparse_sum")
  local session = tf.Session.new(graph)
  local result = session:run({}, { dense, reduced })
  assert_eq(result[1]:totable()[1][1], 1)
  assert_eq(result[1]:totable()[2][2], 2)
  assert_true(math.abs(result[2]:totable() - 3) < 1e-6)
  session:close()
end)

test("computes sparse max reductions and exposes sparse namespace", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "smax_indices",
    "int32")
  local values = tf.constant(graph, { 1, 2 }, "smax_values", "float32")
  local reduced = tf.sparse_reduce_max(graph, indices, values, { 2, 2 },
    { 0, 1 }, "smax_op")
  local namespace_reduced = tf.sparse.reduce_max(graph, indices, values,
    { 2, 2 }, { 0, 1 }, "smax_ns")
  local dense = tf.sparse.to_dense(graph, indices, { 2, 2 }, values, 0,
    "smax_dense")
  local session = tf.Session.new(graph)
  local result = session:run({}, { reduced, namespace_reduced, dense })
  assert_true(math.abs(result[1]:totable() - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable() - 2) < 1e-6)
  assert_eq(result[3]:totable()[1][1], 1)
  session:close()
end)

test("fills empty sparse rows and returns sparse reductions", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 } }, "sfill_indices", "int32")
  local values = tf.constant(graph, { 1 }, "sfill_values", "float32")
  local filled = tf.sparse_fill_empty_rows(graph, indices, values, { 2, 1 },
    0, "sfill_op")
  local all_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "sreduce_indices", "int32")
  local all_values = tf.constant(graph, { 1, 2 }, "sreduce_values",
    "float32")
  local sum_sparse = tf.sparse_reduce_sum_sparse(graph, all_indices,
    all_values, { 2, 2 }, { 0, 1 }, "sreduce_sum")
  local max_sparse = tf.sparse_reduce_max_sparse(graph, all_indices,
    all_values, { 2, 2 }, { 0, 1 }, "sreduce_max")
  local session = tf.Session.new(graph)
  local result = session:run({}, { filled[1], filled[2], sum_sparse[2],
    max_sparse[2] })
  assert_eq(result[1]:dtype(), "int64")
  assert_eq(result[2]:dtype(), "float32")
  assert_eq(#result[1]:shape(), 2)
  assert_true(result[2]:totable()[2] == 0)
  assert_true(math.abs(result[3]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 2) < 1e-6)
  session:close()
end)

test("exposes sparse namespace sparse reductions", function()
  assert_true(type(tf.sparse.fill_empty_rows) == "function")
  assert_true(type(tf.sparse.reduce_sum_sparse) == "function")
  assert_true(type(tf.sparse.reduce_max_sparse) == "function")
end)

test("applies sparse softmax and sparse reshape", function()
  local graph = tf.Graph.new()
  local softmax_indices = tf.constant(graph, { { 0, 0 }, { 0, 1 } },
    "ssoft_indices", "int32")
  local softmax_values = tf.zeros(graph, { 2 }, "ssoft_values", "float32")
  local softmax = tf.sparse_softmax(graph, softmax_indices, softmax_values,
    { 1, 2 }, "ssoft_op")
  local reshape_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "sreshape_indices", "int32")
  local reshaped = tf.sparse_reshape(graph, reshape_indices, { 2, 2 }, { 4 },
    "sreshape_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { softmax, reshaped[1], reshaped[2] })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 0.5) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "2,1")
  assert_eq(result[2]:totable()[2][1], 3)
  assert_eq(result[3]:totable()[1], 4)
  session:close()
end)

test("adds and reorders sparse tensors", function()
  local graph = tf.Graph.new()
  local a_indices = tf.constant(graph, { { 0, 0 } }, "sadd_a_indices",
    "int32")
  local a_values = tf.constant(graph, { 1 }, "sadd_a_values", "float32")
  local b_indices = tf.constant(graph, { { 1, 1 } }, "sadd_b_indices",
    "int32")
  local b_values = tf.constant(graph, { 2 }, "sadd_b_values", "float32")
  local sum = tf.sparse_add(graph, a_indices, a_values, { 2, 2 }, b_indices,
    b_values, { 2, 2 }, 0, "sadd_op")
  local reorder_indices = tf.constant(graph, { { 1, 0 }, { 0, 1 } },
    "sreorder_indices", "int32")
  local reorder_values = tf.constant(graph, { 3, 2 }, "sreorder_values",
    "float32")
  local reordered = tf.sparse_reorder(graph, reorder_indices, reorder_values,
    { 2, 2 }, "sreorder_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum[2], reordered[1], reordered[2] })
  local sum_values = result[1]:totable()
  assert_eq(#sum_values, 2)
  assert_true(math.abs(sum_values[1] + sum_values[2] - 3) < 1e-6)
  assert_eq(result[2]:totable()[1][1], 0)
  assert_true(math.abs(result[3]:totable()[1] - 2) < 1e-6)
  session:close()
end)

test("combines sparse and dense tensors and slices sparse tensors", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "sdc_indices",
    "int32")
  local values = tf.constant(graph, { 1, 2 }, "sdc_values", "float32")
  local dense = tf.ones(graph, { 2, 2 }, "sdc_dense", "float32")
  local added = tf.sparse_dense_cwise_add(graph, indices, values, { 2, 2 },
    dense, "sdc_add")
  local multiplied = tf.sparse_dense_cwise_mul(graph, indices, values,
    { 2, 2 }, dense, "sdc_mul")
  local sliced = tf.sparse_slice(graph, indices, values, { 2, 2 },
    { 0, 0 }, { 1, 2 }, "sdc_slice")
  local session = tf.Session.new(graph)
  local result = session:run({}, { added, multiplied, sliced[1], sliced[2],
    sliced[3] })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(result[3]:dtype(), "int64")
  assert_eq(result[4]:dtype(), "float32")
  assert_eq(result[5]:dtype(), "int64")
  session:close()
end)

test("multiplies/adds sparse and dense tensors and concatenates sparse", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 } }, "sdm_indices",
    "int32")
  local values = tf.constant(graph, { 1, 2 }, "sdm_values", "float32")
  local matrix = tf.constant(graph, { { 1 }, { 2 } }, "sdm_matrix",
    "float32")
  local product = tf.sparse_tensor_dense_matmul(graph, indices, values,
    { 1, 2 }, matrix, "sdm_matmul")
  local dense = tf.constant(graph, { { 10, 20 } }, "sdm_dense", "float32")
  local added = tf.sparse_tensor_dense_add(graph, indices, values, { 1, 2 },
    dense, "sdm_add")
  local indices1 = tf.constant(graph, { { 0, 0 } }, "sconcat_i1", "int32")
  local values1 = tf.constant(graph, { 1 }, "sconcat_v1", "float32")
  local indices2 = tf.constant(graph, { { 0, 0 } }, "sconcat_i2", "int32")
  local values2 = tf.constant(graph, { 2 }, "sconcat_v2", "float32")
  local concatenated = tf.sparse_concat(graph, { indices1, indices2 },
    { values1, values2 }, { { 1, 1 }, { 1, 1 } }, 0, "sconcat_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { product, added, concatenated[1],
    concatenated[2], concatenated[3] })
  assert_true(math.abs(result[1]:totable()[1][1] - 5) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1][1] - 11) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1][2] - 22) < 1e-6)
  assert_eq(result[3]:dtype(), "int64")
  assert_eq(#result[5]:totable(), 2)
  assert_eq(result[5]:totable()[1], 2)
  session:close()
end)

test("divides sparse and dense tensors elementwise", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "sdiv_indices",
    "int32")
  local values = tf.constant(graph, { 2, 4 }, "sdiv_values", "float32")
  local dense = tf.constant(graph, { { 2, 2 }, { 2, 2 } }, "sdiv_dense",
    "float32")
  local divided = tf.sparse_dense_cwise_div(graph, indices, values, { 2, 2 },
    dense, "sdiv_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { divided })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_true(math.abs(result[1]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[1]:totable()[2] - 2) < 1e-6)
  session:close()
end)

test("computes sparse matmul and sparse slice gradients", function()
  local graph = tf.Graph.new()
  local a = tf.constant(graph, { { 1, 2 } }, "spmm_a", "float32")
  local b = tf.constant(graph, { { 3 }, { 4 } }, "spmm_b", "float32")
  local product = tf.sparse_matmul(graph, a, b, "spmm_op",
    { a_is_sparse = true })
  local backprop = tf.constant(graph, { 5 }, "ssg_backprop", "float32")
  local input_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } },
    "ssg_input_indices", "int32")
  local output_indices = tf.constant(graph, { { 0, 0 } }, "ssg_output_indices",
    "int32")
  local grad = tf.sparse_slice_grad(graph, backprop, input_indices, { 0, 0 },
    output_indices, "ssg_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { product, grad })
  assert_true(math.abs(result[1]:totable()[1][1] - 11) < 1e-6)
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_true(math.abs(result[2]:totable()[1] - 5) < 1e-6)
  session:close()
end)

test("computes dense bincount and axis-aware unique", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 1 }, "dbct_x", "int32")
  local weights = tf.constant(graph, { 1, 1, 1 }, "dbct_w", "float32")
  local bins = tf.dense_bincount(graph, values, 3, weights, "dbct_op")
  local unique_input = tf.constant(graph, { 1, 2, 1 }, "uv2_x", "float32")
  local unique = tf.unique_v2(graph, unique_input, 0, "uv2_op")
  local counted = tf.unique_with_counts_v2(graph, unique_input, 0, "uv2_count")
  local session = tf.Session.new(graph)
  local result = session:run({}, { bins, unique[1], unique[2], counted[2],
    counted[3] })
  assert_eq(table.concat(result[1]:totable(), ","), "1,2,0")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2")
  assert_eq(table.concat(result[3]:totable(), ","), "0,1,0")
  assert_eq(table.concat(result[4]:totable(), ","), "0,1,0")
  assert_eq(table.concat(result[5]:totable(), ","), "2,1")
  session:close()
end)

test("computes fixed-width histograms", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 0, 1, 2, 3, 4 }, "hist_values",
    "float32")
  local histogram = tf.histogram_fixed_width(graph, values, { 0, 4 }, 4,
    "hist_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { histogram })
  assert_eq(table.concat(result[1]:totable(), ","), "1,1,1,2")
  session:close()
end)

test("computes 3D real FFT and inverse FFT", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 2 }, "rfft3d_in", "float32")
  local spectrum = tf.rfft3d(graph, input, { 2, 2, 2 }, "rfft3d_op")
  local restored = tf.irfft3d(graph, spectrum, { 2, 2, 2 }, "irfft3d_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum, restored })
  assert_eq(result[1]:dtype(), "complex64")
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,2")
  assert_eq(result[2]:dtype(), "float32")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,2")
  assert_true(math.abs(result[2]:totable()[1][1][1][1] - 1) < 1e-4)
  session:close()
end)

test("computes N-D FFTs and inverse FFTs", function()
  local graph = tf.Graph.new()
  local real = tf.ones(graph, { 2, 2, 2 }, "fftnd_real", "float32")
  local zeros = tf.zeros(graph, { 2, 2, 2 }, "fftnd_imag", "float32")
  local input = tf.complex_tensor(graph, real, zeros, "fftnd_input")
  local spectrum = tf.fftnd(graph, input, { 2, 2 }, { 0, 1 }, "fftnd_op")
  local restored = tf.ifftnd(graph, spectrum, { 2, 2 }, { 0, 1 },
    "ifftnd_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum, restored })
  assert_eq(result[1]:dtype(), "complex64")
  assert_eq(table.concat(result[1]:shape(), ","), "2,2,2")
  assert_eq(result[2]:dtype(), "complex64")
  assert_true(math.abs(result[2]:totable()[1][1][1].real - 1) < 1e-4)
  session:close()
end)

test("computes STFT and inverse STFT", function()
  local graph = tf.Graph.new()
  local signal = tf.constant(graph, { { 1, 2, 3, 4 } }, "stft_signal",
    "float32")
  local spectrum = tf.stft(graph, signal, 2, 1, 2, "stft_op")
  local restored = tf.inverse_stft(graph, spectrum, 2, 1, 2, "istft_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { spectrum, restored })
  assert_eq(result[1]:dtype(), "complex64")
  assert_eq(table.concat(result[1]:shape(), ","), "1,3,2")
  assert_eq(result[2]:dtype(), "float32")
  assert_eq(table.concat(result[2]:shape(), ","), "1,4")
  session:close()
end)

test("converts mel and hertz frequencies", function()
  local mel = tf.signal.hz_to_mel(1000)
  assert_true(math.abs(tf.signal.mel_to_hz(mel) - 1000) < 1e-6)
  local mels = tf.signal.hz_to_mels({ 0, 1000 })
  assert_eq(mels[1], 0)
  assert_true(math.abs(mels[2] - mel) < 1e-9)
  local frequencies = tf.signal.mels_to_hz({ 0, mel })
  assert_eq(frequencies[1], 0)
  assert_true(math.abs(frequencies[2] - 1000) < 1e-6)
  local window = tf.signal.window_values("hann", 4, true)
  assert_eq(#window, 4)
  assert_true(math.abs(window[1]) < 1e-9)
end)

test("matches and replaces with static regex ops", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, {"aaa", "bbb"}, "sregex_input", "string")
  local matched = tf.static_regex_full_match(graph, input, "a+", "sregex_match")
  local replaced = tf.static_regex_replace(graph, input, "a+", "x", true,
    "sregex_replace")
  local session = tf.Session.new(graph)
  local result = session:run({}, { matched, replaced })
  assert_true(result[1]:totable()[1])
  assert_true(not result[1]:totable()[2])
  assert_eq(result[2]:totable()[1], "x")
  assert_eq(result[2]:totable()[2], "bbb")
  session:close()
end)

test("converts images between RGB, YIQ, and YUV", function()
  local graph = tf.Graph.new()
  local red = tf.constant(graph, { { { { 1, 0, 0 } } } }, "cc_red",
    "float32")
  local yiq = tf.rgb_to_yiq(graph, red, "cc_yiq")
  local back_yiq = tf.yiq_to_rgb(graph, yiq, "cc_back_yiq")
  local yuv = tf.rgb_to_yuv(graph, red, "cc_yuv")
  local back_yuv = tf.yuv_to_rgb(graph, yuv, "cc_back_yuv")
  local session = tf.Session.new(graph)
  local result = session:run({}, { yiq, back_yiq, yuv, back_yuv })
  assert_true(math.abs(result[1]:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(result[2]:totable()[1][1][1][1] - 1) < 1e-4)
  assert_true(math.abs(result[3]:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(result[4]:totable()[1][1][1][1] - 1) < 1e-4)
  session:close()
end)

test("converts RGBA/RGB and image dtypes", function()
  local graph = tf.Graph.new()
  local rgba = tf.constant(graph, { { { { 1, 0, 0, 0.5 } } } }, "rgba_in",
    "float32")
  local rgb = tf.rgba_to_rgb(graph, rgba, "rgba_op")
  local alpha = tf.rgb_to_rgba(graph, rgb, "rgb_to_rgba_op")
  local scaled = tf.convert_image_dtype(graph, rgb, "uint8", "img_u8")
  local restored = tf.convert_image_dtype(graph, scaled, "float32",
    "img_float")
  local session = tf.Session.new(graph)
  local result = session:run({}, { rgb, alpha, scaled, restored })
  assert_eq(result[1]:totable()[1][1][1][1], 1)
  assert_eq(result[2]:totable()[1][1][1][4], 1)
  assert_eq(result[3]:dtype(), "uint8")
  assert_true(math.abs(result[4]:totable()[1][1][1][1] - 1) < 1e-4)
  session:close()
end)

test("computes sparse add and segment gradients", function()
  local graph = tf.Graph.new()
  local backprop = tf.constant(graph, { 2, 3 }, "sgrad_backprop", "float32")
  local a_indices = tf.constant(graph, { { 0, 0 } }, "sgrad_a", "int32")
  local b_indices = tf.constant(graph, { { 1, 1 } }, "sgrad_b", "int32")
  local sum_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "sgrad_sum",
    "int32")
  local add_grad = tf.sparse_add_grad(graph, backprop, a_indices, b_indices,
    sum_indices, "sgrad_add_op")
  local reverse = tf.constant(graph, { 0 }, "sgrad_reverse", "int32")
  local fill_backprop = tf.constant(graph, { 5, 6 }, "sgrad_fill_bp",
    "float32")
  local fill_grad = tf.sparse_fill_empty_rows_grad(graph, reverse,
    fill_backprop, "sgrad_fill_op")
  local segment_grad = tf.constant(graph, { 10, 20 }, "sgrad_seg_g",
    "float32")
  local indices = tf.constant(graph, { 0, 1 }, "sgrad_seg_indices", "int32")
  local segments = tf.constant(graph, { 0, 1 }, "sgrad_seg_ids", "int32")
  local sum_grad = tf.sparse_segment_sum_grad(graph, segment_grad, indices,
    segments, 2, "sgrad_sum_op")
  local mean_grad = tf.sparse_segment_mean_grad(graph, segment_grad, indices,
    segments, 2, "sgrad_mean_op")
  local sqrt_grad = tf.sparse_segment_sqrt_n_grad(graph, segment_grad,
    indices, segments, 2, "sgrad_sqrt_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { add_grad[1], add_grad[2], fill_grad[1],
    fill_grad[2], sum_grad, mean_grad, sqrt_grad })
  assert_true(math.abs(result[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(result[2]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 5) < 1e-6)
  assert_true(math.abs(result[4]:totable() - 6) < 1e-6)
  assert_true(math.abs(result[5]:totable()[1] - 10) < 1e-6)
  assert_true(math.abs(result[6]:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(result[7]:totable()[1] - 10) < 1e-6)
  session:close()
end)

test("computes sparse segment gradient V2 pairs", function()
  local graph = tf.Graph.new()
  local grad = tf.constant(graph, { 10, 20 }, "sgv2_grad", "float32")
  local indices = tf.constant(graph, { 0, 1 }, "sgv2_indices", "int32")
  local segments = tf.constant(graph, { 0, 1 }, "sgv2_segments", "int32")
  local sum_grad = tf.sparse_segment_sum_grad_v2(graph, grad, indices,
    segments, 2, "sgv2_sum")
  local mean_grad = tf.sparse_segment_mean_grad_v2(graph, grad, indices,
    segments, 2, "sgv2_mean")
  local sqrt_grad = tf.sparse_segment_sqrt_n_grad_v2(graph, grad, indices,
    segments, 2, "sgv2_sqrt")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum_grad[1], sum_grad[2], mean_grad[1],
    sqrt_grad[1] })
  assert_true(math.abs(result[1]:totable()[1] - 10) < 1e-6)
  assert_eq(result[2]:dtype(), "int32")
  assert_true(math.abs(result[3]:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(result[4]:totable()[1] - 10) < 1e-6)
  session:close()
end)

test("computes sparse bincount and sparse count outputs", function()
  local graph = tf.Graph.new()
  local indices = tf.constant(graph, { { 0, 0 }, { 0, 1 }, { 1, 0 } },
    "sbinc_indices", "int64")
  local values = tf.constant(graph, { 0, 1, 1 }, "sbinc_values", "int32")
  local shape = tf.constant(graph, { 2, 2 }, "sbinc_shape", "int64")
  local weights = tf.constant(graph, { 1, 1, 1 }, "sbinc_weights",
    "float32")
  local bincount = tf.sparse_bincount(graph, indices, values, shape, 2,
    weights, "sbinc_op")
  local counted = tf.sparse_count_sparse_output(graph, indices,
    tf.constant(graph, { 1, 2, 2 }, "sbc_values", "int32"), shape,
    { 1, 1, 1 }, "sbc_op", { output_type = "int64" })
  local session = tf.Session.new(graph)
  local result = session:run({}, { bincount, counted[1], counted[2],
    counted[3] })
  assert_eq(result[1]:shape()[1], 2)
  assert_eq(table.concat(result[2]:totable()[1], ","), "0,1")
  assert_eq(result[3]:totable()[1], 1)
  assert_eq(result[4]:totable()[1], 2)
  assert_eq(result[4]:totable()[2], 3)
  session:close()
end)

test("computes sparse min/max and string split V2", function()
  local graph = tf.Graph.new()
  local a_indices = tf.constant(graph, { { 0, 0 }, { 1, 1 } }, "ssm_a_i",
    "int64")
  local a_values = tf.constant(graph, { 1, 2 }, "ssm_a_v", "float32")
  local b_indices = tf.constant(graph, { { 0, 0 } }, "ssm_b_i", "int64")
  local b_values = tf.constant(graph, { 3 }, "ssm_b_v", "float32")
  local minimum = tf.sparse_sparse_minimum(graph, a_indices, a_values,
    { 2, 2 }, b_indices, b_values, { 2, 2 }, "ssm_min")
  local maximum = tf.sparse_sparse_maximum(graph, a_indices, a_values,
    { 2, 2 }, b_indices, b_values, { 2, 2 }, "ssm_max")
  local text = tf.constant(graph, { "a,b,c" }, "ssm_text", "string")
  local split = tf.string_split_v2(graph, text, ",", 1, "ssm_split")
  local session = tf.Session.new(graph)
  local result = session:run({}, { minimum[1], minimum[2], maximum[2],
    split[1], split[2], split[3] })
  assert_eq(result[1]:dtype(), "int64")
  assert_true(math.abs(result[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(result[3]:totable()[1] - 3) < 1e-6)
  assert_eq(result[4]:dtype(), "int64")
  assert_eq(result[5]:totable()[1], "a")
  assert_eq(result[5]:totable()[2], "b,c")
  assert_eq(result[6]:dtype(), "int64")
  session:close()
end)

test("computes dense sparse counts and random index shuffle", function()
  local graph = tf.Graph.new()
  local values = tf.constant(graph, { 1, 2, 2 }, "dcso_values", "int32")
  local counted = tf.dense_count_sparse_output(graph, values, { 1, 1, 1 },
    "dcso_op", { output_type = "int64" })
  local index = tf.constant(graph, 0, "dcso_index", "int64")
  local max_index = tf.constant(graph, 10, "dcso_max", "int64")
  local seed = tf.constant(graph, { 1, 2, 3 }, "dcso_seed", "int64")
  local shuffled = tf.random_index_shuffle(graph, index, seed, max_index,
    "dcso_shuffle")
  local shuffled_again = tf.random_index_shuffle(graph, index, seed, max_index,
    "dcso_shuffle2")
  local session = tf.Session.new(graph)
  local result = session:run({}, { counted[1], counted[2], counted[3],
    shuffled, shuffled_again })
  assert_eq(table.concat(result[1]:totable()[1], ","), "1")
  assert_eq(result[2]:totable()[1], 1)
  assert_eq(result[2]:totable()[2], 2)
  assert_eq(result[3]:totable()[1], 3)
  local shuffled_value = result[4]:totable()
  assert_true(shuffled_value >= 0 and shuffled_value < 10)
  assert_eq(shuffled_value, result[5]:totable())
  session:close()
end)

test("samples bounded random integers", function()
  local graph = tf.Graph.new()
  local sampled = tf.random_uniform_int(graph, { 4 }, 1, 4,
    "rui_op", "int32", 7)
  local stateless = tf.stateless_random_uniform_int(graph, { 4 }, { 1, 2 },
    1, 4, "srui_op", "int32")
  local stateless_again = tf.stateless_random_uniform_int(graph, { 4 },
    { 1, 2 }, 1, 4, "srui_op2", "int32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { sampled, stateless, stateless_again })
  assert_eq(result[1]:dtype(), "int32")
  assert_eq(table.concat(result[1]:shape(), ","), "4")
  for index = 1, 4 do
    local value = result[1]:totable()[index]
    assert_true(value >= 1 and value < 4)
    assert_eq(result[2]:totable()[index], result[3]:totable()[index])
  end
  session:close()
end)

test("computes gamma gradients and stateless multinomial samples", function()
  local graph = tf.Graph.new()
  local alpha = tf.constant(graph, { 2, 3 }, "rgg_alpha", "float32")
  local sample = tf.constant(graph, { 1.5, 2.5 }, "rgg_sample", "float32")
  local grad = tf.random_gamma_grad(graph, alpha, sample, "rgg_op")
  local logits = tf.constant(graph, { { 1, 2, 3 } }, "sm_logits", "float32")
  local sampled = tf.stateless_multinomial(graph, logits, 3, { 1, 2 },
    "sm_op")
  local sampled_again = tf.stateless_multinomial(graph, logits, 3, { 1, 2 },
    "sm_op2")
  local session = tf.Session.new(graph)
  local result = session:run({}, { grad, sampled, sampled_again })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_true(result[1]:totable()[1] > 0)
  assert_eq(table.concat(result[2]:shape(), ","), "1,3")
  for index = 1, 3 do
    local value = result[2]:totable()[1][index]
    assert_true(value >= 0 and value < 3)
    assert_eq(value, result[3]:totable()[1][index])
  end
  session:close()
end)

test("samples stateless random V2 distributions", function()
  local graph = tf.Graph.new()
  local seed = tf.constant(graph, { 1, 2 }, "sv2_seed", "int32")
  local pair = tf.stateless_random_get_key_counter(graph, seed, "sv2_key")
  local alg = tf.stateless_random_get_alg(graph, "sv2_alg")
  local shape = { 2 }
  local uniform = tf.stateless_random_uniform_v2(graph, shape, pair[1],
    pair[2], alg, "sv2_uniform", "float32")
  local normal = tf.stateless_random_normal_v2(graph, shape, pair[1], pair[2],
    alg, "sv2_normal", "float32")
  local truncated = tf.stateless_random_truncated_normal_v2(graph, shape,
    pair[1], pair[2], alg, "sv2_truncated", "float32")
  local full_int = tf.stateless_random_uniform_full_int_v2(graph, shape,
    pair[1], pair[2], alg, "sv2_full_int", "int32")
  local alpha = tf.constant(graph, { 2, 2 }, "sv2_alpha", "float32")
  local gamma = tf.stateless_random_gamma_v3(graph, shape, pair[1], pair[2],
    alg, alpha, "sv2_gamma", "float32")
  local uniform_again = tf.stateless_random_uniform_v2(graph, shape, pair[1],
    pair[2], alg, "sv2_uniform2", "float32")
  local session = tf.Session.new(graph)
  local result = session:run({}, { uniform, normal, truncated, full_int,
    gamma, uniform_again })
  assert_eq(table.concat(result[1]:shape(), ","), "2")
  assert_eq(result[1]:dtype(), "float32")
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(result[4]:dtype(), "int32")
  assert_eq(table.concat(result[5]:shape(), ","), "2")
  assert_eq(result[1]:totable()[1], result[6]:totable()[1])
  session:close()
end)

test("updates strided slices and decodes padded raw bytes", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 1, 2, 3, 4 }, "ssu_input", "float32")
  local value = tf.constant(graph, { 8, 9 }, "ssu_value", "float32")
  local updated = tf.tensor_strided_slice_update(graph, input, { 1 },
    { 3 }, { 1 }, value, "ssu_op")
  local bytes = tf.constant(graph, string.char(1, 2), "dpr_bytes", "string")
  local decoded = tf.decode_padded_raw(graph, bytes, 2, "dpr_op", "uint8",
    true)
  local session = tf.Session.new(graph)
  local result = session:run({}, { updated, decoded })
  assert_eq(table.concat(result[1]:totable(), ","), "1,8,9,4")
  assert_eq(result[2]:dtype(), "uint8")
  assert_eq(table.concat(result[2]:totable(), ","), "1,2")
  session:close()
end)

test("computes bicubic resize and scale-translate gradients", function()
  local graph = tf.Graph.new()
  local original = tf.ones(graph, { 1, 2, 2, 1 }, "rsg_original",
    "float32")
  local grads = tf.ones(graph, { 1, 4, 4, 1 }, "rsg_grads", "float32")
  local bicubic = tf.resize_bicubic_grad(graph, grads, original, "rsg_bicubic")
  local same_grads = tf.ones(graph, { 1, 2, 2, 1 }, "rsg_same_grads",
    "float32")
  local scaled = tf.scale_and_translate_grad(graph, same_grads, original,
    { 1, 1 }, { 0, 0 }, "rsg_scaled")
  local session = tf.Session.new(graph)
  local result = session:run({}, { bicubic, scaled })
  assert_eq(table.concat(result[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_true(result[1]:totable()[1][1][1][1] > 0)
  session:close()
end)

test("computes mirror pad and reciprocal gradients", function()
  local graph = tf.Graph.new()
  local padded = tf.ones(graph, { 5 }, "mpg_input", "float32")
  local grad = tf.mirror_pad_grad(graph, padded, { { 0, 2 } }, "REFLECT",
    "mpg_op")
  local y = tf.constant(graph, { 2 }, "ig_y", "float32")
  local dy = tf.ones(graph, { 1 }, "ig_dy", "float32")
  local inv_grad = tf.inv_grad(graph, y, dy, "ig_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { grad, inv_grad })
  assert_eq(table.concat(result[1]:shape(), ","), "3")
  assert_eq(table.concat(result[1]:totable(), ","), "2,2,1")
  assert_true(math.abs(result[2]:totable()[1] - (-4)) < 1e-5)
  session:close()
end)

test("computes conjugate transpose, bitcount, list diff, and special ops", function()
  local graph = tf.Graph.new()
  local real = tf.constant(graph, { { 1 } }, "ct_real", "float32")
  local imag = tf.constant(graph, { { 2 } }, "ct_imag", "float32")
  local complex_input = tf.complex_tensor(graph, real, imag, "ct_input")
  local transposed = tf.conjugate_transpose(graph, complex_input, { 1, 0 },
    "ct_op")
  local bits = tf.population_count(graph,
    tf.constant(graph, { 7 }, "pc_input", "int32"), "pc_op")
  local diff = tf.list_diff(graph,
    tf.constant(graph, { 1, 2, 3 }, "ld_x", "int32"),
    tf.constant(graph, { 2 }, "ld_y", "int32"), "ld_op")
  local igamma = tf.igamma_grad_a(graph, tf.constant(graph, { 2 }, "iga_a",
    "float32"), tf.constant(graph, { 1 }, "iga_x", "float32"), "iga_op")
  local dawsn = tf.dawsn(graph, tf.constant(graph, { 0 }, "dawsn_x",
    "float32"), "dawsn_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { transposed, bits, diff[1], diff[2],
    igamma, dawsn })
  assert_eq(result[1]:dtype(), "complex64")
  assert_true(math.abs(result[1]:totable()[1][1].imag + 2) < 1e-5)
  assert_eq(result[2]:dtype(), "uint8")
  assert_eq(result[2]:totable()[1], 3)
  assert_eq(table.concat(result[3]:totable(), ","), "1,3")
  assert_eq(table.concat(result[4]:totable(), ","), "0,2")
  assert_eq(table.concat(result[5]:shape(), ","), "1")
  assert_true(math.abs(result[6]:totable()[1]) < 1e-6)
  session:close()
end)

test("partitions, stitches, concatenates, and fingerprints tensors", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, { 1, 2, 3 }, "dp_data", "int32")
  local partitions = tf.constant(graph, { 0, 1, 0 }, "dp_parts", "int32")
  local split = tf.dynamic_partition(graph, data, partitions, 2, "dp_op")
  local stitch = tf.dynamic_stitch(graph, {
    tf.constant(graph, { 0, 1 }, "ds_i1", "int32"),
    tf.constant(graph, { 2 }, "ds_i2", "int32"),
  }, {
    tf.constant(graph, { 1, 2 }, "ds_v1", "int32"),
    tf.constant(graph, { 3 }, "ds_v2", "int32"),
  }, "ds_op")
  local concat = tf.parallel_concat(graph, {
    tf.constant(graph, { 1, 2 }, "pc_v1", "int32"),
    tf.constant(graph, { 3, 4 }, "pc_v2", "int32"),
  }, { 4 }, "pc_op")
  local printed = tf.fingerprint(graph,
    tf.constant(graph, { 1, 2 }, "fp_data", "int32"), "farmhash64", "fp_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { split[1], split[2], stitch, concat,
    printed })
  assert_eq(table.concat(result[1]:totable(), ","), "1,3")
  assert_eq(table.concat(result[2]:totable(), ","), "2")
  assert_eq(table.concat(result[3]:totable(), ","), "1,2,3")
  assert_eq(table.concat(result[4]:totable(), ","), "1,2,3,4")
  assert_eq(result[5]:dtype(), "uint8")
  session:close()
end)

test("computes special unary functions and LRN gradients", function()
  local graph = tf.Graph.new()
  local one = tf.constant(graph, { 1 }, "su_one", "float32")
  local zero = tf.constant(graph, { 0 }, "su_zero", "float32")
  local expint = tf.expint(graph, one, "su_expint")
  local fcos = tf.fresnel_cos(graph, zero, "su_fcos")
  local fsin = tf.fresnel_sin(graph, zero, "su_fsin")
  local spence = tf.spence(graph, one, "su_spence")
  local image = tf.ones(graph, { 1, 2, 2, 2 }, "lrng_image", "float32")
  local lrn_grad = tf.lrn_grad(graph, image, image, image, "lrng_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { expint, fcos, fsin, spence, lrn_grad })
  assert_true(result[1]:totable()[1] == result[1]:totable()[1])
  assert_true(math.abs(result[2]:totable()[1]) < 1e-5)
  assert_true(math.abs(result[3]:totable()[1]) < 1e-5)
  assert_true(result[4]:totable()[1] == result[4]:totable()[1])
  assert_eq(table.concat(result[5]:shape(), ","), "1,2,2,2")
  session:close()
end)

test("quantizes and dequantizes with V4 and computes gradients", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, -0.5 }, "qdq_input", "float32")
  local minimum = tf.constant(graph, -1, "qdq_min", "float32")
  local maximum = tf.constant(graph, 1, "qdq_max", "float32")
  local quantized = tf.quantize_and_dequantize_v4(graph, input, minimum,
    maximum, "qdq_op", "float32",
    { range_given = true, num_bits = 8, signed_input = true })
  local gradients = tf.ones(graph, { 2 }, "qdq_grads", "float32")
  local grad = tf.quantize_and_dequantize_v4_grad(graph, gradients, input,
    minimum, maximum, "qdq_grad_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized, grad[1], grad[2], grad[3] })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 0.02)
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(result[3]:dtype(), "float32")
  assert_eq(result[4]:dtype(), "float32")
  session:close()
end)

test("computes QDQ V3 and fake-quant gradients", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, -0.5 }, "q3_input", "float32")
  local minimum = tf.constant(graph, -1, "q3_min", "float32")
  local maximum = tf.constant(graph, 1, "q3_max", "float32")
  local quantized = tf.quantize_and_dequantize_v3(graph, input, minimum,
    maximum, 8, "q3_op", "float32", { range_given = true })
  local gradients = tf.ones(graph, { 2 }, "fq_grads", "float32")
  local args_grad = tf.fake_quant_with_min_max_args_gradient(graph, gradients,
    input, "fq_args_op", { min = -1, max = 1 })
  local vars_grad = tf.fake_quant_with_min_max_vars_gradient(graph, gradients,
    input, minimum, maximum, "fq_vars_op")
  local min_vec = tf.constant(graph, { -1, -1 }, "fq_min_vec", "float32")
  local max_vec = tf.constant(graph, { 1, 1 }, "fq_max_vec", "float32")
  local per_channel = tf.fake_quant_with_min_max_vars_per_channel_gradient(
    graph, gradients, input, min_vec, max_vec, "fq_channel_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized, args_grad, vars_grad[1],
    vars_grad[2], vars_grad[3], per_channel[1], per_channel[3] })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 0.02)
  assert_eq(table.concat(result[2]:shape(), ","), "2")
  assert_eq(table.concat(result[3]:shape(), ","), "2")
  for index = 4, 7 do assert_eq(result[index]:dtype(), "float32") end
  session:close()
end)

test("decodes uncompressed data and JSON examples", function()
  local graph = tf.Graph.new()
  local data = tf.constant(graph, "abc", "dc_data", "string")
  local decoded = tf.decode_compressed(graph, data, "", "dc_op")
  local json = tf.constant(graph,
    '{"features":{"feature":{"a":{"float_list":{"value":[1.0]}}}}}',
    "dj_json", "string")
  local binary = tf.decode_json_example(graph, json, "dj_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { decoded, binary })
  assert_eq(result[1]:totable(), "abc")
  assert_eq(result[2]:dtype(), "string")
  assert_true(#result[2]:totable() > 0)
  session:close()
end)

test("maps data formats, norms, tile gradients, and numerics V2", function()
  local graph = tf.Graph.new()
  local dims = tf.constant(graph, { 0, 1, 2, 3 }, "df_dims", "int32")
  local mapped = tf.data_format_dim_map(graph, dims, "NHWC", "NCHW",
    "df_map")
  local vec = tf.constant(graph, { 1, 2, 3, 4 }, "df_vec", "int32")
  local permuted = tf.data_format_vec_permute(graph, vec, "NHWC", "NCHW",
    "df_perm")
  local matrix = tf.constant(graph, { { 3, 4 } }, "en_matrix", "float32")
  local norm = tf.euclidean_norm(graph, matrix, { 1 }, "en_op")
  local tiled = tf.ones(graph, { 4 }, "tg_input", "float32")
  local tile_grad = tf.tile_grad(graph, tiled, { 2 }, "tg_op")
  local checked = tf.check_numerics_v2(graph,
    tf.constant(graph, { 1 }, "cn_input", "float32"), "ok", "cn_op")
  local session = tf.Session.new(graph)
  local result = session:run({}, { mapped, permuted, norm, tile_grad,
    checked })
  assert_eq(table.concat(result[1]:totable(), ","), "0,2,3,1")
  assert_eq(table.concat(result[2]:totable(), ","), "1,4,2,3")
  assert_true(math.abs(result[3]:totable()[1] - 5) < 1e-6)
  assert_eq(table.concat(result[4]:shape(), ","), "2")
  assert_eq(table.concat(result[4]:totable(), ","), "2,2")
  assert_true(math.abs(result[5]:totable()[1] - 1) < 1e-6)
  session:close()
end)

test("accumulates inputs with shape and computes MFCC", function()
  local graph = tf.Graph.new()
  local sum = tf.accumulate_n_v2(graph, {
    tf.constant(graph, { 1, 2 }, "anv_a", "float32"),
    tf.constant(graph, { 3, 4 }, "anv_b", "float32"),
  }, { 2 }, "anv_op")
  local spectrogram = tf.ones(graph, { 1, 1, 16 }, "mfcc_spec", "float32")
  local coeffs = tf.mfcc(graph, spectrogram, 16000, "mfcc_op",
    { filterbank_channel_count = 4, dct_coefficient_count = 2 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { sum, coeffs })
  assert_eq(table.concat(result[1]:totable(), ","), "4,6")
  assert_eq(result[2]:dtype(), "float32")
  assert_eq(table.concat(result[2]:shape(), ","), "1,1,2")
  session:close()
end)

test("quantizes and dequantizes with V2 attributes", function()
  local graph = tf.Graph.new()
  local input = tf.constant(graph, { 0.5, -0.5 }, "q2_input", "float32")
  local minimum = tf.constant(graph, -1, "q2_min", "float32")
  local maximum = tf.constant(graph, 1, "q2_max", "float32")
  local quantized = tf.quantize_and_dequantize_v2(graph, input, minimum,
    maximum, "q2_op", "float32", { range_given = true, num_bits = 8 })
  local session = tf.Session.new(graph)
  local result = session:run({}, { quantized })
  assert_true(math.abs(result[1]:totable()[1] - 0.5) < 0.02)
  session:close()
end)

test("computes dilation2d and its gradients", function()
  local graph = tf.Graph.new()
  local input = tf.ones(graph, { 1, 2, 2, 1 }, "d2_input", "float32")
  local filter = tf.ones(graph, { 2, 2, 1 }, "d2_filter", "float32")
  local output = tf.dilation2d(graph, input, filter, { 1, 1, 1, 1 },
    { 1, 1, 1, 1 }, "VALID", "d2_op")
  local grad_input = tf.dilation2d_backprop_input(graph, input, filter,
    output, { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "VALID", "d2_gi")
  local grad_filter = tf.dilation2d_backprop_filter(graph, input, filter,
    output, { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "VALID", "d2_gf")
  local session = tf.Session.new(graph)
  local result = session:run({}, { output, grad_input, grad_filter })
  assert_eq(table.concat(result[1]:shape(), ","), "1,1,1,1")
  assert_eq(math.abs(result[1]:totable()[1][1][1][1]), 2)
  assert_eq(table.concat(result[2]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(result[3]:shape(), ","), "2,2,1")
  session:close()
end)
