local tf = require("tensorflow")

test("executes eager constants and arithmetic", function()
  local context = tf.eager.Context.new()
  local a = context:constant({ { 1, 2 }, { 3, 4 } })
  local b = context:constant({ { 10, 20 }, { 30, 40 } })
  local sum = context:add(a, b)
  assert_eq(table.concat(sum:shape(), ","), "2,2")
  local values = sum:totable()
  assert_eq(values[1][1], 11)
  assert_eq(values[2][2], 44)
  local product = context:matmul(a, b)
  assert_eq(product:totable()[1][1], 70)
  local transposed = context:matmul(
    context:constant({ { 1, 2, 3 }, { 4, 5, 6 } }),
    context:constant({ { 1, 0, 1, 2 }, { 0, 1, 1, 2 } }),
    { transpose_a = true })
  assert_eq(table.concat(transposed:shape(), ","), "3,4")
  local contracted = context:tensordot(
    context:constant({ { 1, 2, 3 }, { 4, 5, 6 } }),
    context:constant({ { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } }), 1)
  assert_eq(table.concat(contracted:shape(), ","), "2,4")
  assert_eq(contracted:totable()[1][1], 1)
  local matrix_t = context:matrix_transpose(
    context:constant({ { 1, 2, 3 }, { 4, 5, 6 } }))
  assert_eq(table.concat(matrix_t:shape(), ","), "3,2")
  assert_eq(matrix_t:totable()[1][2], 4)
  local relu = context:relu(context:sub(a, b))
  assert_eq(relu:totable()[1][1], 0)
  context:close()
end)

test("rejects eager use after close", function()
  local context = tf.eager.Context.new()
  context:close()
  assert_error(function() context:constant({ 1 }) end, "closed")
end)

test("reshapes eager tensors", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 1, 2 }, { 3, 4 } })
  local reshaped = context:reshape(value, { 4 })
  assert_eq(table.concat(reshaped:shape(), ","), "4")
  assert_eq(reshaped:totable()[4], 4)
  context:close()
end)

test("divides and casts eager tensors", function()
  local context = tf.eager.Context.new()
  local quotient = context:div(context:constant({ 8, 9 }),
    context:constant({ 2, 3 }))
  assert_eq(table.concat(quotient:shape(), ","), "2")
  assert_eq(quotient:totable()[1], 4)
  assert_eq(quotient:totable()[2], 3)
  local cast = context:cast(context:constant({ 1.9, -2.2 }), "int32")
  assert_eq(cast:dtype(), "int32")
  assert_eq(cast:totable()[1], 1)
  assert_eq(cast:totable()[2], -2)
  context:close()
end)

test("transposes, expands, and squeezes eager tensors", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  local transposed = context:transpose(value, { 1, 0 })
  assert_eq(table.concat(transposed:shape(), ","), "3,2")
  assert_eq(transposed:totable()[1][2], 4)
  local expanded = context:expand_dims(value, 0)
  assert_eq(table.concat(expanded:shape(), ","), "1,2,3")
  local squeezed = context:squeeze(expanded, 0)
  assert_eq(table.concat(squeezed:shape(), ","), "2,3")
  assert_eq(squeezed:totable()[2][3], 6)
  context:close()
end)

test("reduces and takes eager argmax", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 1, 2, 3 }, { 6, 5, 4 } })
  local sum = context:reduce_sum(value, { 0 })
  assert_eq(table.concat(sum:shape(), ","), "3")
  assert_eq(sum:totable()[2], 7)
  local kept = context:reduce_sum(value, { 1 }, true)
  assert_eq(table.concat(kept:shape(), ","), "2,1")
  assert_eq(kept:totable()[2][1], 15)
  local indices = context:argmax(value, 1, "int32")
  assert_eq(indices:dtype(), "int32")
  assert_eq(indices:totable()[1], 2)
  assert_eq(indices:totable()[2], 0)
  context:close()
end)

test("takes eager argmin, relu6, add_n, and log-sum-exp", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 0, 1 }, { 1000, 1000 } })
  local minimum = context:argmin(context:constant({ 3, 1, 2 }), 0, "int32")
  assert_eq(minimum:dtype(), "int32")
  assert_eq(minimum:totable(), 1)
  local clipped = context:relu6(context:constant({ -1, 2, 9 }))
  assert_eq(table.concat(clipped:totable(), ","), "0,2,6")
  local summed = context:add_n({ context:constant({ 1, 2 }),
    context:constant({ 3, 4 }) })
  assert_eq(table.concat(summed:totable(), ","), "4,6")
  local lse = context:reduce_logsumexp(value, { 1 })
  assert_eq(table.concat(lse:shape(), ","), "2")
  assert_true(math.abs(lse:totable()[1] - math.log(1 + math.exp(1))) < 1e-5)
  assert_true(math.abs(lse:totable()[2] - (1000 + math.log(2))) < 1e-4)
  local kept = context:reduce_logsumexp(value, { 1 }, true)
  assert_eq(table.concat(kept:shape(), ","), "2,1")
  assert_error(function() context:add_n({}) end, "non-empty")
  assert_error(function() context:reduce_logsumexp(value, 1) end, "axes")
  assert_error(function() context:argmin(value, 0.5) end, "integer axis")
  context:close()
end)

test("executes eager batch matmul, fill, range, and linspace", function()
  local context = tf.eager.Context.new()
  local a = context:constant({ { { 1, 2, 3 }, { 4, 5, 6 } },
    { { 1, 0, 0 }, { 0, 1, 0 } } })
  local b = context:constant({ { { 1, 0 }, { 0, 1 }, { 1, 1 } },
    { { 1, 2 }, { 3, 4 }, { 5, 6 } } })
  local product = context:batch_matmul(a, b)
  assert_eq(table.concat(product:shape(), ","), "2,2,2")
  assert_eq(product:totable()[1][1][1], 4)
  assert_eq(product:totable()[1][2][2], 11)
  local adjoint = context:batch_matmul(
    context:constant({ { 1, 2 }, { 3, 4 }, { 5, 6 } }),
    context:constant({ { 1, 0 }, { 0, 1 }, { 1, 1 } }), { adj_x = true })
  assert_eq(adjoint:totable()[1][1], 6)
  assert_eq(adjoint:totable()[2][2], 10)
  local einsum = context:einsum("ij,jk->ik", {
    context:constant({ { 1, 2, 3 }, { 4, 5, 6 } }),
    context:constant({ { 1, 2 }, { 3, 4 }, { 5, 6 } }),
  })
  assert_eq(einsum:totable()[1][1], 22)
  assert_eq(einsum:totable()[2][2], 64)
  local filled = context:fill({ 2, 3 }, 7)
  assert_eq(table.concat(filled:shape(), ","), "2,3")
  assert_eq(filled:totable()[2][3], 7)
  local scalar = context:fill({}, 3)
  assert_eq(#scalar:shape(), 0)
  assert_eq(scalar:totable(), 3)
  local sequence = context:range(1, 6, 2, "int32")
  assert_eq(sequence:dtype(), "int32")
  assert_eq(table.concat(sequence:totable(), ","), "1,3,5")
  local spaced = context:linspace(0, 1, 5)
  assert_eq(table.concat(spaced:totable(), ","), "0,0.25,0.5,0.75,1")
  local log_values = context:log_softmax(context:constant({ 0, 1, 2 })):totable()
  assert_true(math.abs(math.exp(log_values[1]) + math.exp(log_values[2]) +
    math.exp(log_values[3]) - 1) < 1e-6)
  assert_error(function()
    context:batch_matmul(a, b, { adj_x = "yes" })
  end, "boolean")
  assert_error(function() context:einsum("", { a }) end, "equation")
  assert_error(function() context:fill("dims", 1) end, "dims table")
  assert_error(function() context:linspace(0, 1, 0) end, "positive")
  context:close()
end)

test("executes eager math, sign, and variance reductions", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ -1.4, 0.6, 2.7 })
  assert_eq(table.concat(context:floor(value):totable(), ","), "-2,0,2")
  assert_eq(table.concat(context:ceil(value):totable(), ","), "-1,1,3")
  assert_eq(table.concat(context:round(value):totable(), ","), "-1,1,3")
  assert_eq(table.concat(context:sign(value):totable(), ","), "-1,1,1")
  local positive = context:constant({ 4, 9 })
  local reciprocal = context:reciprocal(positive):totable()
  assert_eq(reciprocal[1], 0.25)
  assert_true(math.abs(reciprocal[2] - 1 / 9) < 1e-6)
  local roots = context:rsqrt(positive):totable()
  assert_true(math.abs(roots[1] - 0.5) < 1e-6)
  assert_true(math.abs(roots[2] - 1 / 3) < 1e-6)
  local matrix = context:constant({ { 1, 2, 3 }, { 2, 4, 6 } })
  local variance = context:reduce_variance(matrix, { 1 })
  assert_true(math.abs(variance:totable()[1] - 2 / 3) < 1e-6)
  assert_true(math.abs(variance:totable()[2] - 8 / 3) < 1e-6)
  local stddev = context:reduce_stddev(matrix, { 1 }, true)
  assert_eq(table.concat(stddev:shape(), ","), "2,1")
  assert_true(math.abs(stddev:totable()[2][1] - math.sqrt(8 / 3)) < 1e-6)
  assert_error(function() context:reduce_variance(matrix, 1) end, "axes")
  assert_error(function() context:reduce_stddev(matrix, { 0.5 }) end,
    "integers")
  context:close()
end)

test("executes eager Softsign/SELU and sequence transforms", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ -1, 0, 2 })
  local soft = context:softsign(values):totable()
  assert_true(math.abs(soft[1] + 0.5) < 1e-6)
  assert_eq(soft[2], 0)
  assert_true(math.abs(soft[3] - 2 / 3) < 1e-6)
  local scale = 1.0507009873554805
  local alpha = 1.6732632423543772
  local selu = context:selu(values):totable()
  assert_true(math.abs(selu[1] - scale * alpha * (math.exp(-1) - 1)) < 1e-5)
  assert_true(math.abs(selu[3] - scale * 2) < 1e-5)
  local inverse = context:invert_permutation(
    context:constant({ 2, 0, 1 }, "int32"))
  assert_eq(table.concat(inverse:totable(), ","), "1,2,0")
  local sequence = context:constant({
    { { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { { 7, 8 }, { 9, 10 }, { 11, 12 } },
  })
  local reversed = context:reverse_sequence(sequence,
    context:constant({ 2, 3 }, "int32"), 1, 0)
  assert_eq(table.concat(reversed:totable()[1][1], ","), "3,4")
  assert_eq(table.concat(reversed:totable()[2][1], ","), "11,12")
  assert_error(function()
    context:reverse_sequence(sequence, context:constant({ 2, 3 }, "int32"),
      -1, 0)
  end, "non-negative")
  context:close()
end)

test("executes eager norms and batched diagonals", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  local l2 = context:norm(matrix, { 1 }, "l2")
  assert_true(math.abs(l2:totable()[1] - math.sqrt(14)) < 1e-6)
  assert_true(math.abs(l2:totable()[2] - math.sqrt(77)) < 1e-6)
  local l1 = context:norm(matrix, { 1 }, "l1")
  assert_eq(table.concat(l1:totable(), ","), "6,15")
  local diagonal = context:matrix_diag(matrix)
  assert_eq(table.concat(diagonal:shape(), ","), "2,3,3")
  assert_eq(diagonal:totable()[2][3][3], 6)
  local extracted = context:matrix_diag_part(diagonal)
  assert_eq(table.concat(extracted:shape(), ","), "2,3")
  assert_eq(table.concat(extracted:totable()[1], ","), "1,2,3")
  assert_error(function() context:norm(matrix, { 1 }, "l3") end, "ord")
  context:close()
end)

test("normalizes eager tensors by their L2 norm", function()
  local context = tf.eager.Context.new()
  local normalized = context:l2_normalize(
    context:constant({ { 3, 4 }, { 0, 0 } }), 1)
  local values = normalized:totable()
  assert_true(math.abs(values[1][1] - 0.6) < 1e-5)
  assert_true(math.abs(values[1][2] - 0.8) < 1e-5)
  assert_eq(table.concat(values[2], ","), "0,0")
  assert_error(function()
    context:l2_normalize(context:constant({ 1, 2 }), { 0.5 })
  end, "axes")
  context:close()
end)

test("executes eager broadcast, roll, and matrix band ops", function()
  local context = tf.eager.Context.new()
  local broadcast = context:broadcast_to(context:constant({ 7, 8 }), { 3, 2 })
  assert_eq(table.concat(broadcast:shape(), ","), "3,2")
  assert_eq(table.concat(broadcast:totable()[2], ","), "7,8")
  local rolled = context:roll(context:constant({ 1, 2, 3, 4 }, "int32"), 1, 0)
  assert_eq(table.concat(rolled:totable(), ","), "4,1,2,3")
  local matrix = context:constant({ { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } })
  local band = context:matrix_band_part(matrix, -1, 0)
  assert_eq(table.concat(band:totable()[2], ","), "4,5,0")
  local replaced = context:matrix_set_diag(matrix,
    context:constant({ 9, 8, 7 }))
  assert_eq(table.concat(replaced:totable()[1], ","), "9,2,3")
  assert_error(function() context:broadcast_to(matrix, {}) end, "non-empty")
  assert_error(function() context:roll(matrix, { 1, 2 }, 0) end, "match")
  context:close()
end)

test("executes eager linear algebra and zero/one constructors", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 4, 7 }, { 2, 6 } })
  local inverse = context:matrix_inverse(matrix)
  assert_true(math.abs(inverse:totable()[1][1] - 0.6) < 1e-5)
  assert_true(math.abs(inverse:totable()[2][2] - 0.4) < 1e-5)
  local determinant = context:matrix_determinant(matrix)
  assert_true(math.abs(determinant:totable() - 10) < 1e-5)
  local root = context:matrix_square_root(
    context:constant({ { 4, 0 }, { 0, 9 } })):totable()
  assert_true(math.abs(root[1][1] - 2) < 1e-5)
  assert_true(math.abs(root[2][2] - 3) < 1e-5)
  local logm = context:matrix_logarithm(context:constant({
    { tf.complex(1, 0), tf.complex(0, 0) },
    { tf.complex(0, 0), tf.complex(1, 0) },
  })):totable()
  assert_true(math.abs(logm[1][1].real) < 1e-5)
  assert_true(math.abs(logm[2][2].imag) < 1e-5)
  assert_eq(context:matrix_rank(
    context:constant({ { 1, 0 }, { 0, 0 } })):totable(), 1)
  local matvec = context:matvec(
    context:constant({ { 1, 2 }, { 3, 4 } }),
    context:constant({ 5, 6 })):totable()
  assert_eq(table.concat(matvec, ","), "17,39")
  local vecmat = context:vecmat(
    context:constant({ 1, 2 }),
    context:constant({ { 3, 4 }, { 5, 6 } })):totable()
  assert_eq(table.concat(vecmat, ","), "13,16")
  local outer = context:outer(context:constant({ 1, 2 }),
    context:constant({ 3, 4, 5 })):totable()
  assert_eq(table.concat(outer[1], ","), "3,4,5")
  local powered = context:matrix_power(
    context:constant({ { 1, 2 }, { 0, 1 } }), 2):totable()
  assert_eq(table.concat(powered[1], ","), "1,4")
  local power_identity = context:matrix_power(
    context:constant({ { 1, 2 }, { 0, 1 } }), 0):totable()
  assert_eq(table.concat(power_identity[1], ","), "1,0")
  local matrix_exp = context:matrix_exponential(
    context:constant({ { 0.1, 0 }, { 0, 0.2 } })):totable()
  assert_true(math.abs(matrix_exp[1][1] - math.exp(0.1)) < 1e-4)
  assert_true(math.abs(matrix_exp[2][2] - math.exp(0.2)) < 1e-4)
  local global_norm = context:global_norm({
    context:constant({ 3, 4 }), context:constant({ 12 }),
  }):totable()
  assert_true(math.abs(global_norm - 13) < 1e-5)
  local logdet_pair = context:log_matrix_determinant(matrix)
  assert_true(math.abs(logdet_pair[1]:totable() - 1) < 1e-5)
  assert_true(math.abs(
    context:logdet(matrix):totable() - math.log(10)) < 1e-5)
  local slogdet = context:slogdet(matrix)
  assert_true(math.abs(slogdet[1]:totable() - 1) < 1e-5)
  assert_true(math.abs(slogdet[2]:totable() - math.log(10)) < 1e-5)
  assert_true(math.abs(context:trace(matrix):totable() - 10) < 1e-5)
  local tri = context:tridiagonal_solve(
    context:constant({ { 0, 0 }, { 2, 2 }, { 0, 0 } }),
    context:constant({ { 1 }, { 1 } }))
  assert_true(math.abs(tri:totable()[1][1] - 0.5) < 1e-5)
  local tri_product = context:tridiagonal_matmul(
    context:constant({ { { 1, 1 } } }), context:constant({ { { 2, 2 } } }),
    context:constant({ { { 3, 3 } } }),
    context:constant({ { { 1, 2 }, { 3, 4 } } }))
  assert_eq(tri_product:totable()[1][1][1], 5)
  local solution = context:matrix_solve(
    context:constant({ { 2, 0 }, { 0, 4 } }),
    context:constant({ { 2 }, { 8 } }))
  assert_true(math.abs(solution:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(solution:totable()[2][1] - 2) < 1e-5)
  local identity = context:eye(3, "float64")
  assert_eq(table.concat(identity:shape(), ","), "3,3")
  assert_eq(identity:dtype(), "float64")
  assert_eq(table.concat(identity:totable()[2], ","), "0,1,0")
  assert_error(function() context:eye(0) end, "positive")
  local least_squares = context:matrix_solve_ls(
    context:constant({ { 2, 0 }, { 0, 4 } }),
    context:constant({ { 2 }, { 8 } }), 0)
  assert_true(math.abs(least_squares:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(least_squares:totable()[2][1] - 2) < 1e-5)
  assert_error(function()
    context:matrix_solve_ls(matrix, matrix, -1)
  end, "non-negative")
  local zeros = context:zeros({ 2, 3 }, "int32")
  assert_eq(zeros:dtype(), "int32")
  assert_eq(table.concat(zeros:totable()[1], ","), "0,0,0")
  local ones = context:ones({ 2 }, "float64")
  assert_eq(ones:dtype(), "float64")
  assert_eq(table.concat(ones:totable(), ","), "1,1")
  context:close()
end)

test("executes eager cholesky, triangular solve, QR, and bincount", function()
  local context = tf.eager.Context.new()
  local cholesky = context:cholesky(context:constant({ { 4, 2 }, { 2, 3 } }))
  assert_true(math.abs(cholesky:totable()[1][1] - 2) < 1e-5)
  assert_true(math.abs(cholesky:totable()[2][1] - 1) < 1e-5)
  assert_true(math.abs(cholesky:totable()[2][2] - math.sqrt(2)) < 1e-5)
  local chol_solve = context:cholesky_solve(
    context:constant({ { 2, 0 }, { 0, 3 } }),
    context:constant({ { 2 }, { 3 } })):totable()
  assert_true(math.abs(chol_solve[1][1] - 0.5) < 1e-5)
  assert_true(math.abs(chol_solve[2][1] - 1 / 3) < 1e-5)
  local triangular = context:matrix_triangular_solve(
    context:constant({ { 2, 0 }, { 1, 2 } }),
    context:constant({ { 2 }, { 3 } }), true, false)
  assert_true(math.abs(triangular:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(triangular:totable()[2][1] - 1) < 1e-5)
  local qr = context:qr(context:constant({ { 1, 2 }, { 3, 4 } }), true)
  assert_eq(#qr, 2)
  local product = context:matmul(qr[1], qr[2])
  assert_true(math.abs(product:totable()[1][1] - 1) < 1e-5)
  assert_true(math.abs(product:totable()[2][2] - 4) < 1e-5)
  local lu = context:lu(context:constant({ { 4, 3 }, { 6, 3 } }))
  assert_true(math.abs(lu[1]:totable()[1][1] - 6) < 1e-5)
  assert_eq(table.concat(lu[2]:totable(), ","), "1,0")
  local bins = context:bincount(context:constant({ 0, 1, 1, 3 }, "int32"), 5,
    context:constant({ 1, 2, 3, 4 }, "int32"))
  assert_eq(table.concat(bins:totable(), ","), "1,5,0,4,0")
  assert_error(function()
    context:bincount(context:constant({ 0 }, "int32"), 0)
  end, "positive")
  context:close()
end)

test("executes eager sorted segment reductions", function()
  local context = tf.eager.Context.new()
  local data = context:constant({ 1, 2, 3, 4 })
  local ids = context:constant({ 0, 0, 1, 1 }, "int32")
  assert_eq(table.concat(context:segment_sum(data, ids):totable(), ","),
    "3,7")
  assert_eq(table.concat(context:segment_mean(data, ids):totable(), ","),
    "1.5,3.5")
  assert_eq(table.concat(context:segment_min(data, ids):totable(), ","),
    "1,3")
  assert_eq(table.concat(context:segment_max(data, ids):totable(), ","),
    "2,4")
  assert_eq(table.concat(context:segment_prod(data, ids):totable(), ","),
    "2,12")
  context:close()
end)

test("executes eager sparse segment reductions", function()
  local context = tf.eager.Context.new()
  local data = context:constant({ 1, 2, 3 })
  local indices = context:constant({ 0, 2 }, "int32")
  local ids = context:constant({ 0, 1 }, "int32")
  assert_eq(table.concat(
    context:sparse_segment_sum(data, indices, ids):totable(), ","), "1,3")
  assert_eq(table.concat(
    context:sparse_segment_mean(data, indices, ids):totable(), ","), "1,3")
  assert_eq(table.concat(
    context:sparse_segment_sqrt_n(data, indices, ids):totable(), ","), "1,3")
  context:close()
end)

test("executes eager sparse segments with explicit size", function()
  local context = tf.eager.Context.new()
  local data = context:constant({ 1, 2, 3 })
  local indices = context:constant({ 0, 2 }, "int32")
  local ids = context:constant({ 0, 1 }, "int32")
  assert_eq(table.concat(context:sparse_segment_sum_with_num_segments(data,
    indices, ids, 4):totable(), ","), "1,3,0,0")
  assert_eq(table.concat(context:sparse_segment_mean_with_num_segments(data,
    indices, ids, 4):totable(), ","), "1,3,0,0")
  assert_eq(table.concat(context:sparse_segment_sqrt_n_with_num_segments(data,
    indices, ids, 4):totable(), ","), "1,3,0,0")
  context:close()
end)

test("executes eager unsorted segment reductions", function()
  local context = tf.eager.Context.new()
  local data = context:constant({ 1, 2, 3, 4 })
  local ids = context:constant({ 1, 0, 1, 0 }, "int32")
  assert_eq(table.concat(
    context:unsorted_segment_sum(data, ids, 2):totable(), ","), "6,4")
  assert_eq(table.concat(
    context:unsorted_segment_min(data, ids, 2):totable(), ","), "2,1")
  assert_eq(table.concat(
    context:unsorted_segment_max(data, ids, 2):totable(), ","), "4,3")
  assert_eq(table.concat(
    context:unsorted_segment_prod(data, ids, 2):totable(), ","), "8,3")
  local words = context:constant({ "a", "b", "c" })
  local word_ids = context:constant({ 0, 0, 1 }, "int32")
  local joined = context:unsorted_segment_join(words, word_ids, 2, "-")
  assert_eq(table.concat(joined:totable(), ","), "a-b,c")
  assert_error(function()
    context:unsorted_segment_sum(data, ids, 0)
  end, "positive")
  context:close()
end)

test("executes eager per-image standardization", function()
  local context = tf.eager.Context.new()
  local images = context:constant({ { { { 1 }, { 2 } }, { { 3 }, { 4 } } } })
  local result = context:per_image_standardization(images):totable()[1]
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
    context:per_image_standardization(images, 0)
  end, "positive")
  context:close()
end)

test("executes eager numeric checks", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 1, 2 })
  assert_eq(table.concat(context:check_numerics(values, "bad"):totable(), ","),
    "1,2")
  assert_error(function()
    context:check_numerics(context:constant({ 0 / 0, 1 }), "bad numbers")
  end, "bad numbers")
  context:close()
end)

test("executes eager gamma adjustment", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 1, 4, 9 })
  assert_eq(table.concat(context:adjust_gamma(values, 0.5):totable(), ","),
    "1,2,3")
  assert_eq(table.concat(context:pow(values, 2):totable(), ","),
    "1,16,81")
  assert_error(function() context:adjust_gamma(values, 0) end, "positive")
  context:close()
end)

test("executes eager image resizing", function()
  local context = tf.eager.Context.new()
  local images = context:constant({ { { { 1 }, { 2 } }, { { 3 }, { 4 } } } })
  local bilinear = context:resize_bilinear(images, { 4, 4 })
  local nearest = context:resize_nearest_neighbor(images, { 4, 4 })
  local bicubic = context:resize_bicubic(images, { 4, 4 })
  local area = context:resize_area(images, { 4, 4 })
  local crops = context:crop_and_resize(images,
    context:constant({ { 0, 0, 1, 1 } }, "float32"),
    context:constant({ 0 }, "int32"), { 2, 2 })
  assert_eq(table.concat(crops:shape(), ","), "1,2,2,1")
  assert_true(math.abs(crops:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(crops:totable()[1][2][2][1] - 4) < 1e-5)
  assert_error(function()
    context:crop_and_resize(images, context:constant({ { 0, 0, 1, 1 } }),
      context:constant({ 0 }, "int32"), { 2, 2 }, { method = "cubic" })
  end, "method")
  assert_eq(table.concat(bilinear:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(nearest:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(bicubic:shape(), ","), "1,4,4,1")
  assert_eq(table.concat(area:shape(), ","), "1,4,4,1")
  assert_true(math.abs(bilinear:totable()[1][1][1][1] - 1) < 1e-5)
  assert_eq(nearest:totable()[1][4][4][1], 4)
  assert_true(math.abs(bicubic:totable()[1][1][1][1] - 1) < 1e-5)
  assert_true(math.abs(area:totable()[1][4][4][1] - 4) < 1e-5)
  local grid = context:constant({ {
    { { 1 }, { 2 }, { 3 }, { 4 } },
    { { 5 }, { 6 }, { 7 }, { 8 } },
    { { 9 }, { 10 }, { 11 }, { 12 } },
    { { 13 }, { 14 }, { 15 }, { 16 } },
  } })
  local center = context:central_crop(grid, 0.5)
  assert_eq(table.concat(center:shape(), ","), "1,2,2,1")
  assert_eq(center:totable()[1][1][1][1], 6)
  local padded = context:pad_to_bounding_box(images, 1, 1, 3, 3)
  assert_eq(table.concat(padded:shape(), ","), "1,3,3,1")
  assert_eq(padded:totable()[1][2][2][1], 1)
  local flat = context:constant({ { { { 1 }, { 2 }, { 3 } },
    { { 4 }, { 5 }, { 6 } } } })
  local flipped = context:flip_left_right(flat):totable()[1]
  assert_eq(flipped[1][1][1], 3)
  assert_eq(flipped[2][1][1], 6)
  local vertical = context:flip_up_down(flat):totable()[1]
  assert_eq(vertical[1][1][1], 4)
  assert_eq(vertical[2][1][1], 1)
  local transposed = context:transpose_image(flat)
  assert_eq(table.concat(transposed:shape(), ","), "1,3,2,1")
  assert_eq(transposed:totable()[1][1][2][1], 4)
  local pixel = context:constant({ { { { 0.5, 0.2, 0.1 } } } })
  local gray = context:adjust_saturation(pixel, 0):totable()[1][1][1]
  assert_true(math.abs(gray[1] - gray[2]) < 1e-5)
  assert_true(math.abs(gray[2] - gray[3]) < 1e-5)
  local same_hue = context:adjust_hue(pixel, 0):totable()[1][1][1]
  assert_true(math.abs(same_hue[1] - 0.5) < 1e-5)
  local contrast = context:adjust_contrast(pixel, 1):totable()[1][1][1]
  assert_true(math.abs(contrast[1] - 0.5) < 1e-5)
  local brighter = context:adjust_brightness(pixel, 0.1):totable()[1][1][1]
  assert_true(math.abs(brighter[1] - 0.6) < 1e-5)
  local hsv = context:rgb_to_hsv(pixel)
  local rgb = context:hsv_to_rgb(hsv):totable()[1][1][1]
  assert_true(math.abs(rgb[1] - 0.5) < 1e-5)
  assert_true(math.abs(rgb[2] - 0.2) < 1e-5)
  local gray_image = context:rgb_to_grayscale(pixel)
  assert_eq(table.concat(gray_image:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(context:grayscale_to_rgb(gray_image):shape(), ","),
    "1,1,1,3")
  local patches = context:extract_image_patches(images, { 1, 1, 1, 1 },
    { 1, 1, 1, 1 }, { 1, 1, 1, 1 })
  assert_eq(table.concat(patches:shape(), ","), "1,2,2,1")
  local glimpse = context:extract_glimpse(images, { 2, 2 },
    context:constant({ { 0, 0 } }))
  assert_eq(table.concat(glimpse:shape(), ","), "1,2,2,1")
  local boxed = context:draw_bounding_boxes(
    context:constant({ { { { 1, 1, 1 } } } }),
    context:constant({ { { 0, 0, 1, 1 } } }))
  assert_eq(table.concat(boxed:shape(), ","), "1,1,1,3")
  local cropped = context:crop_to_bounding_box(images, 0, 0, 1, 1)
  assert_eq(table.concat(cropped:shape(), ","), "1,1,1,1")
  local resized_crop = context:resize_with_crop_or_pad(images, 4, 4)
  assert_eq(table.concat(resized_crop:shape(), ","), "1,4,4,1")
  local padded_resize = context:resize_with_pad(images, 4, 4)
  assert_eq(table.concat(padded_resize:shape(), ","), "1,4,4,1")
  local rotated = context:rot90(images, 1):totable()[1]
  assert_eq(rotated[1][1][1], 2)
  assert_eq(rotated[2][1][1], 1)
  local scaled = context:scale_and_translate(images, { 4, 4 }, { 1, 1 },
    { 0, 0 })
  assert_eq(table.concat(scaled:shape(), ","), "1,4,4,1")
  local transformed = context:image_transform(images,
    context:constant({ { 1, 0, 0, 0, 1, 0, 0, 0 } }), { 2, 2 })
  assert_eq(table.concat(transformed:shape(), ","), "1,2,2,1")
  local translated = context:image_translate(images, 0, 0, { 2, 2 })
  assert_eq(table.concat(translated:shape(), ","), "1,2,2,1")
  local scaled_image = context:image_scale(images, 1, 1, { 2, 2 })
  assert_eq(table.concat(scaled_image:shape(), ","), "1,2,2,1")
  local rotated_image = context:image_rotate(images, 0, { 2, 2 })
  assert_eq(table.concat(rotated_image:shape(), ","), "1,2,2,1")
  local png = context:encode_png(context:constant({ { { 1, 2, 3 } } },
    "uint8"))
  assert_eq(context:decode_png(png):shape()[3], 3)
  assert_eq(table.concat(context:decode_image(png):shape(), ","), "1,1,3")
  local jpeg = context:encode_jpeg(context:constant({ { { 10, 20, 30 } } },
    "uint8"), { quality = 90 })
  assert_eq(table.concat(context:decode_jpeg(jpeg):shape(), ","), "1,1,3")
  assert_error(function() context:adjust_saturation(pixel, "high") end,
    "number")
  assert_error(function() context:resize_bilinear(images, { 0, 4 }) end,
    "positive")
  context:close()
end)

test("executes eager stateless random sampling", function()
  local context = tf.eager.Context.new()
  local first = context:stateless_uniform({ 2, 2 }, { 1, 2 })
  local second = context:stateless_uniform({ 2, 2 }, { 1, 2 })
  assert_eq(table.concat(first:shape(), ","), "2,2")
  assert_eq(table.concat(first:totable()[1], ","),
    table.concat(second:totable()[1], ","))
  assert_true(first:totable()[1][1] >= 0 and first:totable()[1][1] < 1)
  local normal = context:stateless_normal({ 2, 2 }, { 3, 4 }, "float32", 2,
    0.5)
  assert_eq(table.concat(normal:shape(), ","), "2,2")
  assert_eq(normal:dtype(), "float32")
  assert_true(type(normal:totable()[1][1]) == "number")
  local full_int = context:stateless_random_uniform_full_int({ 2, 2 },
    { 5, 6 })
  assert_eq(full_int:dtype(), "uint32")
  assert_eq(table.concat(full_int:shape(), ","), "2,2")
  local gamma = context:stateless_random_gamma({ 2, 2 }, { 1, 2 },
    context:constant(2))
  assert_eq(gamma:dtype(), "float32")
  assert_eq(table.concat(gamma:shape(), ","), "2,2")
  local poisson = context:stateless_random_poisson({ 2, 2 }, { 1, 2 },
    context:constant(2))
  assert_eq(poisson:dtype(), "int32")
  assert_eq(table.concat(poisson:shape(), ","), "2,2")
  assert_error(function() context:stateless_uniform({ 2 }, { 1 }) end,
    "two integers")
  context:close()
end)

test("executes eager non-max suppression", function()
  local context = tf.eager.Context.new()
  local boxes = context:constant({
    { 0, 0, 1, 1 },
    { 0, 0, 1, 0.9 },
    { 0, 2, 1, 3 },
  })
  local scores = context:constant({ 0.9, 0.8, 0.7 })
  local selected = context:non_max_suppression(boxes, scores, 2, 0.5, 0)
  assert_eq(table.concat(selected[1]:totable(), ","), "0,2")
  assert_eq(selected[2]:totable(), 2)
  local scored = context:non_max_suppression_with_scores(boxes, scores, 2,
    0.5, 0, 0)
  assert_eq(table.concat(scored[1]:totable(), ","), "0,2")
  local scored_values = scored[2]:totable()
  assert_true(math.abs(scored_values[1] - 0.9) < 1e-5)
  local overlaps = context:constant({
    { 1, 0.9, 0 },
    { 0.9, 1, 0 },
    { 0, 0, 1 },
  })
  local overlap_selected = context:non_max_suppression_overlaps(overlaps,
    scores, 2, 0.5, 0)
  assert_eq(table.concat(overlap_selected:totable(), ","), "0,2")
  local padded = context:non_max_suppression_padded(boxes, scores, 3, 0.5, 0)
  assert_eq(table.concat(padded[1]:shape(), ","), "3")
  assert_eq(padded[2]:totable(), 2)
  local sampled = context:sample_distorted_bounding_box({ 10, 10, 3 },
    context:constant({ { { 0, 0, 1, 1 } } }), 0.1, { seed = 1 })
  assert_eq(table.concat(sampled[1]:shape(), ","), "3")
  assert_eq(table.concat(sampled[3]:shape(), ","), "1,1,4")
  context:close()
end)

test("executes eager combined non-max suppression", function()
  local context = tf.eager.Context.new()
  local boxes = context:constant({
    { { { 0, 0, 1, 1 } }, { { 0, 2, 1, 3 } } },
  })
  local scores = context:constant({
    { { 0.9 }, { 0.8 } },
  })
  local outputs = context:combined_non_max_suppression(boxes, scores, 1, 1,
    0.5, 0)
  assert_eq(outputs[4]:totable()[1], 1)
  assert_eq(table.concat(outputs[1]:shape(), ","), "1,1,4")
  assert_true(math.abs(outputs[2]:totable()[1][1] - 0.9) < 1e-5)
  assert_eq(outputs[3]:totable()[1][1], 0)
  context:close()
end)

test("executes eager Hann, Hamming, and Kaiser windows", function()
  local context = tf.eager.Context.new()
  local window = context:hann_window(4, false)
  assert_eq(window:dtype(), "float32")
  assert_eq(table.concat(window:totable(), ","), "0,0.75,0.75,0")
  local periodic = context:hann_window(4, true)
  assert_true(math.abs(periodic:totable()[4]) > 1e-6)
  local hamming = context:hamming_window(4, false):totable()
  assert_true(math.abs(hamming[1] - 0.08) < 1e-6)
  assert_true(math.abs(hamming[2] - 0.77) < 1e-6)
  local vorbis = context:vorbis_window(4):totable()
  assert_true(math.abs(vorbis[1] - 0.2280) < 1e-4)
  assert_true(math.abs(vorbis[2] - 0.97366) < 1e-4)
  local spectrogram = context:audio_spectrogram(
    context:constant({ { 1 }, { 2 }, { 3 }, { 4 } }), 2, 1)
  assert_eq(table.concat(spectrogram:shape(), ","), "1,3,2")
  local wav = context:encode_wav(context:constant({ { 1 }, { 0 } }), 16000)
  local decoded_wav = context:decode_wav(wav)
  assert_eq(table.concat(decoded_wav[1]:shape(), ","), "2,1")
  assert_eq(decoded_wav[2]:totable(), 16000)
  local mfcc = context:mfccs_from_log_mel_spectrograms(
    context:constant({ { { 0, 0, 0, 0 } } }), 2)
  assert_eq(table.concat(mfcc:shape(), ","), "1,1,2")
  local mel_matrix = context:linear_to_mel_weight_matrix(4, 8, 16000, 0,
    8000)
  assert_eq(table.concat(mel_matrix:shape(), ","), "8,4")
  assert_eq(table.concat(context:kaiser_window(4, 0, false):totable(), ","),
    "1,1,1,1")
  assert_true(context:kaiser_window(4, 3, false):totable()[1] <
    context:kaiser_window(4, 3, false):totable()[2])
  local bartlett = context:bartlett_window(4, false):totable()
  assert_true(math.abs(bartlett[1]) < 1e-6)
  assert_true(math.abs(bartlett[2] - 2 / 3) < 1e-6)
  local blackman = context:blackman_window(4, false):totable()
  assert_true(math.abs(blackman[1]) < 1e-6)
  assert_true(math.abs(blackman[2] - 0.63) < 1e-6)
  local gaussian = context:gaussian_window(5, 0.5):totable()
  assert_true(math.abs(gaussian[3] - 1) < 1e-6)
  assert_true(gaussian[1] < gaussian[3])
  local bartlett_hann = context:bartlett_hann_window(4, false):totable()
  assert_true(math.abs(bartlett_hann[1]) < 1e-6)
  assert_true(math.abs(bartlett_hann[2] - 0.73) < 1e-6)
  local bohman = context:bohman_window(5, false):totable()
  assert_true(math.abs(bohman[1]) < 1e-6)
  assert_true(math.abs(bohman[2] - 1 / math.pi) < 1e-6)
  local nuttall = context:nuttall_window(5, false):totable()
  assert_true(math.abs(nuttall[1]) < 1e-5)
  assert_true(math.abs(nuttall[3] - 1) < 1e-5)
  local flat_top = context:flat_top_window(5, false):totable()
  assert_true(math.abs(flat_top[3] - 1) < 1e-5)
  assert_error(function() context:hann_window(0) end, "positive")
  assert_error(function() context:gaussian_window(5, 0) end, "positive")
  assert_error(function() context:kaiser_window(4, -1) end, "non-negative")
  context:close()
end)

test("executes eager eigen, SVD, and random tensors", function()
  local context = tf.eager.Context.new()
  local eig = context:self_adjoint_eig(
    context:constant({ { 4, 1 }, { 1, 3 } }), true)
  assert_eq(#eig, 2)
  local eigenvalues = eig[1]:totable()
  assert_true(math.abs(eigenvalues[1] + eigenvalues[2] - 7) < 1e-5)
  assert_eq(table.concat(eig[2]:shape(), ","), "2,2")
  local general = context:eig(context:constant({ { 2, 0 }, { 0, 3 } }))
  assert_eq(general[1]:dtype(), "complex64")
  local general_values = general[1]:totable()
  assert_true(math.abs(general_values[1].real - 2) < 1e-5 or
    math.abs(general_values[1].real - 3) < 1e-5)
  local eigvals = context:eigvals(context:constant({ { 2, 0 }, { 0, 3 } }))
  assert_eq(eigvals:dtype(), "complex64")
  assert_eq(table.concat(eigvals:shape(), ","), "2")
  local svd = context:svd(context:constant({ { 1, 2 }, { 3, 4 } }), true, false)
  assert_eq(#svd, 3)
  assert_eq(table.concat(svd[1]:shape(), ","), "2")
  assert_true(svd[1]:totable()[1] >= svd[1]:totable()[2])
  local pinv = context:pinv(context:constant({ { 2, 0 }, { 0, 4 } }))
    :totable()
  assert_true(math.abs(pinv[1][1] - 0.5) < 1e-5)
  assert_true(math.abs(pinv[2][2] - 0.25) < 1e-5)
  local uniform = context:random_uniform({ 4 }, "float32", 7)
  assert_eq(table.concat(uniform:shape(), ","), "4")
  for _, value in ipairs(uniform:totable()) do
    assert_true(value >= 0 and value < 1, tostring(value))
  end
  local normal = context:random_normal({ 2, 2 })
  assert_eq(table.concat(normal:shape(), ","), "2,2")
  local poisson = context:random_poisson({ 3 }, 2.0, "int32", 11)
  assert_eq(table.concat(poisson:shape(), ","), "3")
  assert_eq(poisson:dtype(), "int32")
  for _, value in ipairs(poisson:totable()) do
    assert_true(value >= 0 and value % 1 == 0, tostring(value))
  end
  local gamma = context:random_gamma({ 2, 2 }, 2.0, "float32", 11)
  assert_eq(table.concat(gamma:shape(), ","), "2,2")
  assert_eq(gamma:dtype(), "float32")
  local shuffled = context:random_shuffle(
    context:constant({ 1, 2, 3, 4 }, "int32"), 3):totable()
  local seen, total = {}, 0
  for _, value in ipairs(shuffled) do
    seen[value] = true
    total = total + value
  end
  assert_eq(total, 10)
  for value = 1, 4 do assert_true(seen[value], tostring(value)) end
  assert_error(function() context:random_uniform({}) end, "non-empty")
  assert_error(function() context:random_normal({ 2 }, "float32", 1.5) end,
    "integer")
  assert_error(function()
    context:random_shuffle(context:constant({ 1 }, "int32"), 1.5)
  end, "integer")
  assert_error(function() context:random_poisson({}, 1.0) end, "non-empty")
  assert_error(function()
    context:random_gamma({ 2 }, 1.0, "float32", 1.5)
  end, "integer")
  context:close()
end)

test("executes eager cumulative and complex transforms", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 1, 2, 3 }, "int32")
  assert_eq(table.concat(context:cumsum(values, 0):totable(), ","), "1,3,6")
  assert_eq(table.concat(context:cumprod(values, 0):totable(), ","), "1,2,6")
  local logsum = context:cumulative_logsumexp(
    context:constant({ 0, 0, 0 }), 0):totable()
  assert_true(math.abs(logsum[2] - math.log(2)) < 1e-5)
  assert_true(math.abs(logsum[3] - math.log(3)) < 1e-5)
  local complex = context:constant({ tf.complex(1, 0), tf.complex(0, 0) })
  assert_eq(complex:dtype(), "complex64")
  assert_eq(table.concat(context:real(complex):totable(), ","), "1,0")
  assert_eq(table.concat(context:imag(complex):totable(), ","), "0,0")
  assert_true(math.abs(context:angle(
    context:constant({ tf.complex(0, 1) })):totable()[1] - math.pi / 2) <
    1e-5)
  local transformed = context:fft(complex)
  assert_eq(transformed:dtype(), "complex64")
  local restored = context:ifft(transformed):totable()
  assert_true(math.abs(restored[1].real - 1) < 1e-5)
  assert_true(math.abs(restored[2].real) < 1e-5)
  local c2 = context:constant({
    { tf.complex(1, 0), tf.complex(0, 0) },
    { tf.complex(0, 0), tf.complex(0, 0) },
  })
  local fft2 = context:ifft2d(context:fft2d(c2))
  assert_eq(table.concat(fft2:shape(), ","), "2,2")
  assert_true(math.abs(fft2:totable()[1][1].real - 1) < 1e-5)
  local c3 = context:constant({
    { { tf.complex(1, 0), tf.complex(0, 0) },
      { tf.complex(0, 0), tf.complex(0, 0) } },
    { { tf.complex(0, 0), tf.complex(0, 0) },
      { tf.complex(0, 0), tf.complex(0, 0) } },
  })
  local fft3 = context:ifft3d(context:fft3d(c3))
  assert_eq(table.concat(fft3:shape(), ","), "2,2,2")
  assert_true(math.abs(fft3:totable()[1][1][1].real - 1) < 1e-5)
  local rfft = context:rfft(context:constant({ 1, 2, 3, 4 }), { 4 })
  assert_eq(table.concat(rfft:shape(), ","), "3")
  local irfft = context:irfft(rfft, { 4 })
  local restored_real = irfft:totable()
  for i, value in ipairs({ 1, 2, 3, 4 }) do
    assert_true(math.abs(restored_real[i] - value) < 1e-5,
      tostring(restored_real[i]))
  end
  local rfft2d = context:rfft2d(
    context:constant({ { 1, 2 }, { 3, 4 } }), { 2, 2 })
  assert_eq(rfft2d:dtype(), "complex64")
  local restored2d = context:irfft2d(rfft2d, { 2, 2 }):totable()
  assert_true(math.abs(restored2d[1][1] - 1) < 1e-5)
  assert_true(math.abs(restored2d[2][2] - 4) < 1e-5)
  local bins = context:constant({ 1, 2, 3, 4, 5 })
  assert_eq(table.concat(context:fftshift(bins):totable(), ","),
    "4,5,1,2,3")
  assert_eq(table.concat(context:ifftshift(bins):totable(), ","),
    "3,4,5,1,2")
  assert_error(function() context:rfft(values, { 4 }) end, "float32")
  assert_error(function() context:cumsum(values, 0.5) end, "integer axis")
  context:close()
end)

test("executes eager string operations", function()
  local context = tf.eager.Context.new()
  local text = context:constant({ "abc", "de" })
  assert_eq(table.concat(context:string_length(text):totable(), ","), "3,2")
  local decoded = context:unicode_decode(text)
  assert_eq(table.concat(decoded[1]:totable(), ","), "0,3,5")
  assert_eq(table.concat(decoded[2]:totable(), ","), "97,98,99,100,101")
  local encoded_text = context:unicode_encode(decoded[2], decoded[1])
  assert_eq(table.concat(encoded_text:totable(), ","), "abc,de")
  local bytes = context:bytes_split(context:constant({ "ab", "c" }))
  assert_eq(table.concat(bytes:totable(), ","), "a,b,c")
  local split_chars = context:unicode_split(context:constant({ "ab", "c" }))
  assert_eq(table.concat(split_chars[1]:totable(), ","), "a,b,c")
  assert_eq(table.concat(split_chars[2]:totable(), ","), "0,2,3")
  local transcoded = context:unicode_transcode(context:constant({ "A" }),
    { output_encoding = "UTF-16-BE" }):totable()[1]
  assert_eq(#transcoded, 2)
  assert_eq(string.byte(transcoded, 2), 65)
  local slice = context:substr(text, 1, 2)
  assert_eq(slice:totable()[1], "bc")
  assert_eq(slice:totable()[2], "e")
  local numbers = context:string_to_number(context:constant({ "1.5", "2" }))
  assert_true(math.abs(numbers:totable()[1] - 1.5) < 1e-6)
  assert_true(math.abs(numbers:totable()[2] - 2) < 1e-6)
  local encoded = context:encode_base64(context:constant({ "hello" }))
  assert_eq(encoded:totable()[1], "aGVsbG8=")
  assert_eq(context:decode_base64(encoded):totable()[1], "hello")
  assert_eq(context:string_lower(text):totable()[1], "abc")
  assert_eq(context:string_upper(text):totable()[2], "DE")
  assert_eq(context:regex_replace(text, "b", "B", true):totable()[1], "aBc")
  local matched = context:regex_full_match(text, "a.*"):totable()
  assert_eq(tostring(matched[1]), "true")
  assert_eq(tostring(matched[2]), "false")
  local joined = context:string_join({ text, text }, "-")
  assert_eq(joined:totable()[1], "abc-abc")
  assert_eq(joined:totable()[2], "de-de")
  assert_eq(context:reduce_join(context:constant({ "a", "b" }), 0, "-")
    :totable(), "a-b")
  local grams = context:ngrams(context:constant({ "a", "b", "c" }),
    context:constant({ 0, 3 }, "int32"), { 2 }, { separator = "-" })
  assert_eq(table.concat(grams[1]:totable(), ","), "a-b,b-c")
  assert_eq(table.concat(grams[2]:totable(), ","), "0,2")
  local formatted = context:string_format("%d + %d", {
    context:constant(3, "int32"), context:constant(4, "int32"),
  })
  assert_eq(formatted:totable(), "3 + 4")
  assert_eq(table.concat(context:as_string(
    context:constant({ 1, 2 }, "int32")):totable(), ","), "1,2")
  assert_eq(context:string_strip(context:constant({ " a ", " b " }))
    :totable()[1], "a")
  local buckets = context:string_to_hash_bucket_fast(
    context:constant({ "a", "b", "a" }), 10):totable()
  assert_eq(buckets[1], buckets[3])
  assert_true(buckets[1] >= 0 and buckets[1] < 10, tostring(buckets[1]))
  local strong = context:string_to_hash_bucket_strong(
    context:constant({ "a", "b", "a" }), 10, { 1, 2 }):totable()
  assert_eq(strong[1], strong[3])
  assert_true(strong[1] >= 0 and strong[1] < 10, tostring(strong[1]))
  local split = context:string_split(context:constant({ "a-b", "c" }), "-",
    true)
  assert_eq(#split, 3)
  assert_eq(table.concat(split[1]:shape(), ","), "3,2")
  assert_eq(table.concat(split[2]:totable(), ","), "a,b,c")
  assert_eq(table.concat(split[3]:totable(), ","), "2,2")
  assert_error(function() context:string_join({}, "-") end, "non-empty")
  assert_error(function()
    context:string_length(context:constant({ 1, 2 }))
  end, "string input")
  assert_error(function()
    context:substr(text, 0.5, 1)
  end, "integer")
  assert_error(function()
    context:regex_replace(text, 1, "x")
  end, "strings")
  assert_error(function() context:regex_full_match(text, 1) end, "pattern")
  assert_error(function()
    context:as_string(context:constant({ 1 }, "int32"), { precision = 0.5 })
  end, "integer")
  assert_error(function()
    context:string_strip(context:constant({ 1 }))
  end, "string input")
  assert_error(function()
    context:string_to_hash_bucket_fast(context:constant({ "a" }), 0)
  end, "positive")
  assert_error(function()
    context:string_to_hash_bucket_strong(context:constant({ "a" }), 10, { 1 })
  end, "two integers")
  assert_error(function() context:string_format("%d", {}) end, "non-empty")
  assert_error(function()
    context:string_split(context:constant({ "a" }), 1)
  end, "separator")
  context:close()
end)

test("computes eager cross products", function()
  local context = tf.eager.Context.new()
  local product = context:cross(context:constant({ 1, 0, 0 }),
    context:constant({ 0, 1, 0 }))
  assert_eq(table.concat(product:totable(), ","), "0,0,1")
  context:close()
end)

test("executes eager zero/one, identity, error, and predicate ops", function()
  local context = tf.eager.Context.new()
  local x = context:constant({ { 1, 2 }, { 3, 4 } })
  assert_eq(table.concat(context:zeros_like(x):totable()[1], ","), "0,0")
  assert_eq(table.concat(context:ones_like(x):totable()[2], ","), "1,1")
  assert_eq(context:identity(x):totable()[2][1], 3)
  assert_eq(context:stop_gradient(x):totable()[1][2], 2)
  local float64 = context:constant({ 5, 6 }, "float64")
  assert_eq(context:zeros_like(float64):dtype(), "float64")
  local nan, inf = 0 / 0, math.huge
  local values = context:constant({ 0, 1, nan, inf, -inf })
  local erf = context:erf(values):totable()
  assert_eq(erf[1], 0)
  assert_true(math.abs(erf[2] - 0.8427008) < 1e-5)
  local erfc = context:erfc(values):totable()
  assert_eq(erfc[1], 1)
  assert_true(math.abs(erfc[2] - 0.1572992) < 1e-5)
  local gamma_values = context:constant({ 5, 1 })
  assert_true(math.abs(context:lgamma(gamma_values):totable()[1] -
    math.log(24)) < 1e-5)
  assert_true(math.abs(context:digamma(gamma_values):totable()[2] +
    0.5772156649) < 1e-5)
  local zero = context:constant(0)
  local one = context:constant(1)
  local two = context:constant(2)
  local half = context:constant(0.5)
  assert_true(math.abs(context:erfinv(zero):totable()) < 1e-6)
  assert_true(math.abs(context:ndtri(half):totable()) < 1e-6)
  assert_eq(table.concat(context:rint(context:constant({ 1.2, 1.8 })):totable(),
    ","), "1,2")
  local bessel_input = context:constant({ 0, 1 })
  assert_true(math.abs(
    context:bessel_i0(bessel_input):totable()[2] - 1.2660658) < 1e-5)
  assert_true(math.abs(
    context:bessel_i1(bessel_input):totable()[2] - 0.5651591) < 1e-5)
  assert_true(math.abs(context:bessel_j0(bessel_input):totable()[2] -
    0.7651977) < 1e-5)
  assert_true(math.abs(
    context:bessel_y0(context:constant({ 1 })):totable()[1] - 0.08825696) <
    1e-5)
  assert_true(math.abs(
    context:bessel_k0(context:constant({ 1 })):totable()[1] - 0.42102444) <
    1e-5)
  assert_true(math.abs(
    context:bessel_j1(context:constant({ 1 })):totable()[1] - 0.4400506) <
    1e-5)
  assert_true(math.abs(
    context:bessel_y1(context:constant({ 1 })):totable()[1] + 0.7812128) <
    1e-5)
  assert_true(math.abs(
    context:bessel_k1(context:constant({ 1 })):totable()[1] - 0.60190723) <
    1e-5)
  assert_true(math.abs(
    context:bessel_i0e(context:constant({ 1 })):totable()[1] - 0.4657596) <
    1e-5)
  assert_true(math.abs(
    context:bessel_i1e(context:constant({ 1 })):totable()[1] - 0.2079104) <
    1e-5)
  assert_true(math.abs(
    context:bessel_k0e(context:constant({ 1 })):totable()[1] - 1.144463) <
    1e-5)
  assert_true(math.abs(
    context:bessel_k1e(context:constant({ 1 })):totable()[1] - 1.636154) <
    1e-5)
  assert_true(math.abs(context:zeta(two, one):totable() - math.pi ^ 2 / 6) <
    1e-4)
  assert_true(math.abs(context:betainc(one, one, half):totable() - 0.5) <
    1e-6)
  assert_true(math.abs(context:igamma(one, one):totable() -
    (1 - math.exp(-1))) < 1e-5)
  assert_true(math.abs(context:igammac(one, one):totable() -
    math.exp(-1)) < 1e-5)
  assert_true(math.abs(context:polygamma(zero, one):totable() +
    0.5772156649) < 1e-5)
  local xlogy = context:xlogy(context:constant({ 0, 2 }),
    context:constant({ 0, 3 })):totable()
  assert_true(math.abs(xlogy[2] - 2 * math.log(3)) < 1e-5)
  local xdivy = context:xdivy(context:constant({ 0, 2 }),
    context:constant({ 0, 4 })):totable()
  assert_true(math.abs(xdivy[2] - 0.5) < 1e-6)
  local xlog1py = context:xlog1py(context:constant({ 1, 0 }),
    context:constant({ 1, 0 })):totable()
  assert_true(math.abs(xlog1py[1] - math.log(2)) < 1e-5)
  local next_value = context:next_after(context:constant({ 1 }),
    context:constant({ 2 })):totable()[1]
  assert_true(next_value > 1 and next_value < 1.1, tostring(next_value))
  local floored = context:floor_mod(context:constant({ -1, 5 }),
    context:constant({ 3, 3 })):totable()
  assert_eq(table.concat(floored, ","), "2,2")
  local divided = context:divide_no_nan(context:constant({ 1, 4 }),
    context:constant({ 0, 2 })):totable()
  assert_true(math.abs(divided[1]) < 1e-6)
  assert_true(math.abs(divided[2] - 2) < 1e-6)
  local reciprocal = context:reciprocal_no_nan(
    context:constant({ 0, 2 })):totable()
  assert_true(math.abs(reciprocal[1]) < 1e-6)
  assert_true(math.abs(reciprocal[2] - 0.5) < 1e-6)
  local function bits(list)
    local text = {}
    for i, value in ipairs(list) do text[i] = tostring(value) end
    return table.concat(text, ",")
  end
  local is_nan = context:is_nan(values)
  assert_eq(is_nan:dtype(), "bool")
  assert_eq(bits(is_nan:totable()), "false,false,true,false,false")
  assert_eq(bits(context:is_inf(values):totable()),
    "false,false,false,true,true")
  assert_eq(bits(context:is_finite(values):totable()),
    "true,true,false,false,false")
  context:close()
end)

test("executes eager ND gather/scatter and diagonal ops", function()
  local context = tf.eager.Context.new()
  local params = context:constant({ { 10, 11 }, { 20, 21 }, { 30, 31 } })
  local gathered = context:gather_nd(params,
    context:constant({ { 0 }, { 2 } }, "int32"))
  assert_eq(table.concat(gathered:shape(), ","), "2,2")
  assert_eq(gathered:totable()[1][1], 10)
  assert_eq(gathered:totable()[2][2], 31)
  local scattered = context:scatter_nd(
    context:constant({ { 0 }, { 2 } }, "int32"),
    context:constant({ { 1, 2 }, { 3, 4 } }), { 3, 2 })
  assert_eq(table.concat(scattered:shape(), ","), "3,2")
  assert_eq(scattered:totable()[1][2], 2)
  assert_eq(scattered:totable()[2][1], 0)
  assert_eq(scattered:totable()[3][1], 3)
  local diagonal = context:diag(context:constant({ 1, 2, 3 }))
  assert_eq(table.concat(diagonal:shape(), ","), "3,3")
  assert_eq(diagonal:totable()[2][2], 2)
  local extracted = context:diag_part(
    context:constant({ { 1, 2 }, { 3, 4 } }))
  assert_eq(table.concat(extracted:totable(), ","), "1,4")
  assert_error(function()
    context:scatter_nd(context:constant({ { 0 } }, "int32"),
      context:constant({ 1 }), {})
  end, "non-empty")
  assert_error(function()
    context:scatter_nd(context:constant({ { 0 } }, "int32"),
      context:constant({ 1 }), { -1 })
  end, "non-negative")
  context:close()
end)

test("executes eager tensor scatter and unique ops", function()
  local context = tf.eager.Context.new()
  local tensor = context:constant({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
  local indices = context:constant({ { 1 } }, "int32")
  local updates = context:constant({ { 9, 9 } })
  local updated = context:tensor_scatter_nd_update(tensor, indices, updates)
  assert_eq(table.concat(updated:totable()[2], ","), "9,9")
  assert_eq(table.concat(updated:totable()[1], ","), "1,2")
  local added = context:tensor_scatter_nd_add(tensor, indices, updates)
  assert_eq(table.concat(added:totable()[2], ","), "12,13")
  local values = context:constant({ 3, 1, 3, 2 }, "int32")
  local unique = context:unique(values)
  assert_eq(#unique, 2)
  assert_eq(table.concat(unique[1]:totable(), ","), "3,1,2")
  assert_eq(table.concat(unique[2]:totable(), ","), "0,1,0,2")
  local counted = context:unique_with_counts(values)
  assert_eq(#counted, 3)
  assert_eq(table.concat(counted[1]:totable(), ","), "3,1,2")
  assert_eq(table.concat(counted[3]:totable(), ","), "2,1,1")
  context:close()
end)

test("executes eager boolean masks and depth/space transforms", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  local masked = context:boolean_mask(matrix,
    context:constant({ true, false }))
  assert_eq(table.concat(masked:shape(), ","), "1,3")
  assert_eq(table.concat(masked:totable()[1], ","), "1,2,3")
  local source = {
    { { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } },
      { { 9, 10, 11, 12 }, { 13, 14, 15, 16 } } },
  }
  local expanded = context:depth_to_space(context:constant(source), 2)
  assert_eq(table.concat(expanded:shape(), ","), "1,4,4,1")
  local restored = context:space_to_depth(expanded, 2)
  assert_eq(table.concat(restored:shape(), ","), "1,2,2,4")
  assert_eq(table.concat(restored:totable()[1][1][1], ","), "1,2,3,4")
  assert_eq(table.concat(restored:totable()[1][2][2], ","), "13,14,15,16")
  assert_error(function() context:depth_to_space(expanded, 0) end, "positive")
  assert_error(function()
    context:space_to_depth(expanded, 2, "XYZ")
  end, "NHWC or NCHW")
  context:close()
end)

test("executes eager tensor scatter variants and sequence masks", function()
  local context = tf.eager.Context.new()
  local tensor = context:constant({ { 1, 2 }, { 3, 4 }, { 5, 6 } })
  local indices = context:constant({ { 1 } }, "int32")
  local updates = context:constant({ { 9, 9 } })
  assert_eq(table.concat(
    context:tensor_scatter_nd_sub(tensor, indices, updates):totable()[2], ","),
    "-6,-5")
  assert_eq(table.concat(
    context:tensor_scatter_nd_min(tensor, indices, updates):totable()[2], ","),
    "3,4")
  assert_eq(table.concat(
    context:tensor_scatter_nd_max(tensor, indices, updates):totable()[2], ","),
    "9,9")
  local mask = context:sequence_mask(
    context:constant({ 2, 0, 3 }, "int32"), 4)
  assert_eq(table.concat(mask:shape(), ","), "3,4")
  assert_eq(table.concat(mask:totable()[1], ","), "1,1,0,0")
  assert_eq(table.concat(mask:totable()[2], ","), "0,0,0,0")
  assert_eq(table.concat(mask:totable()[3], ","), "1,1,1,0")
  assert_error(function()
    context:sequence_mask(context:constant({ 1, 2 }, "int32"), 0)
  end, "positive")
  context:close()
end)

test("executes eager top-k and space/batch transforms", function()
  local context = tf.eager.Context.new()
  local top = context:top_k(context:constant({ 0.1, 0.5, 0.3, 0.2 }), 2)
  assert_eq(#top, 2)
  assert_eq(top[1]:totable()[1], 0.5)
  assert_true(math.abs(top[1]:totable()[2] - 0.3) < 1e-6)
  assert_eq(table.concat(top[2]:totable(), ","), "1,2")
  local sort_input = context:constant({ 3, 1, 4, 2 })
  assert_eq(table.concat(context:sort(sort_input, 4):totable(), ","),
    "1,2,3,4")
  assert_eq(table.concat(context:argsort(sort_input, 4):totable(), ","),
    "1,3,0,2")
  assert_eq(table.concat(context:sort(sort_input, 4, true):totable(), ","),
    "4,3,2,1")
  assert_eq(table.concat(context:argsort(sort_input, 4, true):totable(), ","),
    "2,0,3,1")
  local hits = context:in_top_k(
    context:constant({ { 0.1, 0.5, 0.3, 0.2 }, { 0.9, 0.1, 0, 0 } }),
    context:constant({ 1, 3 }, "int32"), 2)
  assert_eq(tostring(hits:totable()[1]), "true")
  assert_eq(tostring(hits:totable()[2]), "false")
  local source = { { { { 1 }, { 2 } }, { { 3 }, { 4 } } } }
  local blocked = context:space_to_batch_nd(context:constant(source),
    { 2, 2 }, { { 0, 0 }, { 0, 0 } })
  assert_eq(table.concat(blocked:shape(), ","), "4,1,1,1")
  local restored = context:batch_to_space_nd(blocked, { 2, 2 },
    { { 0, 0 }, { 0, 0 } })
  assert_eq(table.concat(restored:shape(), ","), "1,2,2,1")
  assert_eq(restored:totable()[1][2][1][1], 3)
  assert_error(function()
    context:batch_to_space_nd(blocked, { 2, 2 }, { { 0, 0 } })
  end, "length")
  context:close()
end)

test("handles eager strings and scalars", function()
  local context = tf.eager.Context.new()
  local text = context:constant({ "a", "b" })
  assert_eq(text:dtype(), "string")
  assert_eq(text:totable()[2], "b")
  local scalar = context:constant(3.5)
  assert_eq(#scalar:shape(), 0)
  assert_eq(scalar:totable(), 3.5)
  context:close()
end)

test("releases many eager handles", function()
  local context = tf.eager.Context.new()
  for i = 1, 50 do
    local value = context:constant({ i, i + 1 })
    assert_eq(value:totable()[1], i)
  end
  for _ = 1, 3 do collectgarbage("collect") end
  context:close()
end)

test("destroys eager tensors explicitly and rejects reuse", function()
  local capi = require("tensorflow.capi")
  local before = capi.released.eager_tensors
  local context = tf.eager.Context.new()
  local value = context:constant({ 3, 4 })
  value:destroy()
  value:destroy()
  assert_error(function() value:totable() end, "released")
  context:close()
  assert_true(capi.released.eager_tensors >= before + 1)
end)

test("defers context deletion until live eager tensors are released", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ 7, 8 })
  context:close()
  assert_true(not context._state.deleted)
  assert_eq(value:totable()[2], 8)
  value:destroy()
  assert_true(context._state.deleted)
end)

test("reduces eager tensors across axes", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  local mean = context:reduce_mean(value, { 0 })
  assert_eq(table.concat(mean:shape(), ","), "3")
  assert_true(math.abs(mean:totable()[1] - 2.5) < 1e-6)

  local maximum = context:reduce_max(value, { 1 }, true)
  assert_eq(table.concat(maximum:shape(), ","), "2,1")
  assert_eq(maximum:totable()[1][1], 3)
  assert_eq(maximum:totable()[2][1], 6)

  local minimum = context:reduce_min(value, { 1 })
  assert_eq(minimum:totable()[1], 1)
  assert_eq(minimum:totable()[2], 4)

  local product = context:reduce_prod(value, { 1 })
  assert_eq(product:totable()[1], 6)
  assert_eq(product:totable()[2], 120)

  local total = context:reduce_sum(value, { 0, 1 })
  assert_eq(#total:shape(), 0)
  assert_eq(total:totable(), 21)

  assert_error(function() context:reduce_mean(value, 0) end, "axes")
  assert_error(function() context:reduce_sum(value, { 0.5 }) end, "integers")
  context:close()
end)

test("evaluates eager math and activation ops", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ -1, 0, 2 })
  local absolute = context:abs(value)
  assert_eq(absolute:totable()[1], 1)
  assert_eq(absolute:totable()[3], 2)

  local exponential = context:exp(context:constant({ 0, 1 }))
  assert_eq(exponential:totable()[1], 1)
  assert_true(math.abs(exponential:totable()[2] - math.exp(1)) < 1e-6)

  local logarithm = context:log(context:constant({ 1, math.exp(1) }))
  assert_true(math.abs(logarithm:totable()[2] - 1) < 1e-6)

  local root = context:sqrt(context:constant({ 4, 9 }))
  assert_eq(root:totable()[1], 2)
  assert_eq(root:totable()[2], 3)

  local hyperbolic = context:tanh(value)
  assert_true(hyperbolic:totable()[1] < 0)
  local one = context:constant({ 1 })
  assert_true(math.abs(context:sinh(one):totable()[1] - 1.1752012) < 1e-5)
  assert_true(math.abs(context:cosh(one):totable()[1] - 1.5430806) < 1e-5)
  assert_true(math.abs(context:asinh(one):totable()[1] - 0.8813736) < 1e-5)
  assert_true(math.abs(context:acosh(context:constant({ 2 })):totable()[1] -
    1.3169579) < 1e-5)
  assert_true(math.abs(context:atanh(context:constant({ 0.5 })):totable()[1] -
    0.5493061) < 1e-5)
  assert_true(math.abs(context:log1p(context:constant({ 1 })):totable()[1] -
    math.log(2)) < 1e-5)
  assert_true(math.abs(context:expm1(context:constant({ 1 })):totable()[1] -
    (math.exp(1) - 1)) < 1e-5)
  local softplus = context:softplus(context:constant({ 0 }))
  assert_true(math.abs(softplus:totable()[1] - math.log(2)) < 1e-6)
  local elu = context:elu(context:constant({ -1 }))
  assert_true(math.abs(elu:totable()[1] - (math.exp(-1) - 1)) < 1e-6)
  local leaky = context:leaky_relu(context:constant({ -2, 3 }), 0.1)
  assert_true(math.abs(leaky:totable()[1] + 0.2) < 1e-6)
  assert_eq(leaky:totable()[2], 3)

  local probabilities = context:softmax(context:constant({ 1, 2, 3 })):totable()
  assert_true(math.abs(probabilities[1] + probabilities[2] + probabilities[3] -
    1) < 1e-6)
  assert_true(probabilities[3] > probabilities[2])
  assert_error(function() context:leaky_relu(value, "bad") end, "alpha")
  context:close()
end)

test("concatenates, gathers, slices, and reverses eager tensors", function()
  local context = tf.eager.Context.new()
  local a = context:constant({ { 1, 2 }, { 3, 4 } })
  local b = context:constant({ { 5, 6 } })
  local rows = context:concat({ a, b }, 0)
  assert_eq(table.concat(rows:shape(), ","), "3,2")
  assert_eq(rows:totable()[3][1], 5)
  assert_eq(rows:totable()[3][2], 6)

  local columns = context:concat({ a, context:constant({ { 7 }, { 8 } }) }, 1)
  assert_eq(table.concat(columns:shape(), ","), "2,3")
  assert_eq(columns:totable()[1][3], 7)
  assert_eq(columns:totable()[2][3], 8)

  local values = context:constant({ 10, 20, 30, 40 })
  local indices = context:constant({ 3, 1 }, "int32")
  local gathered = context:gather(values, indices, 0)
  assert_eq(gathered:totable()[1], 40)
  assert_eq(gathered:totable()[2], 20)

  local matrix = context:constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  local batched = context:gather(matrix,
    context:constant({ { 0, 2 }, { 1, 0 } }, "int32"), 1,
    { batch_dims = 1 })
  assert_eq(table.concat(batched:totable()[1], ","), "1,3")
  assert_eq(table.concat(batched:totable()[2], ","), "5,4")
  local sliced = context:slice(matrix, { 0, 1 }, { 2, 2 })
  assert_eq(table.concat(sliced:shape(), ","), "2,2")
  assert_eq(sliced:totable()[1][1], 2)
  assert_eq(sliced:totable()[2][2], 6)
  local tail = context:slice(context:constant({ 1, 2, 3 }), { 1 }, { -1 })
  assert_eq(table.concat(tail:totable(), ","), "2,3")

  local reversed = context:reverse(matrix, { 1 })
  assert_eq(reversed:totable()[1][1], 3)
  assert_eq(reversed:totable()[2][3], 4)

  assert_error(function() context:concat({ a }, 0) end, "two inputs")
  assert_error(function() context:gather(values, indices, 0.5) end, "axis")
  assert_error(function()
    context:gather(matrix, indices, 1, { batch_dims = -1 })
  end, "non-negative")
  assert_error(function() context:slice(matrix, { 0 }, { 1, 1 }) end,
    "matching")
  assert_error(function() context:slice(matrix, { 0, 0 }, { -2, 1 }) end,
    ">= -1")
  assert_error(function() context:reverse(matrix, {}) end, "axis")
  context:close()
end)

test("pads, tiles, selects, and splits eager tensors", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 1, 2 }, { 3, 4 } })
  local padded = context:pad(matrix, { { 1, 0 }, { 0, 1 } }, "CONSTANT")
  assert_eq(table.concat(padded:shape(), ","), "3,3")
  assert_eq(padded:totable()[1][1], 0)
  assert_eq(padded:totable()[2][1], 1)
  assert_eq(padded:totable()[2][3], 0)
  assert_eq(padded:totable()[3][2], 4)

  local reflected = context:pad(matrix, { { 1, 1 }, { 1, 1 } }, "REFLECT")
  assert_eq(table.concat(reflected:shape(), ","), "4,4")

  local vector = context:constant({ 5, 6 })
  local tiled = context:tile(vector, { 3 })
  assert_eq(table.concat(tiled:shape(), ","), "6")
  assert_eq(tiled:totable()[3], 5)
  assert_eq(tiled:totable()[4], 6)

  local condition = context:constant({ true, false, true })
  local selected = context:where(condition, context:constant({ 1, 2, 3 }),
    context:constant({ 10, 20, 30 }))
  assert_eq(selected:totable()[1], 1)
  assert_eq(selected:totable()[2], 20)
  assert_eq(selected:totable()[3], 3)

  local equal = context:split(context:constant({ 1, 2, 3, 4, 5, 6 }), 3, 0)
  assert_eq(#equal, 3)
  assert_eq(table.concat(equal[1]:shape(), ","), "2")
  assert_eq(equal[1]:totable()[1], 1)
  assert_eq(equal[3]:totable()[2], 6)
  local uneven = context:split(context:constant({ 1, 2, 3, 4, 5, 6 }),
    { 1, 2, 3 }, 0)
  assert_eq(#uneven, 3)
  assert_eq(table.concat(uneven[1]:shape(), ","), "1")
  assert_eq(table.concat(uneven[3]:shape(), ","), "3")
  assert_eq(uneven[3]:totable()[3], 6)

  assert_error(function() context:pad(matrix, { { 1 } }) end, "pairs")
  assert_error(function()
    context:pad(matrix, { { 1, 1 }, { 1, 1 } }, "WRAP")
  end, "mode")
  assert_error(function() context:tile(vector, { -1 }) end, "non-negative")
  assert_error(function() context:split(vector, 0, 0) end, "positive")
  assert_error(function() context:split(vector, { 1, -1 }, 0) end,
    "non-negative")
  context:close()
end)

test("finalizes unclosed eager contexts and handles", function()
  local capi = require("tensorflow.capi")
  local before_contexts = capi.released.contexts
  local before_tensors = capi.released.eager_tensors
  do
    local context = tf.eager.Context.new()
    for i = 1, 10 do
      local value = context:constant({ i })
      assert_eq(value:totable()[1], i)
    end
  end
  for _ = 1, 5 do collectgarbage("collect") end
  assert_true(capi.released.contexts >= before_contexts + 1)
  assert_true(capi.released.eager_tensors >= before_tensors + 10)
end)

test("stacks, unstacks, encodes, and clips eager tensors", function()
  local context = tf.eager.Context.new()
  local a = context:constant({ 1, 2 })
  local b = context:constant({ 3, 4 })
  local rows = context:stack({ a, b }, 0)
  local columns = context:stack({ a, b }, 1)
  assert_eq(table.concat(rows:shape(), ","), "2,2")
  assert_eq(rows:totable()[1][1], 1)
  assert_eq(rows:totable()[2][2], 4)
  assert_eq(table.concat(columns:shape(), ","), "2,2")
  assert_eq(columns:totable()[1][2], 3)
  assert_eq(columns:totable()[2][1], 2)

  local row_parts = context:unstack(rows, 2, 0)
  local column_parts = context:unstack(columns, 2, 1)
  assert_eq(#row_parts, 2)
  assert_eq(#column_parts, 2)
  assert_eq(row_parts[1]:totable()[2], 2)
  assert_eq(row_parts[2]:totable()[1], 3)
  assert_eq(column_parts[1]:totable()[1], 1)
  assert_eq(column_parts[2]:totable()[2], 4)

  local encoded = context:one_hot(context:constant({ 0, 2 }, "int32"), 3,
    { dtype = "int32", on_value = 1, off_value = 0 })
  assert_eq(encoded:dtype(), "int32")
  assert_eq(table.concat(encoded:shape(), ","), "2,3")
  assert_eq(encoded:totable()[1][1], 1)
  assert_eq(encoded:totable()[1][2], 0)
  assert_eq(encoded:totable()[2][3], 1)

  local clipped = context:clip_by_value(context:constant({ -2, 0, 3 }), -1, 1)
  assert_eq(clipped:totable()[1], -1)
  assert_eq(clipped:totable()[2], 0)
  assert_eq(clipped:totable()[3], 1)

  assert_error(function() context:stack({}, 0) end, "non-empty")
  assert_error(function() context:stack({ a }, 0.5) end, "axis")
  assert_error(function() context:unstack(rows, 0, 0) end, "positive")
  assert_error(function() context:unstack(rows, 2, 0.5) end, "axis")
  assert_error(function() context:one_hot(a, 0) end, "positive")
  assert_error(function() context:clip_by_value(a, "-1", 1) end, "numeric")
  context:close()
end)

test("compares and combines eager tensors", function()
  local context = tf.eager.Context.new()
  local x = context:constant({ 1, 2, 3 }, "int32")
  local y = context:constant({ 2, 2, 2 }, "int32")
  local equal = context:equal(x, y)
  local not_equal = context:not_equal(x, y)
  local greater = context:greater(x, y)
  local greater_equal = context:greater_equal(x, y)
  local less = context:less(x, y)
  local less_equal = context:less_equal(x, y)
  assert_eq(equal:dtype(), "bool")
  assert_eq(equal:totable()[1], false)
  assert_eq(equal:totable()[2], true)
  assert_eq(not_equal:totable()[1], true)
  assert_eq(not_equal:totable()[3], true)
  assert_eq(greater:totable()[3], true)
  assert_eq(greater_equal:totable()[2], true)
  assert_eq(less:totable()[1], true)
  assert_eq(less_equal:totable()[3], false)

  local a = context:constant({ true, true, false })
  local b = context:constant({ true, false, false })
  local conjunction = context:logical_and(a, b)
  local disjunction = context:logical_or(a, b)
  local exclusive = context:logical_xor(a, b)
  local negation = context:logical_not(a)
  assert_eq(conjunction:totable()[1], true)
  assert_eq(conjunction:totable()[2], false)
  assert_eq(disjunction:totable()[2], true)
  assert_eq(exclusive:totable()[1], false)
  assert_eq(exclusive:totable()[2], true)
  assert_eq(negation:totable()[1], false)
  assert_eq(negation:totable()[3], true)

  local flags = context:constant({
    { true, true, false },
    { true, true, true },
  })
  local all_rows = context:reduce_all(flags, { 1 })
  local any_rows = context:reduce_any(flags, { 1 })
  local all_values = context:reduce_all(flags, { 0, 1 })
  assert_eq(all_rows:dtype(), "bool")
  assert_eq(all_rows:totable()[1], false)
  assert_eq(all_rows:totable()[2], true)
  assert_eq(any_rows:totable()[1], true)
  assert_eq(any_rows:totable()[2], true)
  assert_eq(all_values:totable(), false)

  local maximum = context:maximum(context:constant({ 1, 5, 3 }),
    context:constant({ 4, 2, 3 }))
  local minimum = context:minimum(context:constant({ 1, 5, 3 }),
    context:constant({ 4, 2, 3 }))
  assert_eq(table.concat(maximum:totable(), ","), "4,5,3")
  assert_eq(table.concat(minimum:totable(), ","), "1,2,3")
  assert_error(function() context:reduce_all(flags, 0) end, "axes")
  context:close()
end)

test("executes eager modern activations", function()
  local context = tf.eager.Context.new()
  local x = context:constant({ 1, -1 })
  local gelu = context:gelu(x):totable()
  local swish = context:swish(x):totable()
  local mish = context:mish(x):totable()
  local hard = context:hard_sigmoid(x):totable()
  local hard_swish = context:hard_swish(x):totable()
  assert_true(math.abs(gelu[1] - 0.8413447) < 1e-5)
  assert_true(math.abs(swish[1] - 0.7310586) < 1e-5)
  assert_true(math.abs(mish[1] - 0.8650984) < 1e-5)
  assert_true(math.abs(hard[1] - 0.7) < 1e-6)
  assert_true(math.abs(hard[2] - 0.3) < 1e-6)
  assert_true(math.abs(hard_swish[1] - 0.7) < 1e-6)
  assert_true(math.abs(hard_swish[2] + 0.3) < 1e-6)
  context:close()
end)

test("executes eager nn helpers", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ { 1, 2 } })
  local bias = context:constant({ 1, 1 })
  local biased = context:bias_add(value, bias):totable()
  assert_eq(table.concat(biased[1], ","), "2,3")

  local l2 = context:l2_loss(context:constant({ 3, 4 })):totable()
  assert_true(math.abs(l2 - 12.5) < 1e-6)

  local crelu = context:crelu(context:constant({ -1, 2 })):totable()
  assert_eq(table.concat(crelu, ","), "0,2,1,0")

  local dropped = context:dropout(context:constant({ -1, 2 }), 0.5,
    { training = false }):totable()
  assert_eq(table.concat(dropped, ","), "-1,2")

  local wce = context:weighted_cross_entropy_with_logits(
    context:constant({ 0 }), context:constant({ 1 }), 2):totable()
  assert_true(math.abs(wce[1] - 2 * math.log(2)) < 1e-5)
  context:close()
end)

test("executes eager convolution and pooling", function()
  local context = tf.eager.Context.new()
  local image = context:constant({ { { { 2 } } } })
  local filter = context:constant({ { { { 3 } } } })
  local convolved = context:conv2d(image, filter, 1, "VALID"):totable()
  local depthwise = context:depthwise_conv2d(image, filter, 1, "VALID"):totable()
  local pointwise = context:constant({ { { { 1 } } } })
  local separable = context:separable_conv2d(image, filter, pointwise, 1,
    "VALID"):totable()
  local pooled = context:constant({ { { { 1 }, { 2 } }, { { 3 }, { 4 } } } })
  local average = context:avg_pool(pooled, 2, 2, "VALID"):totable()
  local maximum = context:max_pool(pooled, 2, 2, "VALID"):totable()
  assert_true(math.abs(convolved[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(depthwise[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(separable[1][1][1][1] - 6) < 1e-6)
  assert_true(math.abs(average[1][1][1][1] - 2.5) < 1e-6)
  assert_true(math.abs(maximum[1][1][1][1] - 4) < 1e-6)
  context:close()
end)

test("executes eager image flips and adjustments", function()
  local context = tf.eager.Context.new()
  local image = context:constant({
    { { 1 }, { 2 } }, { { 3 }, { 4 } },
  })
  local horizontal = context:flip_left_right(image):totable()
  local vertical = context:flip_up_down(image):totable()
  assert_eq(horizontal[1][1][1], 2)
  assert_eq(horizontal[2][1][1], 4)
  assert_eq(vertical[1][1][1], 3)
  assert_eq(vertical[2][1][1], 1)

  local rgb = context:constant({
    { { { 1, 0, 0 }, { 0, 1, 0 } } },
  })
  local hue = context:adjust_hue(rgb, 0.1)
  local contrast = context:adjust_contrast(rgb, 1.2)
  local saturation = context:adjust_saturation(rgb, 1.2)
  assert_eq(table.concat(hue:shape(), ","), "1,1,2,3")
  assert_eq(table.concat(contrast:shape(), ","), "1,1,2,3")
  assert_eq(table.concat(saturation:shape(), ","), "1,1,2,3")
  context:close()
end)

test("executes eager nn loss helpers", function()
  local context = tf.eager.Context.new()
  local zero = context:constant({ 0 })
  local one = context:constant({ 1 })
  local sigmoid_ce = context:sigmoid_cross_entropy_with_logits(zero,
    one):totable()
  assert_true(math.abs(sigmoid_ce[1] - math.log(2)) < 1e-5)

  local logits = context:constant({ { 1, 0 } })
  local labels = context:constant({ 0 }, "int32")
  local sparse = context:sparse_softmax_cross_entropy_with_logits(logits,
    labels):totable()
  assert_true(math.abs(sparse[1] - math.log(1 + math.exp(-1))) < 1e-5)

  local poisson = context:log_poisson_loss(zero,
    context:constant({ 0 })):totable()
  assert_true(math.abs(poisson[1] - 1) < 1e-5)

  local average = context:compute_average_loss(
    context:constant({ 1, 2, 3 }), 3):totable()
  assert_true(math.abs(average - 2) < 1e-6)

  local normalized = context:batch_normalization(
    context:constant({ 1, 2 }), context:constant(1), context:constant(1),
    context:constant(0), context:constant(1)):totable()
  assert_true(math.abs(normalized[1]) < 1e-3)
  assert_true(math.abs(normalized[2] - 1) < 1e-3)
  context:close()
end)

test("executes eager random image operations", function()
  local context = tf.eager.Context.new()
  local image = context:constant({
    { { { 1, 0, 0 }, { 0, 1, 0 } }, { { 0, 0, 1 }, { 1, 1, 1 } } },
  })
  local horizontal = context:random_flip_left_right(image, 1)
  local vertical = context:random_flip_up_down(image, 2)
  local brightness = context:random_brightness(image, 0.1, 3)
  local contrast = context:random_contrast(image, 0.8, 1.2, 4)
  local saturation = context:random_saturation(image, 0.8, 1.2, 5)
  for _, value in ipairs({ horizontal, vertical, brightness, contrast,
      saturation }) do
    assert_eq(table.concat(value:shape(), ","), "1,2,2,3")
  end
  context:close()
end)

test("executes eager moments", function()
  local context = tf.eager.Context.new()
  local moments = context:moments(context:constant({ 1, 2, 3 }), { 0 }, false)
  assert_true(math.abs(moments[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(moments[2]:totable() - 2 / 3) < 1e-6)
  context:close()
end)

test("executes eager normalization, lookup, and JPEG ops", function()
  local context = tf.eager.Context.new()
  local volume = context:constant({ { { { 1, 2, 3 } } } })
  local lrn = context:lrn(volume)
  assert_eq(table.concat(lrn:shape(), ","), "1,1,1,3")

  local table_input = context:constant({ { 1, 2 }, { 3, 4 } })
  local lookup = context:embedding_lookup(table_input,
    context:constant({ 1 }, "int32")):totable()
  assert_eq(table.concat(lookup[1], ","), "3,4")

  local logits = context:constant({ { 1, 0 } })
  local labels = context:constant({ { 1, 0 } })
  local ce = context:softmax_cross_entropy_with_logits(logits,
    labels):totable()
  assert_true(math.abs(ce[1] - math.log(1 + math.exp(-1))) < 1e-5)

  local image = context:constant({ { { 255 } , { 0 } }, { { 0 }, { 255 } } },
    "uint8")
  local adjusted = context:adjust_jpeg_quality(image, 80)
  assert_eq(table.concat(adjusted:shape(), ","), "2,2,1")

  local cropped = context:random_crop(image, 1, 1, 1)
  assert_eq(table.concat(cropped:shape(), ","), "1,1,1")
  context:close()
end)

test("executes eager math helpers", function()
  local context = tf.eager.Context.new()
  local one = context:constant(1)
  local two = context:constant(2)
  local next_value = context:nextafter(one, two):totable()
  assert_true(next_value > 1)
  local beta = context:lbeta(one, one):totable()
  assert_true(math.abs(beta) < 1e-6)
  assert_eq(context:is_non_decreasing(
    context:constant({ 1, 2, 2 })):totable(), true)
  assert_eq(context:is_strictly_increasing(
    context:constant({ 1, 2, 3 })):totable(), true)
  assert_eq(context:is_strictly_increasing(
    context:constant({ 1, 1 })):totable(), false)
  local log_sigmoid = context:log_sigmoid(context:constant({ 0 })):totable()
  assert_true(math.abs(log_sigmoid[1] + math.log(2)) < 1e-6)
  context:close()
end)

test("executes eager 1-D depthwise and separable convolution", function()
  local context = tf.eager.Context.new()
  local input = context:constant({ { { 1, 2 }, { 3, 4 } } })
  local depthwise_filter = context:constant({ { { { 1 }, { 2 } } } })
  local pointwise_filter = context:constant({ { { { 1 }, { 1 } } } })
  local depthwise = context:depthwise_conv1d(input, depthwise_filter, 1,
    "SAME")
  local separable = context:separable_conv1d(input, depthwise_filter,
    pointwise_filter, 1, "SAME")
  assert_eq(table.concat(depthwise:shape(), ","), "1,2,2")
  assert_eq(table.concat(separable:shape(), ","), "1,2,1")
  context:close()
end)

test("executes eager signal transforms", function()
  local context = tf.eager.Context.new()
  local audio = context:constant({
    { 1 }, { 2 }, { 3 }, { 4 }, { 5 }, { 6 }, { 7 }, { 8 },
  })
  local spectrogram = context:spectrogram(audio, 4, 2)
  local power = context:power_to_db(context:constant(10), 1):totable()
  local amplitude = context:amplitude_to_db(context:constant(10), 1):totable()
  local log_mel = context:log_mel_spectrogram(spectrogram, 3, 8000, 0, 4000)
  local mfccs = context:mfccs(spectrogram, 3, 2, 8000, 0, 4000)
  assert_eq(table.concat(spectrogram:shape(), ","), "1,3,3")
  assert_true(math.abs(power - 10) < 1e-5)
  assert_true(math.abs(amplitude - 20) < 1e-5)
  assert_eq(table.concat(log_mel:shape(), ","), "3,3")
  assert_eq(table.concat(mfccs:shape(), ","), "3,2")
  context:close()
end)

test("executes eager quantization", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 0, 0.5, 1 })
  local low = context:constant(0)
  local high = context:constant(1)
  local quantized = context:quantize(values, low, high)
  local restored = context:dequantize(quantized[1], quantized[2],
    quantized[3]):totable()
  assert_true(math.abs(restored[2] - 0.5) < 0.01)
  local fake = context:fake_quant_with_min_max_args(values,
    { min = 0, max = 1 }):totable()
  assert_true(math.abs(fake[3] - 1) < 0.01)
  local fake_vars = context:fake_quant_with_min_max_vars(values, low,
    high):totable()
  assert_true(math.abs(fake_vars[2] - 0.5) < 0.01)
  local per_channel = context:fake_quant_with_min_max_vars_per_channel(
    context:constant({ 1, 1 }), context:constant({ 0, 0 }),
    context:constant({ 1, 1 })):totable()
  assert_true(math.abs(per_channel[1] - 1) < 0.01)
  context:close()
end)

test("executes eager file, hue, and JPEG ops", function()
  local context = tf.eager.Context.new()
  local path = os.tmpname()
  local file = assert(io.open(path, "wb"))
  file:write("hello")
  file:close()
  local filename = context:constant(path, "string")
  local contents = context:read_file(filename):totable()
  assert_eq(contents, "hello")
  local matches = context:matching_files(filename):totable()
  assert_true(#matches >= 1)
  local target = os.tmpname()
  context:write_file(context:constant(target, "string"),
    context:constant("written", "string"))
  local output = assert(io.open(target, "rb"))
  assert_eq(output:read("*a"), "written")
  output:close()
  os.remove(path)
  os.remove(target)

  local rgb = context:constant({ { { { 1, 0, 0 } } } })
  assert_eq(table.concat(context:random_hue(rgb, 0.1, 1):shape(), ","),
    "1,1,1,3")
  local image = context:constant({ { { 255 } } }, "uint8")
  assert_eq(table.concat(context:random_jpeg_quality(image, 60, 90, 2):shape(),
    ","), "1,1,1")
  context:close()
end)

test("executes eager assertions", function()
  local context = tf.eager.Context.new()
  local one = context:constant(1)
  local two = context:constant(2)
  context:assert_equal(one, one)
  context:assert_near(one, one, 1e-5)
  context:assert_positive(one)
  context:assert_non_negative(one)
  context:assert_less(one, two)
  local ok = pcall(function() context:assert_equal(one, two) end)
  assert_eq(ok, false)
  context:close()
end)

test("executes eager 1-D and 3-D convolution and pooling", function()
  local context = tf.eager.Context.new()
  local sequence = context:constant({ { { 1 }, { 2 }, { 3 } } })
  local filter1 = context:constant({ { { { 1 } }, { { 1 } } } })
  local conv1 = context:conv1d(sequence, filter1, 1, "VALID")
  assert_eq(table.concat(conv1:shape(), ","), "1,2,1")

  local volume = context:ones({ 1, 2, 2, 2, 1 })
  local filter3 = context:ones({ 1, 1, 1, 1, 1 })
  local conv3 = context:conv3d(volume, filter3, 1, "SAME")
  local transposed = context:conv3d_transpose(volume, filter3,
    { 1, 2, 2, 2, 1 }, 1, "SAME")
  local maximum = context:max_pool3d(volume, 2, 2, "VALID")
  local average = context:avg_pool3d(volume, 2, 2, "VALID")
  assert_eq(table.concat(conv3:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(transposed:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(maximum:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(average:shape(), ","), "1,1,1,1,1")
  context:close()
end)

test("executes eager Unicode scripts and offsets", function()
  local context = tf.eager.Context.new()
  local scripts = context:unicode_script(context:constant({ 65, 48 },
    "int32"))
  assert_eq(table.concat(scripts:shape(), ","), "2")
  local decoded = context:unicode_decode_with_offsets(
    context:constant({ "ab" }))
  assert_eq(table.concat(decoded[2]:totable(), ","), "97,98")
  assert_eq(table.concat(decoded[3]:totable(), ","), "0,1")
  context:close()
end)

test("executes eager stateless binomial and truncated normal", function()
  local context = tf.eager.Context.new()
  local binomial = context:stateless_random_binomial({ 2 }, { 1, 2 },
    context:constant(10), context:constant(0.5))
  local truncated = context:stateless_truncated_normal({ 2 }, { 3, 4 })
  assert_eq(table.concat(binomial:shape(), ","), "2")
  assert_eq(binomial:dtype(), "int32")
  assert_eq(table.concat(truncated:shape(), ","), "2")
  context:close()
end)

test("executes eager convolution gradients and argmax pooling", function()
  local context = tf.eager.Context.new()
  local gradient = context:ones({ 1, 2, 2, 1 })
  local filter = context:ones({ 1, 1, 1, 1 })
  local input = context:ones({ 1, 2, 2, 1 })
  local input_grad = context:conv2d_backprop_input({ 1, 2, 2, 1 }, filter,
    gradient, 1, "SAME")
  local filter_grad = context:conv2d_backprop_filter(input, { 1, 1, 1, 1 },
    gradient, 1, "SAME")
  local depthwise_grad = context:depthwise_conv2d_backprop_input(
    { 1, 2, 2, 1 }, filter, gradient, 1, "SAME")
  local depthwise_filter = context:depthwise_conv2d_backprop_filter(input,
    { 1, 1, 1, 1 }, gradient, 1, "SAME")
  local pooled = context:max_pool_with_argmax(input, 2, 2, "VALID")
  assert_eq(table.concat(input_grad:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(filter_grad:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(depthwise_grad:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(depthwise_filter:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(pooled[1]:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(pooled[2]:shape(), ","), "1,1,1,1")
  context:close()
end)

test("executes eager 3-D and pooling gradients", function()
  local context = tf.eager.Context.new()
  local volume = context:ones({ 1, 2, 2, 2, 1 })
  local small_volume = context:ones({ 1, 1, 1, 1, 1 })
  local conv_filter = context:conv3d_backprop_filter(volume, { 1, 1, 1, 1, 1 },
    volume, 1, "SAME")
  local avg3 = context:avg_pool3d_grad({ 1, 2, 2, 2, 1 }, small_volume, 2, 2,
    "VALID")
  local max3 = context:max_pool3d_grad(volume, small_volume, small_volume, 2,
    2, "VALID")
  local image = context:ones({ 1, 2, 2, 1 })
  local small_image = context:ones({ 1, 1, 1, 1 })
  local avg2 = context:avg_pool_grad({ 1, 2, 2, 1 }, small_image, 2, 2,
    "VALID")
  local max2 = context:max_pool_grad(image, small_image, small_image, 2, 2,
    "VALID")
  assert_eq(table.concat(conv_filter:shape(), ","), "1,1,1,1,1")
  assert_eq(table.concat(avg3:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(max3:shape(), ","), "1,2,2,2,1")
  assert_eq(table.concat(avg2:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(max2:shape(), ","), "1,2,2,1")
  context:close()
end)

test("executes eager fused batch normalization", function()
  local context = tf.eager.Context.new()
  local input = context:ones({ 1, 2, 2, 1 })
  local scale = context:ones({ 1 })
  local offset = context:zeros({ 1 })
  local mean = context:zeros({ 1 })
  local variance = context:ones({ 1 })
  local fused = context:fused_batch_norm(input, scale, offset, mean, variance)
  local fused3 = context:fused_batch_norm_v3(input, scale, offset, mean,
    variance)
  assert_eq(table.concat(fused[1]:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(fused3[1]:shape(), ","), "1,2,2,1")
  assert_eq(#fused, 5)
  assert_eq(#fused3, 6)
  context:close()
end)

test("executes eager CTC and sampled losses", function()
  local context = tf.eager.Context.new()
  local inputs = context:ones({ 2, 1, 3 })
  local lengths = context:constant({ 1 }, "int32")
  local ctc = context:ctc_loss(inputs,
    context:constant({ { 0, 0 } }, "int64"),
    context:constant({ 1 }, "int32"), lengths)
  local greedy = context:ctc_greedy_decoder(inputs, lengths)
  local beam = context:ctc_beam_search_decoder(inputs, lengths, 1, 1)
  assert_eq(table.concat(ctc[1]:shape(), ","), "1")
  assert_eq(table.concat(greedy[1]:shape(), ","), "1,2")
  assert_eq(#greedy, 4)
  assert_eq(#beam, 4)

  local nce_inputs = context:ones({ 1, 2 })
  local weights = context:ones({ 3, 2 })
  local biases = context:zeros({ 3 })
  local labels = context:constant({ { 0 } }, "int32")
  local nce = context:nce_loss(nce_inputs, weights, biases, labels, 1)
  local sampled = context:sampled_softmax_loss(nce_inputs, weights, biases,
    labels, 1)
  assert_eq(#nce:shape(), 0)
  assert_eq(#sampled:shape(), 0)
  context:close()
end)

test("executes eager complex construction and conjugate", function()
  local context = tf.eager.Context.new()
  local real = context:constant({ 1, 3 })
  local imaginary = context:constant({ 2, 4 })
  local value = context:complex(real, imaginary)
  local conjugate = context:conj(value)
  assert_eq(table.concat(value:shape(), ","), "2")
  assert_eq(value:dtype(), "complex64")
  assert_true(math.abs(context:real(value):totable()[1] - 1) < 1e-6)
  assert_true(math.abs(context:imag(conjugate):totable()[1] + 2) < 1e-6)
  context:close()
end)

test("executes eager shape and rank queries", function()
  local context = tf.eager.Context.new()
  local matrix = context:ones({ 2, 3 })
  local shape = context:shape(matrix)
  local rank = context:rank(matrix)
  local size = context:size(matrix)
  local ensured = context:ensure_shape(matrix, { 2, 3 })
  local shapes = context:shape_n({ matrix, context:ones({ 4 }) })
  assert_eq(table.concat(shape:totable(), ","), "2,3")
  assert_eq(rank:totable(), 2)
  assert_eq(size:totable(), 6)
  assert_eq(table.concat(ensured:shape(), ","), "2,3")
  assert_eq(#shapes, 2)
  assert_eq(table.concat(shapes[1]:totable(), ","), "2,3")
  assert_eq(table.concat(shapes[2]:totable(), ","), "4")
  context:close()
end)

test("executes eager bitwise operations", function()
  local context = tf.eager.Context.new()
  local a = context:constant({ 6 }, "int32")
  local b = context:constant({ 3 }, "int32")
  local and_op = context:bitwise_and(a, b)
  local or_op = context:bitwise_or(a, b)
  local xor_op = context:bitwise_xor(a, b)
  local shift = context:left_shift(context:constant({ 1 }, "int32"), b)
  local invert = context:invert(context:constant({ 0 }, "int32"))
  assert_eq(and_op:totable()[1], 2)
  assert_eq(or_op:totable()[1], 7)
  assert_eq(xor_op:totable()[1], 5)
  assert_eq(shift:totable()[1], 8)
  assert_eq(invert:totable()[1], -1)
  context:close()
end)

test("executes eager shift, slice, and complex abs", function()
  local context = tf.eager.Context.new()
  local shifted = context:right_shift(context:constant({ 8 }, "int32"),
    context:constant({ 1 }, "int32"))
  assert_eq(shifted:totable()[1], 4)
  local sliced = context:strided_slice(context:constant({ 1, 2, 3, 4 }),
    { 0 }, { 4 }, { 2 })
  assert_eq(table.concat(sliced:totable(), ","), "1,3")
  local complex = context:complex(context:constant({ 3 }), context:constant({ 4 }))
  local magnitude = context:complex_abs(complex)
  assert_true(math.abs(magnitude:totable()[1] - 5) < 1e-5)
  context:close()
end)

test("executes eager Bessel K and variable JPEG encoding", function()
  local context = tf.eager.Context.new()
  local one = context:constant({ 1 })
  local k0e = context:bessel_k0e(one)
  local k1e = context:bessel_k1e(one)
  assert_true(math.abs(k0e:totable()[1] - 1.1444631) < 1e-5)
  assert_true(math.abs(k1e:totable()[1] - 1.6361531) < 1e-5)
  local image = context:constant({ { { 0 }, { 0 }, { 0 } } }, "uint8")
  local encoded = context:encode_jpeg_variable_quality(image, 80)
  assert_eq(#encoded:shape(), 0)
  context:close()
end)

test("executes eager atan2", function()
  local context = tf.eager.Context.new()
  local result = context:atan2(context:constant({ 1 }), context:constant({ 1 }))
  assert_true(math.abs(result:totable()[1] - math.pi / 4) < 1e-5)
  context:close()
end)

test("executes eager floor and truncate division", function()
  local context = tf.eager.Context.new()
  local seven = context:constant({ 7 }, "int32")
  local minus_seven = context:constant({ -7 }, "int32")
  local two = context:constant({ 2 }, "int32")
  local floor_div = context:floor_div(seven, two)
  local truncate_div = context:truncate_div(minus_seven, two)
  local truncate_mod = context:truncate_mod(minus_seven, two)
  assert_eq(floor_div:totable()[1], 3)
  assert_eq(truncate_div:totable()[1], -3)
  assert_eq(truncate_mod:totable()[1], -1)
  context:close()
end)

test("executes eager squared difference", function()
  local context = tf.eager.Context.new()
  local result = context:squared_difference(context:constant({ 3 }),
    context:constant({ 1 }))
  assert_true(math.abs(result:totable()[1] - 4) < 1e-6)
  context:close()
end)

test("executes eager activation gradients", function()
  local context = tf.eager.Context.new()
  local one = context:constant({ 1 })
  local zero = context:constant({ 0 })
  local relu = context:relu_grad(one, context:constant({ -1 }))
  local relu6 = context:relu6_grad(one, context:constant({ 7 }))
  local elu = context:elu_grad(one, zero)
  local softplus = context:softplus_grad(one, zero)
  local tanh = context:tanh_grad(one, zero)
  assert_true(math.abs(relu:totable()[1]) < 1e-6)
  assert_true(math.abs(relu6:totable()[1]) < 1e-6)
  assert_true(math.abs(elu:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(softplus:totable()[1] - 0.5) < 1e-5)
  assert_true(math.abs(tanh:totable()[1] - 1) < 1e-6)
  context:close()
end)

test("executes additional eager activation gradients", function()
  local context = tf.eager.Context.new()
  local one = context:constant({ 1 })
  local zero = context:constant({ 0 })
  local half = context:constant({ 0.5 })
  local sigmoid = context:sigmoid_grad(one, half)
  local softsign = context:softsign_grad(one, zero)
  local rsqrt = context:rsqrt_grad(one, one)
  local sqrt = context:sqrt_grad(one, one)
  local reciprocal = context:reciprocal_grad(one, one)
  assert_true(math.abs(sigmoid:totable()[1] - 0.25) < 1e-6)
  assert_true(math.abs(softsign:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(rsqrt:totable()[1] + 0.5) < 1e-6)
  assert_true(math.abs(sqrt:totable()[1] - 0.5) < 1e-6)
  assert_true(math.abs(reciprocal:totable()[1] + 1) < 1e-6)
  context:close()
end)

test("executes eager bias add and activation gradients", function()
  local context = tf.eager.Context.new()
  local matrix = context:ones({ 2, 3 })
  local bias_grad = context:bias_add_grad(matrix)
  local one = context:constant({ 1 })
  local negative = context:constant({ -1 })
  local leaky = context:leaky_relu_grad(one, negative, 0.1)
  local selu = context:selu_grad(one, one)
  assert_eq(table.concat(bias_grad:shape(), ","), "3")
  assert_true(math.abs(leaky:totable()[1] - 0.1) < 1e-6)
  assert_true(math.abs(selu:totable()[1] - 1.0507009) < 1e-5)
  context:close()
end)

test("executes eager inverse trig and sin/cos", function()
  local context = tf.eager.Context.new()
  local zero = context:constant({ 0 })
  local one = context:constant({ 1 })
  local sin = context:sin(zero)
  local cos = context:cos(zero)
  local acos = context:acos(one)
  local asin = context:asin(zero)
  local atan = context:atan(zero)
  assert_true(math.abs(sin:totable()[1]) < 1e-6)
  assert_true(math.abs(cos:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(acos:totable()[1]) < 1e-6)
  assert_true(math.abs(asin:totable()[1]) < 1e-6)
  assert_true(math.abs(atan:totable()[1]) < 1e-6)
  context:close()
end)

test("executes eager tan, shuffle, and bucketize", function()
  local context = tf.eager.Context.new()
  local zero = context:constant({ 0 })
  local tan = context:tan(zero)
  local shuffled = context:stateless_shuffle(
    context:constant({ 1, 2, 3 }), 1, 2, 1)
  local bucket = context:bucketize(context:constant({ 0.5 }), { 0, 1 })
  assert_true(math.abs(tan:totable()[1]) < 1e-6)
  assert_eq(table.concat(shuffled:shape(), ","), "3")
  assert_eq(bucket:totable()[1], 1)
  context:close()
end)

test("executes eager GIF decode and JPEG shape", function()
  local context = tf.eager.Context.new()
  local hex = "47494638396101000100800000ffffff00000021f90401000000002c" ..
    "00000000010001000002024401003b"
  local gif = hex:gsub("%x%x", function(h)
    return string.char(tonumber(h, 16))
  end)
  local decoded = context:decode_gif(context:constant(gif, "string"))
  assert_eq(table.concat(decoded:shape(), ","), "1,1,1,3")
  local image = context:ones({ 2, 2, 3 }, "uint8")
  local encoded = context:encode_jpeg(image)
  local shape = context:extract_jpeg_shape(encoded)
  assert_eq(table.concat(shape:totable(), ","), "2,2,3")
  context:close()
end)

test("executes eager BMP decode", function()
  local context = tf.eager.Context.new()
  local hex = "424d3a000000000000003600000028000000010000000100000001" ..
    "0018000000000004000000000000000000000000000000000000000000ff00"
  local bmp = hex:gsub("%x%x", function(h)
    return string.char(tonumber(h, 16))
  end)
  local decoded = context:decode_bmp(context:constant(bmp, "string"), 3)
  assert_eq(table.concat(decoded:shape(), ","), "1,1,3")
  context:close()
end)

test("executes eager string hash, JPEG crop, and complex alias", function()
  local context = tf.eager.Context.new()
  local hashed = context:string_to_hash_bucket(
    context:constant({ "a" }, "string"), 10)
  assert_eq(table.concat(hashed:shape(), ","), "1")
  local image = context:ones({ 2, 2, 3 }, "uint8")
  local encoded = context:encode_jpeg(image)
  local cropped = context:decode_and_crop_jpeg(encoded, { 0, 0, 1, 1 }, 3)
  assert_eq(table.concat(cropped:shape(), ","), "1,1,3")
  local complex = context:complex_tensor(context:constant({ 3 }),
    context:constant({ 4 }))
  assert_true(math.abs(complex:totable()[1].imag - 4) < 1e-6)
  context:close()
end)

test("executes eager serialize and parse tensor", function()
  local context = tf.eager.Context.new()
  local value = context:constant({ 3, 4 })
  local serialized = context:serialize_tensor(value)
  local parsed = context:parse_tensor(serialized, "float32")
  assert_eq(table.concat(parsed:totable(), ","), "3,4")
  context:close()
end)

test("executes eager bitcast, approximate equality, identity_n, prevent grad", function()
  local context = tf.eager.Context.new()
  local one = context:constant({ 1 })
  local bits = context:bitcast(one, "int32")
  local near = context:approximate_equal(one, context:constant({ 1.000001 }),
    1e-4)
  local identity = context:identity_n({ one, context:constant({ 2 }) })
  local prevented = context:prevent_gradient(one, "stop")
  assert_eq(bits:totable()[1], 1065353216)
  assert_eq(near:totable()[1], true)
  assert_eq(#identity, 2)
  assert_true(math.abs(identity[2]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(prevented:totable()[1] - 1) < 1e-6)
  context:close()
end)

test("executes eager determinant and symmetric eigendecomposition", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 2, 0 }, { 0, 3 } }, "float64")
  local determinant = context:matrix_determinant(matrix)
  local decomposition = context:eigh(matrix)
  assert_true(math.abs(determinant:totable() - 6) < 1e-6)
  assert_eq(table.concat(decomposition[1]:totable(), ","), "2,3")
  assert_eq(table.concat(decomposition[2]:shape(), ","), "2,2")
  context:close()
end)

test("executes eager symmetric eigenvalues only", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 2, 0 }, { 0, 3 } }, "float64")
  local values = context:eigvalsh(matrix)
  assert_eq(table.concat(values:totable(), ","), "2,3")
  context:close()
end)

test("executes eager banded triangular solve", function()
  local context = tf.eager.Context.new()
  local matrix = context:constant({ { 2, 4 }, { 0, 1 } }, "float64")
  local rhs = context:constant({ { 2 }, { 8 } }, "float64")
  local solved = context:banded_triangular_solve(matrix, rhs)
  local values = solved:totable()
  assert_true(math.abs(values[1][1] - 1) < 1e-6)
  assert_true(math.abs(values[2][1] - 1.75) < 1e-6)
  context:close()
end)

test("executes eager resize gradients", function()
  local context = tf.eager.Context.new()
  local small = context:ones({ 1, 1, 1, 1 })
  local original = context:ones({ 1, 2, 2, 1 })
  local bilinear = context:resize_bilinear_grad(small, original)
  local nearest = context:resize_nearest_neighbor_grad(small, { 2, 2 })
  assert_eq(table.concat(bilinear:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(nearest:shape(), ","), "1,2,2,1")
  context:close()
end)

test("executes eager crop-and-resize gradients", function()
  local context = tf.eager.Context.new()
  local image = context:ones({ 1, 2, 2, 1 })
  local boxes = context:constant({ { 0, 0, 1, 1 } })
  local box_ind = context:constant({ 0 }, "int32")
  local grads = context:ones({ 1, 1, 1, 1 })
  local grad_image = context:crop_and_resize_grad_image(grads, boxes, box_ind,
    { 1, 2, 2, 1 })
  local grad_boxes = context:crop_and_resize_grad_boxes(grads, image, boxes,
    box_ind)
  assert_eq(table.concat(grad_image:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(grad_boxes:shape(), ","), "1,4")
  context:close()
end)

test("executes eager conv2d transpose", function()
  local context = tf.eager.Context.new()
  local input = context:ones({ 1, 2, 2, 1 })
  local filter = context:ones({ 2, 2, 1, 1 })
  local transposed = context:conv2d_transpose(input, filter, { 1, 4, 4, 1 },
    2, "SAME")
  assert_eq(table.concat(transposed:shape(), ","), "1,4,4,1")
  context:close()
end)

test("executes eager Cholesky and max-pool second-order gradients", function()
  local context = tf.eager.Context.new()
  local identity = context:eye(2)
  local cholesky_grad = context:cholesky_grad(identity, identity)
  local small = context:ones({ 1, 1, 1, 1 })
  local image = context:ones({ 1, 2, 2, 1 })
  local pool_grad_grad = context:max_pool_grad_grad(image, small, image, 2,
    2, "VALID")
  assert_eq(table.concat(cholesky_grad:shape(), ","), "2,2")
  assert_eq(table.concat(pool_grad_grad:shape(), ","), "1,1,1,1")
  context:close()
end)

test("executes eager 3-D and V2 max-pool second-order gradients", function()
  local context = tf.eager.Context.new()
  local small = context:ones({ 1, 1, 1, 1 })
  local image = context:ones({ 1, 2, 2, 1 })
  local v2 = context:max_pool_grad_grad_v2(image, small, image,
    { 1, 2, 2, 1 }, { 1, 2, 2, 1 }, "VALID")
  local volume = context:ones({ 1, 2, 2, 2, 1 })
  local small_volume = context:ones({ 1, 1, 1, 1, 1 })
  local v3 = context:max_pool3d_grad_grad(volume, small_volume, volume, 2, 2,
    "VALID")
  assert_eq(#v2:shape(), 4)
  assert_eq(#v3:shape(), 5)
  context:close()
end)

test("executes eager truncated normal sampling", function()
  local context = tf.eager.Context.new()
  local normal = context:truncated_normal({ 3 }, "float32", { 1, 2 })
  local ones = context:ones({ 3 })
  local tenths = context:constant({ 0.1, 0.1, 0.1 })
  local zeros = context:zeros({ 3 })
  local twos = context:constant({ 2, 2, 2 })
  local bounded = context:parameterized_truncated_normal({ 3 }, ones,
    tenths, zeros, twos, "float32", { 3, 4 })
  assert_eq(table.concat(normal:shape(), ","), "3")
  assert_eq(table.concat(bounded:shape(), ","), "3")
  local values = bounded:totable()
  for index = 1, #values do
    assert_true(values[index] >= 0 and values[index] <= 2)
  end
  context:close()
end)

test("executes eager searchsorted and bounds", function()
  local context = tf.eager.Context.new()
  local sorted = context:constant({ 1, 3, 5 })
  local values = context:constant({ 0, 3, 6 })
  local left = context:searchsorted(sorted, values, "left")
  local right = context:searchsorted(sorted, values, "right")
  local matrix = context:constant({ { 1, 3, 5 } })
  local queries = context:constant({ { 0, 3, 6 } })
  local lower = context:lower_bound(matrix, queries)
  local upper = context:upper_bound(matrix, queries)
  assert_eq(table.concat(left:totable(), ","), "0,1,3")
  assert_eq(table.concat(right:totable(), ","), "0,2,3")
  assert_eq(table.concat(lower:totable()[1], ","), "0,1,3")
  assert_eq(table.concat(upper:totable()[1], ","), "0,2,3")
  context:close()
end)

test("executes eager meshgrid and unravel_index", function()
  local context = tf.eager.Context.new()
  local x = context:constant({ 0, 1 })
  local y = context:constant({ 10, 20 })
  local grid = context:meshgrid({ x, y }, "ij")
  local unraveled = context:unravel_index(context:constant({ 1 }, "int32"),
    { 2, 3 })
  assert_eq(table.concat(grid[1]:shape(), ","), "2,2")
  assert_eq(table.concat(grid[1]:totable()[1], ","), "0,0")
  assert_eq(table.concat(grid[2]:totable()[1], ","), "10,20")
  assert_eq(table.concat(unraveled:shape(), ","), "2,1")
  assert_eq(unraveled:totable()[1][1], 0)
  assert_eq(unraveled:totable()[2][1], 1)
  context:close()
end)

test("executes eager count_nonzero and zero_fraction", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 0, 1, 2, 0 })
  local count = context:count_nonzero(values)
  local fraction = context:zero_fraction(values)
  assert_true(math.abs(count:totable() - 2) < 1e-6)
  assert_true(math.abs(fraction:totable() - 0.5) < 1e-6)
  context:close()
end)

test("executes eager dynamic broadcast shapes", function()
  local context = tf.eager.Context.new()
  local args = context:broadcast_args({ 2, 1 }, { 3 })
  local dynamic = context:broadcast_dynamic_shape(
    context:constant({ 2, 1 }, "int32"),
    context:constant({ 3 }, "int32"))
  assert_eq(table.concat(args:totable(), ","), "2,3")
  assert_eq(table.concat(dynamic:totable(), ","), "2,3")
  context:close()
end)

test("executes eager stateless key and counter derivation", function()
  local context = tf.eager.Context.new()
  local pair = context:stateless_random_get_key_counter({ 1, 2 })
  local triple = context:stateless_random_get_key_counter_alg({ 1, 2 })
  local algorithm = context:stateless_random_get_alg()
  assert_eq(pair[1]:dtype(), "uint64")
  assert_eq(pair[2]:dtype(), "uint64")
  assert_eq(triple[1]:dtype(), "uint64")
  assert_eq(triple[2]:dtype(), "uint64")
  assert_eq(triple[3]:dtype(), "int32")
  assert_eq(algorithm:dtype(), "int32")
  context:close()
end)

test("executes eager pad_constant and mirror_pad", function()
  local context = tf.eager.Context.new()
  local vector = context:constant({ 1, 2 })
  local constant = context:pad_constant(vector, { { 1, 1 } }, 5)
  local source = context:constant({ 1, 2, 3 })
  local mirrored = context:mirror_pad(source, { { 0, 2 } }, "REFLECT")
  assert_eq(table.concat(constant:totable(), ","), "5,1,2,5")
  assert_eq(table.concat(mirrored:totable(), ","), "1,2,3,2,1")
  context:close()
end)

test("executes eager sparse_to_dense and sparse_reduce_sum", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int32")
  local values = context:constant({ 1, 2 })
  local dense = context:sparse_to_dense(indices, { 2, 2 }, values, 0)
  local reduced = context:sparse_reduce_sum(indices, values, { 2, 2 },
    { 0, 1 })
  assert_eq(dense:totable()[1][1], 1)
  assert_eq(dense:totable()[2][2], 2)
  assert_true(math.abs(reduced:totable() - 3) < 1e-6)
  context:close()
end)

test("executes eager sparse_reduce_max", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int32")
  local values = context:constant({ 1, 2 })
  local reduced = context:sparse_reduce_max(indices, values, { 2, 2 },
    { 0, 1 })
  assert_true(math.abs(reduced:totable() - 2) < 1e-6)
  context:close()
end)

test("executes eager sparse_fill_empty_rows", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 } }, "int32")
  local values = context:constant({ 1 })
  local outputs = context:sparse_fill_empty_rows(indices, values, { 2, 1 }, 0)
  assert_eq(#outputs, 4)
  assert_eq(outputs[1]:dtype(), "int64")
  assert_eq(outputs[2]:dtype(), "float32")
  assert_true(outputs[2]:totable()[2] == 0)
  context:close()
end)

test("executes eager sparse reduce sparse ops", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int32")
  local values = context:constant({ 1, 2 })
  local sum = context:sparse_reduce_sum_sparse(indices, values, { 2, 2 },
    { 0, 1 })
  local maximum = context:sparse_reduce_max_sparse(indices, values, { 2, 2 },
    { 0, 1 })
  assert_eq(#sum, 3)
  assert_eq(#maximum, 3)
  assert_true(math.abs(sum[2]:totable()[1] - 3) < 1e-6)
  assert_true(math.abs(maximum[2]:totable()[1] - 2) < 1e-6)
  context:close()
end)

test("executes eager sparse softmax and sparse reshape", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 0, 1 } }, "int32")
  local values = context:zeros({ 2 })
  local softmax = context:sparse_softmax(indices, values, { 1, 2 })
  local reshaped = context:sparse_reshape(
    context:constant({ { 0, 0 }, { 1, 1 } }, "int32"), { 2, 2 }, { 4 })
  assert_true(math.abs(softmax:totable()[1] - 0.5) < 1e-6)
  assert_eq(table.concat(reshaped[1]:shape(), ","), "2,1")
  assert_eq(reshaped[1]:totable()[2][1], 3)
  assert_eq(reshaped[2]:totable()[1], 4)
  context:close()
end)

test("executes eager sparse add and reorder", function()
  local context = tf.eager.Context.new()
  local a_indices = context:constant({ { 0, 0 } }, "int32")
  local b_indices = context:constant({ { 1, 1 } }, "int32")
  local sum = context:sparse_add(a_indices, context:constant({ 1 }),
    { 2, 2 }, b_indices, context:constant({ 2 }), { 2, 2 }, 0)
  local reordered = context:sparse_reorder(
    context:constant({ { 1, 0 }, { 0, 1 } }, "int32"),
    context:constant({ 3, 2 }), { 2, 2 })
  assert_eq(#sum, 3)
  assert_true(math.abs(sum[2]:totable()[1] + sum[2]:totable()[2] - 3) < 1e-6)
  assert_eq(reordered[1]:totable()[1][1], 0)
  assert_true(math.abs(reordered[2]:totable()[1] - 2) < 1e-6)
  context:close()
end)

test("executes eager sparse dense-cwise and slice", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int32")
  local values = context:constant({ 1, 2 })
  local dense = context:ones({ 2, 2 })
  local added = context:sparse_dense_cwise_add(indices, values, { 2, 2 },
    dense)
  local multiplied = context:sparse_dense_cwise_mul(indices, values,
    { 2, 2 }, dense)
  local sliced = context:sparse_slice(indices, values, { 2, 2 }, { 0, 0 },
    { 1, 2 })
  assert_eq(table.concat(added:shape(), ","), "2")
  assert_eq(table.concat(multiplied:shape(), ","), "2")
  assert_eq(#sliced, 3)
  assert_eq(sliced[1]:dtype(), "int64")
  assert_eq(sliced[2]:dtype(), "float32")
  context:close()
end)

test("executes eager sparse dense matmul and add", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 0, 1 } }, "int32")
  local values = context:constant({ 1, 2 })
  local matrix = context:constant({ { 1 }, { 2 } })
  local product = context:sparse_tensor_dense_matmul(indices, values,
    { 1, 2 }, matrix)
  local dense = context:constant({ { 10, 20 } })
  local added = context:sparse_tensor_dense_add(indices, values, { 1, 2 },
    dense)
  assert_true(math.abs(product:totable()[1][1] - 5) < 1e-6)
  assert_true(math.abs(added:totable()[1][1] - 11) < 1e-6)
  context:close()
end)

test("executes eager sparse concat and cwise div", function()
  local context = tf.eager.Context.new()
  local indices1 = context:constant({ { 0, 0 } }, "int32")
  local indices2 = context:constant({ { 0, 0 } }, "int32")
  local values1 = context:constant({ 1 })
  local values2 = context:constant({ 2 })
  local concatenated = context:sparse_concat({ indices1, indices2 },
    { values1, values2 }, { { 1, 1 }, { 1, 1 } }, 0)
  assert_eq(#concatenated, 3)
  assert_true(math.abs(concatenated[2]:totable()[1] + concatenated[2]:totable()[2] - 3) < 1e-6)
  local divided = context:sparse_dense_cwise_div(
    context:constant({ { 0, 0 }, { 1, 1 } }, "int32"),
    context:constant({ 2, 4 }),
    { 2, 2 }, context:constant({ { 2, 2 }, { 2, 2 } }))
  assert_true(math.abs(divided:totable()[1] - 1) < 1e-6)
  context:close()
end)

test("executes eager sparse matmul and slice grad", function()
  local context = tf.eager.Context.new()
  local product = context:sparse_matmul(context:constant({ { 1, 2 } }),
    context:constant({ { 3 }, { 4 } }), { a_is_sparse = true })
  local grad = context:sparse_slice_grad(context:constant({ 5 }),
    context:constant({ { 0, 0 }, { 1, 1 } }, "int32"), { 0, 0 },
    context:constant({ { 0, 0 } }, "int32"))
  assert_true(math.abs(product:totable()[1][1] - 11) < 1e-6)
  assert_eq(table.concat(grad:shape(), ","), "2")
  assert_true(math.abs(grad:totable()[1] - 5) < 1e-6)
  context:close()
end)

test("executes eager dense_bincount and unique_v2", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 0, 1, 1 }, "int32")
  local weights = context:constant({ 1, 1, 1 })
  local bins = context:dense_bincount(values, 3, weights)
  local unique_input = context:constant({ 1, 2, 1 })
  local unique = context:unique_v2(unique_input, 0)
  local counted = context:unique_with_counts_v2(unique_input, 0)
  assert_eq(table.concat(bins:totable(), ","), "1,2,0")
  assert_eq(table.concat(unique[1]:totable(), ","), "1,2")
  assert_eq(table.concat(unique[2]:totable(), ","), "0,1,0")
  assert_eq(table.concat(counted[3]:totable(), ","), "2,1")
  context:close()
end)

test("executes eager fused_batch_norm_grad", function()
  local context = tf.eager.Context.new()
  local image = context:ones({ 1, 2, 2, 1 })
  local vector = context:ones({ 1 })
  local outputs = context:fused_batch_norm_grad(image, image, vector, vector,
    vector)
  assert_eq(#outputs, 5)
  assert_eq(table.concat(outputs[1]:shape(), ","), "1,2,2,1")
  context:close()
end)

test("executes eager histogram_fixed_width", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 0, 1, 2, 3, 4 })
  local histogram = context:histogram_fixed_width(values, { 0, 4 }, 4)
  assert_eq(table.concat(histogram:totable(), ","), "1,1,1,2")
  context:close()
end)

test("executes eager 3D real FFT roundtrip", function()
  local context = tf.eager.Context.new()
  local input = context:ones({ 1, 2, 2, 2 })
  local spectrum = context:rfft3d(input, { 2, 2, 2 })
  local restored = context:irfft3d(spectrum, { 2, 2, 2 })
  assert_eq(spectrum:dtype(), "complex64")
  assert_eq(table.concat(spectrum:shape(), ","), "1,2,2,2")
  assert_true(math.abs(restored:totable()[1][1][1][1] - 1) < 1e-4)
  context:close()
end)

test("executes eager N-D FFT roundtrip", function()
  local context = tf.eager.Context.new()
  local input = context:complex_tensor(context:ones({ 2, 2 }),
    context:zeros({ 2, 2 }))
  local spectrum = context:fftnd(input, { 2, 2 }, { 0, 1 })
  local restored = context:ifftnd(spectrum, { 2, 2 }, { 0, 1 })
  assert_eq(spectrum:dtype(), "complex64")
  assert_true(math.abs(restored:totable()[1][1].real - 1) < 1e-4)
  context:close()
end)

test("executes eager STFT and inverse STFT", function()
  local context = tf.eager.Context.new()
  local signal = context:constant({ { 1, 2, 3, 4 } })
  local spectrum = context:stft(signal, 2, 1, 2)
  local restored = context:inverse_stft(spectrum, 2, 1, 2)
  assert_eq(spectrum:dtype(), "complex64")
  assert_eq(table.concat(spectrum:shape(), ","), "1,3,2")
  assert_eq(table.concat(restored:shape(), ","), "1,4")
  context:close()
end)

test("executes eager static regex ops", function()
  local context = tf.eager.Context.new()
  local input = context:constant({"aaa", "bbb"}, "string")
  local matched = context:static_regex_full_match(input, "a+")
  local replaced = context:static_regex_replace(input, "a+", "x", true)
  assert_true(matched:totable()[1])
  assert_true(not matched:totable()[2])
  assert_eq(replaced:totable()[1], "x")
  assert_eq(replaced:totable()[2], "bbb")
  context:close()
end)

test("executes eager RGB/YIQ/YUV conversions", function()
  local context = tf.eager.Context.new()
  local red = context:constant({ { { { 1, 0, 0 } } } })
  local yiq = context:rgb_to_yiq(red)
  local back = context:yiq_to_rgb(yiq)
  local yuv = context:rgb_to_yuv(red)
  local back_yuv = context:yuv_to_rgb(yuv)
  assert_true(math.abs(yiq:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(back:totable()[1][1][1][1] - 1) < 1e-4)
  assert_true(math.abs(yuv:totable()[1][1][1][1] - 0.299) < 1e-4)
  assert_true(math.abs(back_yuv:totable()[1][1][1][1] - 1) < 1e-4)
  context:close()
end)

test("executes eager RGBA/RGB and image dtype conversion", function()
  local context = tf.eager.Context.new()
  local rgba = context:constant({ { { { 1, 0, 0, 0.5 } } } })
  local rgb = context:rgba_to_rgb(rgba)
  local alpha = context:rgb_to_rgba(rgb)
  local scaled = context:convert_image_dtype(rgb, "uint8")
  local restored = context:convert_image_dtype(scaled, "float32")
  assert_eq(rgb:totable()[1][1][1][1], 1)
  assert_eq(alpha:totable()[1][1][1][4], 1)
  assert_eq(scaled:dtype(), "uint8")
  assert_true(math.abs(restored:totable()[1][1][1][1] - 1) < 1e-4)
  context:close()
end)

test("executes eager sparse add and segment gradients", function()
  local context = tf.eager.Context.new()
  local a_indices = context:constant({ { 0, 0 } }, "int32")
  local b_indices = context:constant({ { 1, 1 } }, "int32")
  local sum_indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int32")
  local add_grad = context:sparse_add_grad(context:constant({ 2, 3 }),
    a_indices, b_indices, sum_indices)
  local fill_grad = context:sparse_fill_empty_rows_grad(
    context:constant({ 0 }, "int32"), context:constant({ 5, 6 }))
  local grad = context:constant({ 10, 20 })
  local indices = context:constant({ 0, 1 }, "int32")
  local segments = context:constant({ 0, 1 }, "int32")
  local sum_grad = context:sparse_segment_sum_grad(grad, indices, segments, 2)
  local mean_grad = context:sparse_segment_mean_grad(grad, indices, segments,
    2)
  local sqrt_grad = context:sparse_segment_sqrt_n_grad(grad, indices, segments,
    2)
  assert_eq(#add_grad, 2)
  assert_true(math.abs(add_grad[1]:totable()[1] - 2) < 1e-6)
  assert_true(math.abs(fill_grad[2]:totable() - 6) < 1e-6)
  assert_true(math.abs(sum_grad:totable()[1] - 10) < 1e-6)
  assert_true(math.abs(mean_grad:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(sqrt_grad:totable()[1] - 10) < 1e-6)
  context:close()
end)

test("executes eager sparse segment gradient V2 pairs", function()
  local context = tf.eager.Context.new()
  local grad = context:constant({ 10, 20 })
  local indices = context:constant({ 0, 1 }, "int32")
  local segments = context:constant({ 0, 1 }, "int32")
  local sum_grad = context:sparse_segment_sum_grad_v2(grad, indices,
    segments, 2)
  local mean_grad = context:sparse_segment_mean_grad_v2(grad, indices,
    segments, 2)
  local sqrt_grad = context:sparse_segment_sqrt_n_grad_v2(grad, indices,
    segments, 2)
  assert_eq(#sum_grad, 2)
  assert_true(math.abs(sum_grad[1]:totable()[1] - 10) < 1e-6)
  assert_true(math.abs(mean_grad[1]:totable()[2] - 20) < 1e-6)
  assert_true(math.abs(sqrt_grad[1]:totable()[1] - 10) < 1e-6)
  context:close()
end)

test("executes eager sparse bincount and count outputs", function()
  local context = tf.eager.Context.new()
  local indices = context:constant({ { 0, 0 }, { 0, 1 }, { 1, 0 } }, "int64")
  local values = context:constant({ 0, 1, 1 }, "int32")
  local shape = context:constant({ 2, 2 }, "int64")
  local weights = context:constant({ 1, 1, 1 })
  local bincount = context:sparse_bincount(indices, values, shape, 2,
    weights)
  local counted = context:sparse_count_sparse_output(indices,
    context:constant({ 1, 2, 2 }, "int32"), shape,
    context:constant({ 1, 1, 1 }, "int64"), { output_type = "int64" })
  assert_eq(bincount:shape()[1], 2)
  assert_eq(#counted, 3)
  assert_eq(counted[3]:totable()[1], 2)
  context:close()
end)

test("executes eager sparse min/max and string split V2", function()
  local context = tf.eager.Context.new()
  local a_indices = context:constant({ { 0, 0 }, { 1, 1 } }, "int64")
  local a_values = context:constant({ 1, 2 })
  local b_indices = context:constant({ { 0, 0 } }, "int64")
  local b_values = context:constant({ 3 })
  local minimum = context:sparse_sparse_minimum(a_indices, a_values, { 2, 2 },
    b_indices, b_values, { 2, 2 })
  local maximum = context:sparse_sparse_maximum(a_indices, a_values, { 2, 2 },
    b_indices, b_values, { 2, 2 })
  local split = context:string_split_v2(context:constant({ "a,b,c" },
    "string"), ",", 1)
  assert_eq(#minimum, 2)
  assert_true(math.abs(minimum[2]:totable()[1] - 1) < 1e-6)
  assert_true(math.abs(maximum[2]:totable()[1] - 3) < 1e-6)
  assert_eq(#split, 3)
  assert_eq(split[2]:totable()[2], "b,c")
  context:close()
end)

test("executes eager dense sparse counts and random index shuffle", function()
  local context = tf.eager.Context.new()
  local values = context:constant({ 1, 2, 2 }, "int32")
  local counted = context:dense_count_sparse_output(values,
    context:constant({ 1, 1, 1 }, "int64"), { output_type = "int64" })
  local index = context:constant(0, "int64")
  local max_index = context:constant(10, "int64")
  local seed = context:constant({ 1, 2, 3 }, "int64")
  local shuffled = context:random_index_shuffle(index, seed, max_index)
  local shuffled_again = context:random_index_shuffle(index, seed, max_index)
  assert_eq(#counted, 3)
  assert_eq(counted[2]:totable()[1], 1)
  local value = shuffled:totable()
  assert_true(value >= 0 and value < 10)
  assert_eq(value, shuffled_again:totable())
  context:close()
end)

test("executes eager bounded random integers", function()
  local context = tf.eager.Context.new()
  local sampled = context:random_uniform_int({ 4 }, 1, 4, "int32", 7)
  local stateless = context:stateless_random_uniform_int({ 4 }, { 1, 2 }, 1,
    4, "int32")
  local stateless_again = context:stateless_random_uniform_int({ 4 }, { 1, 2 },
    1, 4, "int32")
  assert_eq(sampled:dtype(), "int32")
  assert_eq(table.concat(sampled:shape(), ","), "4")
  for index = 1, 4 do
    local value = sampled:totable()[index]
    assert_true(value >= 1 and value < 4)
    assert_eq(stateless:totable()[index], stateless_again:totable()[index])
  end
  context:close()
end)

test("executes eager gamma gradients and stateless multinomial", function()
  local context = tf.eager.Context.new()
  local grad = context:random_gamma_grad(context:constant({ 2, 3 }),
    context:constant({ 1.5, 2.5 }))
  local logits = context:constant({ { 1, 2, 3 } })
  local sampled = context:stateless_multinomial(logits, 3, { 1, 2 })
  local sampled_again = context:stateless_multinomial(logits, 3, { 1, 2 })
  assert_eq(table.concat(grad:shape(), ","), "2")
  assert_true(grad:totable()[1] > 0)
  assert_eq(table.concat(sampled:shape(), ","), "1,3")
  for index = 1, 3 do
    assert_eq(sampled:totable()[1][index],
      sampled_again:totable()[1][index])
  end
  context:close()
end)

test("executes eager stateless random V2 distributions", function()
  local context = tf.eager.Context.new()
  local pair = context:stateless_random_get_key_counter({ 1, 2 })
  local alg = context:stateless_random_get_alg()
  local shape = { 2 }
  local uniform = context:stateless_random_uniform_v2(shape, pair[1], pair[2],
    alg, "float32")
  local normal = context:stateless_random_normal_v2(shape, pair[1], pair[2],
    alg, "float32")
  local truncated = context:stateless_random_truncated_normal_v2(shape,
    pair[1], pair[2], alg, "float32")
  local full_int = context:stateless_random_uniform_full_int_v2(shape,
    pair[1], pair[2], alg, "int32")
  local gamma = context:stateless_random_gamma_v3(shape, pair[1], pair[2], alg,
    context:constant({ 2, 2 }))
  local uniform_again = context:stateless_random_uniform_v2(shape, pair[1],
    pair[2], alg, "float32")
  assert_eq(table.concat(uniform:shape(), ","), "2")
  assert_eq(normal:dtype(), "float32")
  assert_eq(truncated:dtype(), "float32")
  assert_eq(full_int:dtype(), "int32")
  assert_eq(table.concat(gamma:shape(), ","), "2")
  assert_eq(uniform:totable()[1], uniform_again:totable()[1])
  context:close()
end)

test("executes eager strided slice update and padded decode", function()
  local context = tf.eager.Context.new()
  local input = context:constant({ 1, 2, 3, 4 })
  local value = context:constant({ 8, 9 })
  local updated = context:tensor_strided_slice_update(input, { 1 }, { 3 },
    { 1 }, value)
  local bytes = context:constant(string.char(1, 2), "string")
  local decoded = context:decode_padded_raw(bytes, 2, "uint8", true)
  assert_eq(table.concat(updated:totable(), ","), "1,8,9,4")
  assert_eq(decoded:dtype(), "uint8")
  assert_eq(table.concat(decoded:totable(), ","), "1,2")
  context:close()
end)

test("executes eager bicubic and scale-translate gradients", function()
  local context = tf.eager.Context.new()
  local original = context:ones({ 1, 2, 2, 1 })
  local grads = context:ones({ 1, 4, 4, 1 })
  local bicubic = context:resize_bicubic_grad(grads, original)
  local same_grads = context:ones({ 1, 2, 2, 1 })
  local scaled = context:scale_and_translate_grad(same_grads, original,
    { 1, 1 }, { 0, 0 })
  assert_eq(table.concat(bicubic:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(scaled:shape(), ","), "1,2,2,1")
  context:close()
end)

test("executes eager mirror pad and reciprocal gradients", function()
  local context = tf.eager.Context.new()
  local padded = context:ones({ 5 })
  local grad = context:mirror_pad_grad(padded, { { 0, 2 } }, "REFLECT")
  local y = context:constant({ 2 })
  local dy = context:ones({ 1 })
  local inv_grad = context:inv_grad(y, dy)
  assert_eq(table.concat(grad:shape(), ","), "3")
  assert_eq(table.concat(grad:totable(), ","), "2,2,1")
  assert_true(math.abs(inv_grad:totable()[1] - (-4)) < 1e-5)
  context:close()
end)

test("executes eager conjugate transpose, bitcount, list diff, special ops", function()
  local context = tf.eager.Context.new()
  local complex_input = context:complex_tensor(context:constant({ { 1 } }),
    context:constant({ { 2 } }))
  local transposed = context:conjugate_transpose(complex_input, { 1, 0 })
  local bits = context:population_count(context:constant({ 7 }, "int32"))
  local diff = context:list_diff(context:constant({ 1, 2, 3 }, "int32"),
    context:constant({ 2 }, "int32"))
  local igamma = context:igamma_grad_a(context:constant({ 2 }),
    context:constant({ 1 }))
  local dawsn = context:dawsn(context:constant({ 0 }))
  assert_true(math.abs(transposed:totable()[1][1].imag + 2) < 1e-5)
  assert_eq(bits:dtype(), "uint8")
  assert_eq(bits:totable()[1], 3)
  assert_eq(table.concat(diff[1]:totable(), ","), "1,3")
  assert_eq(table.concat(diff[2]:totable(), ","), "0,2")
  assert_eq(table.concat(igamma:shape(), ","), "1")
  assert_true(math.abs(dawsn:totable()[1]) < 1e-6)
  context:close()
end)

test("executes eager partition, stitch, concat, and fingerprint", function()
  local context = tf.eager.Context.new()
  local data = context:constant({ 1, 2, 3 }, "int32")
  local partitions = context:constant({ 0, 1, 0 }, "int32")
  local split = context:dynamic_partition(data, partitions, 2)
  local stitch = context:dynamic_stitch({
    context:constant({ 0, 1 }, "int32"), context:constant({ 2 }, "int32"),
  }, {
    context:constant({ 1, 2 }, "int32"), context:constant({ 3 }, "int32"),
  })
  local concat = context:parallel_concat({
    context:constant({ 1, 2 }, "int32"),
    context:constant({ 3, 4 }, "int32"),
  }, { 4 })
  local printed = context:fingerprint(context:constant({ 1, 2 }, "int32"))
  assert_eq(table.concat(split[1]:totable(), ","), "1,3")
  assert_eq(table.concat(split[2]:totable(), ","), "2")
  assert_eq(table.concat(stitch:totable(), ","), "1,2,3")
  assert_eq(table.concat(concat:totable(), ","), "1,2,3,4")
  assert_eq(printed:dtype(), "uint8")
  context:close()
end)

test("executes eager special unary functions and LRN gradients", function()
  local context = tf.eager.Context.new()
  local one = context:constant({ 1 })
  local zero = context:constant({ 0 })
  local expint = context:expint(one)
  local fcos = context:fresnel_cos(zero)
  local fsin = context:fresnel_sin(zero)
  local spence = context:spence(one)
  local image = context:ones({ 1, 2, 2, 2 })
  local lrn_grad = context:lrn_grad(image, image, image)
  assert_true(expint:totable()[1] == expint:totable()[1])
  assert_true(math.abs(fcos:totable()[1]) < 1e-5)
  assert_true(math.abs(fsin:totable()[1]) < 1e-5)
  assert_true(spence:totable()[1] == spence:totable()[1])
  assert_eq(table.concat(lrn_grad:shape(), ","), "1,2,2,2")
  context:close()
end)

test("executes eager quantize-dequantize V4 and gradients", function()
  local context = tf.eager.Context.new()
  local input = context:constant({ 0.5, -0.5 })
  local minimum = context:constant(-1)
  local maximum = context:constant(1)
  local quantized = context:quantize_and_dequantize_v4(input, minimum,
    maximum, { range_given = true })
  local grad = context:quantize_and_dequantize_v4_grad(context:ones({ 2 }),
    input, minimum, maximum)
  assert_true(math.abs(quantized:totable()[1] - 0.5) < 0.02)
  assert_eq(#grad, 3)
  assert_eq(table.concat(grad[1]:shape(), ","), "2")
  context:close()
end)

test("executes eager QDQ V3 and fake-quant gradients", function()
  local context = tf.eager.Context.new()
  local input = context:constant({ 0.5, -0.5 })
  local minimum = context:constant(-1)
  local maximum = context:constant(1)
  local quantized = context:quantize_and_dequantize_v3(input, minimum,
    maximum, 8, { range_given = true })
  local gradients = context:ones({ 2 })
  local args_grad = context:fake_quant_with_min_max_args_gradient(gradients,
    input, { min = -1, max = 1 })
  local vars_grad = context:fake_quant_with_min_max_vars_gradient(gradients,
    input, minimum, maximum)
  local per_channel = context:fake_quant_with_min_max_vars_per_channel_gradient(
    gradients, input, context:constant({ -1, -1 }),
    context:constant({ 1, 1 }))
  assert_true(math.abs(quantized:totable()[1] - 0.5) < 0.02)
  assert_eq(table.concat(args_grad:shape(), ","), "2")
  assert_eq(#vars_grad, 3)
  assert_eq(#per_channel, 3)
  context:close()
end)

test("executes eager decode compressed and JSON example", function()
  local context = tf.eager.Context.new()
  local decoded = context:decode_compressed(context:constant("abc",
    "string"), "")
  local binary = context:decode_json_example(context:constant(
    '{"features":{"feature":{"a":{"float_list":{"value":[1.0]}}}}}', "string"))
  assert_eq(decoded:totable(), "abc")
  assert_eq(binary:dtype(), "string")
  assert_true(#binary:totable() > 0)
  context:close()
end)

test("executes eager data format, norm, tile grad, numerics V2", function()
  local context = tf.eager.Context.new()
  local mapped = context:data_format_dim_map(
    context:constant({ 0, 1, 2, 3 }, "int32"), "NHWC", "NCHW")
  local permuted = context:data_format_vec_permute(
    context:constant({ 1, 2, 3, 4 }, "int32"), "NHWC", "NCHW")
  local norm = context:euclidean_norm(context:constant({ { 3, 4 } }), { 1 })
  local tile_grad = context:tile_grad(context:ones({ 4 }), { 2 })
  local checked = context:check_numerics_v2(context:constant({ 1 }), "ok")
  assert_eq(table.concat(mapped:totable(), ","), "0,2,3,1")
  assert_eq(table.concat(permuted:totable(), ","), "1,4,2,3")
  assert_true(math.abs(norm:totable()[1] - 5) < 1e-6)
  assert_eq(table.concat(tile_grad:totable(), ","), "2,2")
  assert_true(math.abs(checked:totable()[1] - 1) < 1e-6)
  context:close()
end)

test("executes eager accumulate_n_v2 and MFCC", function()
  local context = tf.eager.Context.new()
  local sum = context:accumulate_n_v2({
    context:constant({ 1, 2 }), context:constant({ 3, 4 }),
  }, { 2 })
  local spectrogram = context:ones({ 1, 1, 16 })
  local coeffs = context:mfcc(spectrogram, 16000,
    { filterbank_channel_count = 4, dct_coefficient_count = 2 })
  assert_eq(table.concat(sum:totable(), ","), "4,6")
  assert_eq(coeffs:dtype(), "float32")
  assert_eq(table.concat(coeffs:shape(), ","), "1,1,2")
  context:close()
end)

test("executes eager quantize-dequantize V2", function()
  local context = tf.eager.Context.new()
  local input = context:constant({ 0.5, -0.5 })
  local quantized = context:quantize_and_dequantize_v2(input,
    context:constant(-1), context:constant(1), { range_given = true })
  assert_true(math.abs(quantized:totable()[1] - 0.5) < 0.02)
  context:close()
end)

test("executes eager dilation2d and gradients", function()
  local context = tf.eager.Context.new()
  local input = context:ones({ 1, 2, 2, 1 })
  local filter = context:ones({ 2, 2, 1 })
  local output = context:dilation2d(input, filter, { 1, 1, 1, 1 },
    { 1, 1, 1, 1 }, "VALID")
  local grad_input = context:dilation2d_backprop_input(input, filter, output,
    { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "VALID")
  local grad_filter = context:dilation2d_backprop_filter(input, filter,
    output, { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, "VALID")
  assert_eq(table.concat(output:shape(), ","), "1,1,1,1")
  assert_eq(table.concat(grad_input:shape(), ","), "1,2,2,1")
  assert_eq(table.concat(grad_filter:shape(), ","), "2,2,1")
  context:close()
end)
