# tensorflow-lua 2.9.0

Native LuaJIT bindings for the TensorFlow C API.

## Highlights

- **Graph introspection.** `Graph:attribute` now decodes scalar tensor
  attributes into `Graph:attributes`; `Graph:node_def`/`Graph:op_def` export
  the serialized NodeDef and OpDef bytes; `Graph:version_def`,
  `Graph:attribute_proto`, `Graph:debug_string`, `Graph:version_info`,
  `Graph:function_count`/`function_names`/`function_def`, and
  `tf.registered_ops` expose graph metadata that previously required C.
- **Seven more optimizers.** `tf.train.amsgrad`, `nadam`, `radam`, `lion`,
  `yogi`, `lamb`, and `lookahead` join the trainer, plus
  `tf.train.exponential_moving_average`,
  `tf.train.gradient_accumulation`, and `tf.train.apply_gradients` for
  precomputed or accumulated gradients. `tf.train.sgd` and `tf.train.optimizer`
  build optimizer objects from option tables and names.
- **Optimizer options.** `weight_decay` reaches `gradient_descent`, `lion`,
  and `yogi`; `rmsprop` gains `centered`; `tf.matmul` accepts
  `transpose_a`/`transpose_b`.
- **Tensor and array ops.** Graph and eager forms of `norm`,
  `matrix_diag`/`matrix_diag_part`, `top_k`/`in_top_k`,
  `space_to_batch_nd`, `boolean_mask`, `depth_to_space`/`space_to_depth`,
  `invert_permutation`, `gather_nd`, `scatter_nd`, and the
  `tensor_scatter_nd_update`/`_sub`/`_min`/`_max` family; `tf.gather` and
  `Context:gather` accept `batch_dims`.
- **Activations and losses.** `tf.nn.softsign` and `tf.nn.selu` extend the
  activation surface. The loss module gains `log_loss`, `poisson`,
  `kullback_leibler_divergence`, `squared_hinge`, `cosine_distance`,
  `mean_pairwise_squared_error`, `logcosh`, `sigmoid_focal_cross_entropy`,
  `contrastive_loss`, and `sparse_categorical_hinge`.
- **Checkpoint validation.** `tf.checkpoint_metadata` reports dtype, shape,
  and byte size per variable; `tf.load_checkpoint` validates portable
  checkpoint tensor shapes; `Saver:metadata`, `has`, `entry`, `variable`, and
  `size` expose the saved-variable table, and duplicate or missing Saver
  variables raise Lua errors.
- **GraphDef import options.** `default_device`, `uniquify_names`,
  `uniquify_prefix`, and the related prefix options control how imported
  graphs are renamed and placed.

## Surface

The 1.0 API policy still applies; 2.9 is a minor release with additions only.
The binding includes 2-D/3-D convolution/pooling/upsampling,
attention/transformer layers, unrolled LSTM/GRU, tensor datasets, functional
and Sequential models, native LR schedules, and portable deployment bundles.

## Verification

- 417 dependency-free tests;
- full suite run against the checkout's libtensorflow 2.18.0;
- `./scripts/lint.sh` reports 0 errors;
- `./scripts/package.sh tensorflow-lua-2.9.0-1.rockspec` installs the versioned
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
luarocks --lua-version=5.1 make tensorflow-lua-2.9.0-1.rockspec
```
