# Development state

ZGC is functional but pre-release. Graph compilation,
runtime execution, tests, examples, and executable timing are working
on Zig 0.17.1. The API should still be expected to change.

## Implementation roadmap

1. Add dtype conversion and settle the tensor-index dtype.
2. Build argmin/argmax and runtime-indexed gather operations.
3. Generalize matmul to broadcastable batch dimensions with compile-time
   traversal plans.
4. Build convolution, pooling, and specialized stencil lowering over static
   padding and window geometry.
5. Expand algebraic simplification, add common-subexpression elimination, and
   generalize store/epilogue sinking beyond remap regions.
6. Introduce explicitly bounded runtime extents where they preserve static
   kernel specialization and memory planning.

## Implemented

### Definition and compilation

- `Builder` constructs semantic ZGIR using caller-owned arena storage at runtime.
- Zig build scripts pass completed semantic documents to `addGraph`; applications
  import the generated executable module.
- Graphs are defined once and compiled with `zgc compile`.
- `extract`, `optimize`, and `emit` expose semantic ZGIR, executable ZGIR, and artifact generation separately.
- Search accepts time budgets and deterministic candidate-count limits.
- Compiler workspaces derive their sizes from complete semantic graphs and
  executable programs. Graph collections grow as records are constructed.
- Raw graph construction preserves definition tensor IDs, source indices,
  operation order, outputs, shapes, and dtypes.
- Semantic optimization compacts and renumbers the live graph while retaining
  raw-to-optimized provenance. It eliminates dead nodes, normalizes structural
  chains and concatenations, and folds scalar expressions and safe identities.
- Semantic validation and dependency analysis feed separate fusion, layout,
  and remap analyses under `compiler/analysis/`. Those analyses emit candidate
  regions rather than rewriting one canonical executable.
- Executable search incrementally combines non-conflicting regions, rejects
  node and layout ownership collisions locally, and retains bounded partial
  representations before lowering. It realizes kernel plans, generates
  semantic, memory-pressure, and critical-path schedules, and keeps the generic
  reference candidate. Exact lifetime and memory planning precede structured
  costing and Pareto pruning.
- Generated execution explicitly inlines compile-time node/plan dispatch and
  hot per-element evaluation boundaries. Model entry points, view construction,
  and substantial kernels are not force-inlined solely for specialization.
- Executable programs use multi-output invocation records. Compatible sibling
  reductions share one invocation and write independent results.
- Compatible shift and concatenation regions lower to optional segmented map
  programs that store leaf views directly into their final destination.
- Segmented maps can compose a compatible pointwise producer into their source
  access, removing the producer store, owned intermediate, and alias-only view
  invocations.
- Executable ZGIR records the selected program, source and output metadata,
  layouts, bindings, and storage decisions. Semantic analysis supplies use
  counts, output markers, consumer edges, and topological ranks.
- Lifetime analysis consolidates alias uses onto storage roots and provides
  half-open intervals to memory planning.
- Invalid ranks, shapes, axes, dtypes, input counts, and broadcasting are checked
  during frontend construction and compiler validation.

### Tensors and layouts

- Static-geometry mutable/read-only views for generated models and
  runtime-geometry views for explicit low-level use.
- Rank-zero and higher-rank shapes, with compiler workspace sizes inferred from
  complete graphs.
- Contiguous layouts, offsets, arbitrary strides, negative strides, transpose
  aliases, axis slices, and broadcast views.
- `f32`, `f16`, `i8`, `i32`, `u8`, and `bool` dtypes. Numeric dtypes provide scalar/vector
  mappings and accumulation helpers; booleans remain strict predicates.

### Operations

| Operation             | Support                                                                                                                                                                    |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Scalar/full           | Source-free rank-zero literals and zero-stride filled-tensor aliases                                                                                                       |
| ReLU                  | SIMD over matching dense layouts and generic strided traversal; float and signed integer                                                                                   |
| Exp                   | Floating-point tensors; SIMD over matching dense layouts and strided traversal                                                                                             |
| Unary math            | Floating-point negation, absolute value, square root, logarithm, and reciprocal                                                                                            |
| Add/sub/mul/div       | Matching numeric dtypes and trailing-axis broadcasting; div is floating-point                                                                                              |
| Minimum/maximum/clamp | Elementwise numeric bounds with trailing-axis broadcasting                                                                                                                 |
| Comparisons           | Broadcast equality and ordered comparisons producing boolean tensors                                                                                                       |
| Boolean/selection     | Strict logical operations and broadcast `where` selection                                                                                                                  |
| Copy/contiguous       | Fresh storage with lowering-selected or logical row-major layout                                                                                                           |
| Pad/shift/windows     | Materialized constant padding, shifts with wrap/edge/reflect/constant boundaries, and zero-copy overlapping trailing-axis windows                                          |
| Matmul                | Rank-2 tensors with contiguous and strided inputs/outputs; packed right-hand parameters and compiler-selected SIMD traversal                              |
| Sum/mean/min/max      | Compile-time single- or multi-axis reduction, optional retained dimensions, SIMD contiguous-axis traversal with scalar tails, and strided fallback; mean is floating-point |
| Softmax               | Stable single-axis floating-point implementation, including strided axes                                                                                                   |
| Concat                | Matching-rank and matching-dtype inputs materialized along one fixed axis; compatible trees may lower to one remap                                                  |
| Structural views      | Transpose, permutation, reshape, flatten, squeeze, unsqueeze, slicing, and explicit broadcasting aliases with no runtime kernels                                           |

### Domain abstractions

- `zgc.ext.nn.Dense` declares weights and bias sources and expands to matmul, add,
  and an optional core activation.
- `zgc.ext.nn.Sequential` composes graph-layer definitions in order.
- Dense layers accept `[input, output]` or `[output, input]` parameter storage.
- `zgc.ext.img.Dimensions` and `zgc.ext.img.input` provide channel-first and
  channel-last rank-4 input conventions.

### Model and storage

- One inline, aligned memory allocation per model instance with lifetime-based
  intermediate-region reuse.
- A fixed memory plan, selected by the compiler and shared by runtime instances.
- Typed logical source/input packing, borrowed runtime inputs, logical or
  prepacked embedded read-only parameters/constants, all-or-none borrowed
  runtime outputs, sequential graph
  execution, and typed output views.
- Views alias their root tensor's storage without adding another allocation.
- Writer-based size, executable, tree, memory-plan, and bounded model-memory
  inspection through the inspection CLI and inspectable executable artifacts.

### Tooling

- Unit and end-to-end tests through `zig build test`.
- Compile-only check through `zig build check`.
- Reference graph workloads and executable timing through `zgc time`.
- Reusable model-specific inspection CLI and generated-model runner modules.
- Standalone example packages with interactive applications and model artifact
  tooling.

## Important limitations

- Shapes and extents are fixed per artifact; variable extents during generated
  model execution are not implemented. Frontend construction itself accepts
  runtime dimensions.
- Runtime-bound inputs currently report a missing binding when their view is
  first resolved during execution rather than through a separate run preflight.
- Layout selection is limited to packed matmul right-hand parameters, the
  matmul batch heuristic, and compatible result propagation. Fusion forms
  single-consumer pointwise maps, producer-to-reduction regions, and compatible
  sibling reductions. Search composes compatible regions into canonical,
  partially optimized, and maximally compatible representations before
  scheduling and costing them. Scalar
  folding and conservative identities are implemented; general
  common-subexpression elimination, explicit layout-conversion insertion, and
  contraction implementation enumeration are not. Remap composition currently
  targets shifts and concatenation trees. Pointwise source composition requires
  a canonical contiguous producer domain. Its segmented kernel vectorizes
  compatible contiguous inner runs; general strided expression segments use
  the scalar fallback. Candidate-count budgets provide deterministic selection;
  wall-clock budgets can select different valid programs between runs.
- Softmax and reductions traverse propagated layouts correctly, but do not yet
  have a dedicated batch-oriented lowering and kernel strategy for every axis.
- Matmul is a direct specialized kernel, not a tuned BLAS replacement.
- No training, automatic differentiation, dynamic control flow, or device/GPU
  backend exists.
- External parameter packs and memory-mapped parameter bindings are not yet
  implemented; parameters can currently be owned or embedded in the artifact.
- Public naming and module boundaries remain subject to change before a stable
  release.

## Test coverage

The test suite exercises:

- runtime frontend construction, source binding, and graph size inference;
- source indexing, graph materialization, and multiple ranks/outputs;
- shape, dtype, axis, rank, and broadcasting validation;
- aligned memory planning and source loading;
- reference/optimized schedule generation, structured cost comparison, and
  Pareto-frontier retention;
- semantic graph compaction, provenance, dead-node removal, structural
  canonicalization, scalar folding, and remap selection;
- model execution and typed output access;
- contiguous, offset, broadcast, transposed, and negative-stride views;
- unary math, arithmetic, comparisons, boolean logic, selection, matmul,
  reductions, softmax, padding, and overlapping-window behavior;
- transpose, permutation, reshape, flatten, squeeze, unsqueeze, and slicing alias behavior;
- SIMD tails and strided fallbacks;
- end-to-end execution across graph-produced aliasing views.
