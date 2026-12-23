# Changelog

## 0.3.0 (unreleased)

Changes since `v0.2.0`.

### Zig graph construction

- `zgc.addGraph` now accepts a graph file through `.source` and additional module dependencies through `.imports`. The graph runs on the build host and produces semantic ZGIR for the target compiler. Existing callers can still pass a completed document through `.semantic`.
- All four example graphs now import `zgc` directly and expose `pub fn define(builder: *zgc.Builder) void`. This replaces the generic `Graph(comptime zgc: type)` wrapper and enables ZLS completions for the library, builder, and expressions in graph files.
- ZLS may still show no completions for `zgc.` in `build.zig` itself.

## 0.2.0

Changes since `v0.1.0`.

### Compiler and graph construction

- Graph analysis, optimization, search, scheduling, liveness, and memory planning
  run in the compiler executable. Zig specializes the selected program into the
  requested artifact without repeating optimization.
- Semantic ZGIR is the common frontend contract, with textual and JSON encodings.
  Executable ZGIR records selected kernels, layouts, bindings, lifetimes, and
  storage as reusable Zig constants.
- Allocator-backed `Builder` supports graph construction with ordinary runtime
  dimensions and attributes. Compiler workspace sizes derive from completed
  frontend graphs, optimized graphs, and executable programs.
- `addGraph` integrates compilation into Zig builds, exposes semantic and
  executable ZGIR outputs, and tracks graph contents and options through the build
  cache. Examples and benchmarks use this flow.
- Search accepts candidate-count limits and optional time budgets. Shared
  analysis, compact candidate representations, and reuse of completed schedules
  and memory plans reduce repeated work.
- Coordinate analysis improves shift and concatenation planning. Structural
  equality fixes allocation-dependent layout deduplication and candidate selection.

### Artifacts and bindings

- Added static-library artifacts and first-class `wasm32-freestanding` output,
  including exported linear-memory allocation helpers.
- Added JavaScript/TypeScript WebAssembly bindings with named typed-array inputs,
  tensor metadata, copied outputs, and runtime lifecycle management.
- Added a Zig runtime adapter for statically linked artifacts.
- Added caller-owned output buffers, output-binding metadata, and binding checks
  across generated runtimes, the C ABI, and Python. Bound buffers can be swapped
  between executions.
- Added `i32` and `u8` tensors across the compiler, artifact ABI, and bindings.
- Python compilation delegates to the compiler CLI, preserves graph artifact
  caching, and exposes search controls and compiler version reporting.
- Inspectable artifacts expose selected-program and memory-plan metadata through
  an optional ABI export. Generated artifacts retain no semantic graphs or search
  frontier.

### Commands, examples, and documentation

- Added `extract`, `optimize`, and `emit` commands for separate compilation stages,
  plus `--version` reporting for the CLI and version constants in the Zig API.
- Compilation timing separates extraction, optimization, emission, and total time.
  `zgc time` measures artifact execution with configurable warmup, sampling, and
  JSON output.
- Improved Windows shared-library loading, Linux linking, and platform-specific
  artifact filenames.
- Added an experimental free-surface fluid viewer available with
  `zig build experimental` in the fluid-dynamics example.
- Added a pre-refactor [benchmark snapshot](benchmarks/results-2026-12-06.md). Benchmark
  records use schema 3, retaining raw samples and selected-program structure.
- Updated README examples, compiler and inspection guides, example build steps,
  generated API documentation, and CI coverage for C, Python, and JS/TS bindings.

### Compatibility

- Requires Zig **0.17.1**. ZGC, the CLI, and `zgc-compiler` report **0.2.0**.
- Reductions over `where` include every selected branch value, including literal
  zero fills. Graphs that relied on implicit exclusion can use the
  [conditional reduction recipes](docs/operations.md#selection-and-conditional-reductions).
- The C artifact ABI is **2**, replacing ABI 1. Rebuild artifacts for ABI 2 hosts.
  Upgrade the Python runtime to **0.2.0** for ABI 2 artifacts.
  The Python compiler requires `zgc-runtime>=0.2.0`.
- Public `DefinitionBuilder`, `definition.executable*`, and
  `compile.executableFromZgir*` entry points are removed. Use `Builder` and
  `addGraph`, or compile semantic ZGIR through the CLI. Zig frontend files export
  `define(builder)`.
- CLI `--inspectable` is removed; use the `zgc_inspectable_executable_abi` build
  module for inspection exports. Inspectable artifacts describe the selected
  executable; semantic graph and search-frontier inspection are unavailable.

### 0.3.0 Roadmap

- Better lowering and optimization opportunities
- Faster compilation times
- Cache management and incremental optimization
- Target-aware optimizer
- Aim to synthesize kernels rather than write them by encoding optimization decisions in the compiler
- Restructure executable IR as syntax
- Kernel-level IR
- Separation of optimization and execution decisions