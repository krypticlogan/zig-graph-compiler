# Zig Graph Compiler

ZGC is an ahead-of-time tensor graph compiler written in Zig. Frontends produce
semantic ZGIR; the compiler validates and optimizes it, selects kernels and
layouts, and plans storage. Zig specializes the selected executable ZGIR into
a Zig module, shared library, static library, executable, or WebAssembly module.

Generated runtimes execute a fixed program with reusable storage. They do not
interpret graphs or allocate during execution. Shapes and layouts are fixed for
each artifact; input values can change between runs.

ZGC and its CLI are version **0.2.0** and require **Zig 0.17.1**.
See the [changelog](CHANGELOG.md) for changes since the last release.

## Examples

- [Conway's Game of Life](examples/conways-game-of-life/README.md)
- [MNIST digit classifier](examples/mnist-digit-classifier/README.md)
- [Fluid dynamics](examples/fluid-dynamics/README.md)

Run the fluid or Conway application with `zig build run -Doptimize=ReleaseFast`
from its directory. The MNIST application uses `zig build demo`.

### Conway's Game of Life

https://github.com/user-attachments/assets/4764d198-9650-4db1-b541-27d46fec85e2

### MNIST digit classifier

https://github.com/user-attachments/assets/1c3cbe07-377e-42a5-aab2-9fd6ec340f38

## Build a Zig application

Add the package:

```sh
zig fetch --save git+https://github.com/krypticlogan/zgc
```

In `build.zig`, construct the graph with ordinary build-time code and pass its
completed semantic ZGIR to `addGraph`. Larger graphs can live in imported Zig
files.

```zig
const std = @import("std");
const zgc = @import("zgc");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const dependency = b.dependency("zgc", .{
        .target = target,
        .optimize = optimize,
    });

    var builder = zgc.Builder.init(b.allocator);
    const Sources = enum(usize) { input, weights };
    const sources = builder.sources(Sources);
    const input = sources.input(.input, .f32, &.{ 4, 8 });
    const weights = sources.parameter(.weights, .f32, &.{ 8, 16 });
    builder.output(builder.relu(builder.matmul(input, weights)));

    const graph = zgc.addGraph(b, dependency, .{
        .name = "model",
        .semantic = builder.finish(),
        .target = target,
        .optimize = optimize,
    });
    const app = b.addExecutable(.{
        .name = "app",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "model", .module = graph.module }},
        }),
    });
    b.installArtifact(app);
}
```

The builder uses allocator-backed collections. Graph sizes, shapes, axes, and
operation attributes can be computed while the build runner executes. Its
allocator must outlive the completed document. Source enum types and the dtype
argument of typed scalar constructors remain Zig type parameters.

`addGraph` writes semantic ZGIR, invokes the compiler on the build host, and
provides a module specialized for the application's target. Zig's build cache
tracks the semantic contents, compiler, options, and outputs.

In `src/main.zig`, use the generated executable:

```zig
const std = @import("std");
const Executable = @import("model").Executable;

pub fn main() !void {
    const runtime = try std.heap.page_allocator.create(Executable.Runtime);
    defer std.heap.page_allocator.destroy(runtime);
    runtime.* = .init();

    const input: [4 * 8]f32 = @splat(1);
    const weights: [8 * 16]f32 = @splat(0.25);
    try runtime.copyInput(.input, &input);
    try runtime.copySource(.weights, &weights);
    runtime.run();
    std.debug.print("{any}\n", .{runtime.outputView(0).storage});
}
```

Runtime storage is inline in `Executable.Runtime`. Small instances can live on
the stack; allocate large instances in caller-owned heap or static storage.

Graph functions may live in existing model files. A function such as
`pub fn define(builder: anytype) void` can be called from `build.zig` and by the
CLI's Zig frontend. `zgc.frontend` exposes the frontend API to typed build helpers.

## Compiler commands

Build the CLI and add `zig-out/bin` to `PATH`:

```sh
zig build -Doptimize=ReleaseFast
zgc --version
zgc compile model.zgir --artifact shared -o model.dylib --time
```

Use `.so` on Linux and `.dll` on Windows. The pipeline stages are available
separately:

```sh
zgc extract model.zig -o model.semantic.zgir
zgc optimize model.semantic.zgir -o model.executable.zgir.zig
zgc emit model.executable.zgir.zig --artifact shared -o model.dylib
```

A Zig input exports `pub fn define(builder: *zgc.Builder) void`, or an equivalent
generic function. Extraction compiles and executes that frontend. When the build
runner constructs the document directly, `addGraph` starts with the completed
semantic ZGIR. Python and textual `.zgir` inputs also enter the common semantic
validation, analysis, and optimization pipeline.

`optimize` runs graph analysis, search, scheduling, liveness, and memory planning
inside the compiler process. `emit` consumes one selected executable ZGIR;
backend specialization does not repeat graph optimization.

`--time` separates extraction, optimization, emission, and total elapsed time.
See [compiler commands](docs/compiler.md) for artifact targets, search controls,
and build options.

## Selection and storage

Choose the selection objective with `.selection_target` in `addGraph`, or
`--selection-target balanced|fast|memory|small` in the CLI. Candidate-count
limits make selection reproducible; `--search-time` bounds optional search.
`.frontier_index` or `--frontier-index` explicitly selects a retained candidate.

Sources use owned storage by default. After declaring sources and before
`finish()`, configure bound inputs or embedded parameters:

```zig
builder.configureSources(Sources, &.{
    .{ .source = .input, .binding = zgc.memory.Source.bound },
    .{ .source = .weights, .binding = zgc.memory.Source.embed(weights_bytes) },
});
```

Use `Runtime.bindInput` for bound inputs and `copyInput` / `copySource` for owned
sources. Copied data uses logical row-major order. Bound data uses the physical
layout reported by `Runtime.sourceLayout` and must remain valid during execution.
Embedded parameter bytes are copied into the semantic document and included as
read-only artifact data.

Set `.bind_outputs = true` in `addGraph`, or use `--bind-outputs`, to write
outputs to caller-owned buffers. Bind every output before `run()`; query
`Runtime.outputLayout` for its physical layout.

## Operations and extensions

Supported dtypes are `f32`, `f16`, `i8`, `i32`, `u8`, and `bool`.
Operations include scalar and filled tensors, broadcast arithmetic and
predicates, matmul, reductions, softmax, concatenation, copies, padding,
shifts, overlapping windows, and structural views.

`builder.expr(value)` provides fluent operations. Custom expression functions
accept `zgc.Expr` and can be called through `expression.apply(function, args)`.
`zgc.ext.nn.Dense` and `Sequential` construct neural-network layers;
`zgc.ext.img` supplies image input conventions.

See [operation semantics](docs/operations.md) and
[design constraints](docs/design-constraints.md) for shape and storage contracts.

## C, Python, and JavaScript/TypeScript

Artifacts expose C ABI version 2. Applications can load them independently of
the graph frontend or compiler.

```sh
pip install zgc-compiler
# For loading saved artifacts only:
pip install zgc-runtime
```

The Python compiler constructs semantic graphs and invokes `zgc`; the Python
runtime loads compatible shared libraries. The JS/TS runtime loads WebAssembly
artifacts. See [artifact and binding usage](docs/executables.md) and the
[JS/TS runtime](bindings/js/README.md).

## Tests and benchmarks

```sh
zig build test -Doptimize=ReleaseSafe
zig build check -Doptimize=ReleaseSafe
npm ci --prefix bindings/js
zig build test-bindings -Doptimize=ReleaseSafe
```

The compiler parity tests retain a private static reference implementation.
Applications and benchmarks compile semantic ZGIR through the compiler.

### Benchmark results for 2026-12-06

- **Target** · Native x86_64 macOS, `skylake` CPU model, `ReleaseFast`.
- **Environment** · Intel Core i5-8279U at 2.40 GHz, 8 GiB RAM, macOS 15.7.4
  (24G517), Zig 0.17.1.
- **Run settings** · Balanced selection, 30 samples per implementation,
  2-second warmup, and a 250 ms sample calibration target.

Mean execution latency in microseconds per invocation. Ratios above 1× favor
ZGC. Each dense invocation runs a batch of 32 inferences.

| Workload                  | ZGC (µs) | Direct Zig (µs) | Direct / ZGC |
| ------------------------- | -------: | --------------: | -----------: |
| Contraction 64×64×64      |   23.623 |         122.961 |       5.205× |
| Reduction 256×256         |   19.827 |         136.567 |       6.888× |
| Fusion 256×256            |   10.990 |          66.739 |       6.073× |
| Dense 128–64–10, batch 32 |   29.161 |         133.180 |       4.567× |
| LBM D2Q9 180×320          | 1639.964 |        1360.158 |       0.829× |
| Conway 120×88             |   53.106 |          32.838 |       0.618× |

The contraction baseline uses a handwritten Zig loop. Tuned GEMM kernels are
outside the scope of this comparison.

This snapshot used a ZGC 0.2.0 working tree based on `3f8855e`. [Full benchmark report](benchmarks/results-2026-12-06.md)
· [Raw results](benchmarks/results-2026-12-06.json)

Use the [benchmark commands](benchmarks/README.md) to run the current suite.

## Documentation

- [Compiler commands and build integration](docs/compiler.md)
- [Architecture](docs/architecture.md)
- [Semantic ZGIR syntax](docs/zgir.md)
- [Artifacts and bindings](docs/executables.md)
- [Executable inspection](docs/inspection.md)
- [Compilation timings](docs/compile-diagnostics.md)
- [Development state](docs/development-state.md)

ZGC is under active development, and public APIs may change before 1.0.
