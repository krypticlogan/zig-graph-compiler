# Compiler commands

`zgc --version` (also `zgc version` or `zgc -V`) reports `zgc 0.2.0`.
The Zig API exposes `zgc.version` and `zgc.version_string`.

Compile a graph into a shared library, static library, executable, or WebAssembly
module:

```sh
zig build -Doptimize=ReleaseFast
zig-out/bin/zgc compile model.zig --artifact shared -o model.dylib
zig-out/bin/zgc compile model.zgir --target wasm32-freestanding -o model.wasm
```

Use `.so` for shared libraries on Linux and `.dll` on Windows.

Zig input modules export `pub fn define(builder: *zgc.Builder) void`. The function
adds operations, sources, and outputs, and uses `configureSources` to select bound
inputs or embedded parameters. Graph construction runs when the function is called.
Textual `.zgir` files carry the same tensor operations, sources, and outputs.

## Separate compilation stages

```sh
zgc extract model.zig -o model.semantic.zgir
zgc optimize model.semantic.zgir -o model.executable.zgir.zig
zgc emit model.executable.zgir.zig --artifact shared -o model.dylib
```

Semantic ZGIR describes tensor operations. Executable ZGIR contains the selected
kernels, layouts, invocation order, bindings, and storage offsets. `extract`
writes a semantic data document; executable ZGIR is saved as Zig constants.
`emit` uses the selected executable ZGIR
without repeating optimization.

`--target` and `--cpu` select the artifact target during `compile` or `emit`.
`--bind-outputs` requires caller-provided output storage.

## Search controls

```sh
zgc optimize model.zgir --search-time 100ms -o model.executable.zgir.zig
zgc compile model.zgir --max-executables 32 --max-composition-attempts 256 -o model.dylib
```

`--search-time` accepts durations in `ns`, `us`, `ms`, or `s`, including fractions.
When the budget expires, the compiler emits a valid selected program. Mandatory
validation and preparation, initial program construction, and artifact code
generation are outside the optional search budget. Candidate-count limits are
useful when repeatable selection matters.

`--selection-target` accepts `balanced`, `fast`, `memory`, or `small`.
`--frontier-index` selects a retained candidate explicitly; `addGraph` exposes
this as `.frontier_index`.
`--time` reports extraction, optimization, emission, and total elapsed time on
stderr. Only stages performed by the command are listed; the artifact path stays
on stdout. Extraction includes compiling and running the Zig graph exporter.
Optimization includes loading semantic ZGIR and writing executable ZGIR; emission
includes backend specialization and artifact code generation.

```text
extraction: 14.200000 s
optimization: 0.015000 s, 9 candidates, 2 composition attempts, exhausted
emission: 1.300000 s
total: 15.520000 s
```

The total also includes command setup and file handling between stages.

## Zig builds

Use `Builder` and `addGraph` from the ZGC build package to compile a graph before
the application:

```zig
const zgc = @import("zgc");
const dependency = b.dependency("zgc", .{ .target = target, .optimize = optimize });
var definition = zgc.Builder.init(b.allocator);
const sources = definition.sources(enum(usize) { input });
const input = sources.input(.input, .f32, &.{ 2, 3 });
definition.output(definition.relu(input));
const graph = zgc.addGraph(b, dependency, .{
    .name = "model",
    .semantic = definition.finish(),
    .target = target,
    .optimize = optimize,
});
app.root_module.addImport("model_executable", graph.module);
```

The builder uses allocator-backed collections and returns a semantic ZGIR document.
Its allocator must remain alive until the document has been consumed; the build
allocator covers this lifetime. Finish construction and source configuration before
calling `addGraph`.

Graph functions can live in imported Zig files and accept a builder. When sharing
typed graph helpers between builds and applications, `zgc.frontend` exposes the
frontend API to build scripts. `zgc.Expression` supports fluent operations and
custom expression functions.

Application code uses `@import("model_executable").Executable`, including named
source keys such as `.input`.

All frontends produce semantic ZGIR for analysis. Zig produces an in-memory document;
Python produces the textual `.zgir` encoding. Both enter the same semantic
validation, analysis, and optimization pipeline.

Graph construction runs inside the build runner. `addGraph` writes semantic ZGIR
as a cached file and invokes the compiler on the build host. The resulting module
is specialized for `target`. Zig's build cache tracks the semantic contents, compiler arguments,
and generated outputs.
The result also exposes `semantic_zgir` and `executable_zgir` file paths for other
build steps. Compiler search settings are fields of the `addGraph` options.
