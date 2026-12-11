# Compilation timings

Use `--time` on a compiler command:

```sh
zgc compile model.zig --time -o model.dylib
zgc optimize model.semantic.zgir --time -o model.executable.zgir.zig
zgc emit model.executable.zgir.zig --time -o model.dylib
```

The artifact path remains on stdout. Timings go to stderr and list only the
stages performed:

- Extraction compiles and runs a Zig frontend, or loads an existing semantic document.
- Optimization reads semantic ZGIR, validates and prepares the graph, performs
  analysis and search, and writes executable ZGIR.
- Emission specializes the selected program and generates the requested artifact.
- Total includes command setup and file handling.

Optimization also reports evaluated candidates, composition attempts, and the
reason search stopped. A search deadline applies to optional exploration;
mandatory validation and initial program construction precede it.

For a Zig application build, request the build summary:

```sh
zig build -Doptimize=ReleaseFast --summary all
```

This distinguishes building the compiler executable, running it on a graph,
and compiling the application against executable ZGIR. An unchanged build
should reuse cached compiler, graph, and artifact steps.

The build runner constructs semantic ZGIR with ordinary runtime values.
Artifact emission still uses Zig comptime for static tensor views, kernel
specialization, and fixed storage. Compiler analysis and search do not run
during backend specialization.

See [compiler commands](compiler.md) and [execution benchmarks](../benchmarks/README.md).
