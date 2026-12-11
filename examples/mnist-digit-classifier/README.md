# MNIST Digit Classifier

This standalone Zig package consumes ZGC through its public package interface.
It contains a 784→128→64→10 digit-classification network for interactive
inference, inspection, and generated-artifact analysis.

Run commands from this directory unless noted otherwise.

## Interactive demo

```sh
zig build demo -Doptimize=ReleaseFast
```

The `demo` executable opens a 28×28 drawing canvas backed directly by the
model's runtime-bound input. Hold the left mouse button to draw a digit; the
dashboard updates all ten class probabilities as the canvas changes. Press
Enter to clear the canvas. The model parameters remain embedded read-only data.

The six parameter binaries live in `model_params/`. The `model_params` module
exposes them through `@embedFile`, and `src/classifier-graph.zig` assigns them with
`zgc.memory.Source.embed`. They are read-only data in the executable, not members of
the model's inline mutable memory. The 784-element input uses
`zgc.memory.Source.bound` and borrows caller storage at runtime.

The weight files are serialized as `[output, input]`. Three zero-copy transpose
views adapt them to the graph matmul convention of `[input, output]`; the views
continue to alias the embedded bytes.

Consequently, the six parameters (437,544 bytes total) and the input receive no
memory-plan regions. Lifetime-based reuse reserves 1,024 bytes for the
network's nine intermediate/output tensors.

## Graph compilation

```sh
zig build model -Doptimize=ReleaseFast
```

The build constructs semantic ZGIR, optimizes the graph, and supplies executable
ZGIR to the application. The demo and artifact build
steps include this dependency automatically. See [compiler commands](../../docs/compiler.md#zig-builds).

## Generated executable artifact

Build the binary used for generated-code inspection:

```sh
zig build build-executable -Doptimize=ReleaseFast
```

The resulting artifact is `zig-out/bin/zgc-executable`. It uses ZGC's
`zgc_executable_runner` module and the `Executable` exported from
`src/digit-classifier.zig`. Its exported `zgc_runtime_run` symbol contains runtime
execution without logging, timing, input generation, or output formatting. The
executable entry point performs no inference because runtime input binding
belongs to the host application.

Build the same executable as a shared library exposing the complete C ABI:

```sh
zig build build-executable-library -Doptimize=ReleaseFast
```

The host can discover source and output metadata, initialize opaque runtime
storage, copy or bind sources, run the program, and borrow or copy outputs.

Disassemble only the stable execution symbol:

```sh
zig build disassemble-executable -Doptimize=ReleaseFast
```

On macOS, inspect it interactively with LLDB:

```text
lldb zig-out/bin/zgc-executable
(lldb) image lookup --name zgc_runtime_run
(lldb) disassemble --name zgc_runtime_run
```

See [generated executable artifacts](../../docs/executables.md) for the host
lifecycle, C header, source policies, and build integration.

## Executable definitions

`src/classifier-graph.zig` defines the graph used by the build:

1. Instantiate `Builder` with the build allocator and request a typed source
   facade with `builder.sources(Sources)`.
2. Define the graph once.
3. Configure bound inputs and embedded parameters, then pass `builder.finish()`
   to `addGraph`. The build supplies the resulting `model_executable` module.
4. Import `model_executable`, initialize `Executable.Runtime`, bind an input, run, and retrieve an
   output view.

The digit classifier composes its three dense stages with `zgc.ext.nn.Dense`
and `zgc.ext.nn.Sequential`. Its output-major parameter files are selected
through each layer's `.weight_layout = .output_input` setting.
