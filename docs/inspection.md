# Executable inspection

Executable ZGIR contains the selected invocations, tensor layouts, bindings,
lifetimes, and storage plan. It does not carry the optimizer's semantic graphs
or search frontier.

## Inspectable artifacts

The compiler CLI emits artifacts with the execution ABI. To include the optional
inspection export in a Zig build, use the
`zgc_inspectable_executable_abi` module:

```zig
const graph = zgc.addGraph(b, dependency, .{
    .name = "model",
    .semantic = builder.finish(),
    .target = target,
    .optimize = optimize,
});
const abi = dependency.module("zgc_inspectable_executable_abi");
abi.addImport("executable", graph.module);
const library = b.addLibrary(.{
    .name = "model",
    .linkage = .dynamic,
    .root_module = abi,
});
b.installArtifact(library);
```

Load a host-compatible shared library through the CLI:

```sh
zgc inspect model.dylib
zgc inspect model.dylib executable
zgc inspect model.dylib memory-plan
```

Python's `Compiler.inspect(path, section)` delegates to the same command.
Inspection loads the shared library without initializing a runtime.
The optional `zgc_executable_inspect` ABI function accepts a caller-owned output
buffer; call it first with null and zero capacity to obtain the required size.

`all` includes sizes, invocations, tensor structure, and memory regions.
Raw and optimized semantic graph sections report that those graphs are not
retained in executable ZGIR. The input semantic document can be saved through
`extract` or `addGraph`'s `semantic_zgir` output.

## Executable-specific inspector

For an inspector executable, supply the generated module to `zgc_inspect_cli`:

```zig
const inspector_module = dependency.module("zgc_inspect_cli");
inspector_module.addImport("executable", graph.module);
const inspector = b.addExecutable(.{
    .name = "model-inspect",
    .root_module = inspector_module,
});
b.installArtifact(inspector);
```

Sections are `all`, `summary`, `raw-graph`, `semantic-graph`, `executable`,
`representations`, `tree`, and `memory-plan`. When a supplied module exports
multiple executable types, use `--executable <declaration>`.
