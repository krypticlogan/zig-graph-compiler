# Benchmark workloads

Saved snapshot: [2026-12-06](results-2026-12-06.md).

`workloads/` contains runtime benchmark hosts and equivalent direct Zig
implementations for contraction, reduction, fusion, dense, LBM, and Conway.
The build constructs their semantic ZGIR through `src/build/benchmark_graphs.zig`,
then uses the compiler and executable ZGIR backend used by applications. The root
build also provides `zig build benchmark -Dbenchmark=<workload>` for direct
comparisons with their Zig implementations.

Run every workload in sequence with the same timing and selection options:

```sh
zig build benchmark-suite -Doptimize=ReleaseFast -Dout=benchmarks/results.json
```

The suite runs contraction, reduction, fusion, dense, LBM, and Conway. Each
workload reports ZGC and direct timings; `-Dout` appends each comparison to the
same JSON file. Use `-Diterations`, `-Druns`, `-Dwarmup_iterations`, or the
duration-based `-Dsample_ms` and `-Dwarmup_ms` to change the timing budget.

For a dated snapshot, compile all workloads before measuring them, then use the
same options for the sequential run:

```sh
zig build check-workloads -Doptimize=ReleaseFast
zig build benchmark-suite -Doptimize=ReleaseFast -Dout=benchmarks/results.json
```

Choose a fresh filename for each snapshot: an existing file receives appended
records. The defaults are 30 samples per implementation, a 2-second warmup, and
a 250 ms calibration target per sample. The JSON retains the individual samples,
summary statistics, environment, and selected program. The benchmark host
detects `environment.architecture` at runtime on Linux and macOS and records
`unknown` on other platforms. `environment.target_architecture` and
`environment.cpu_model` describe the executable's build target. In older
records without `target_architecture`, `architecture` was the build target.
New records use schema version 3 and include the selected executable structure.

Use `zgc compile --time` to measure compilation, then `zgc time` to measure
the resulting shared library:

```sh
zgc compile graph.zgir -O ReleaseFast --time -o graph.so
zgc time graph.so --out benchmarks/results.json
zgc time graph.so --runs 30 --warmup-ms 2000 --sample-ms 250
```

The JSON file is a top-level array; each invocation appends one record with
configuration, raw samples, and summary statistics. Compilation time is reported
separately by `zgc compile --time` and may reflect a warm or cold Zig cache.

Non-embedded sources are initialized with zero-filled buffers. To measure a
workload with representative input data or compare it with a direct Zig
implementation, use a dedicated host that initializes and runs both paths.
