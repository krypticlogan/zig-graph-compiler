const std = @import("std");
pub const frontend = @import("src/root.zig");
pub const Builder = frontend.Builder;
pub const Expression = frontend.Expression;
pub const memory = frontend.memory;
pub const ext = frontend.ext;
pub const op_options = frontend.op_options;
pub const addGraph = @import("src/build/graph.zig").addGraph;
pub const GraphOptions = @import("src/build/graph.zig").Options;

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Shared private renderer used by the inspection entry points and ABI.
    const inspect_mod = b.createModule(.{
        .root_source_file = b.path("src/zgc/core/inspect.zig"),
        .target = target,
        .optimize = optimize,
    });

    // library
    const zgc_mod = b.addModule("zgc", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    zgc_mod.addImport("zgc_inspect_impl", inspect_mod);
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("bindings/c/zgc_executable.h"),
        .target = target,
        .optimize = optimize,
        .link_libc = false,
    });
    translate_abi.addIncludePath(b.path("bindings/c"));
    const runtime_mod = b.addModule("zgc_runtime", .{
        .root_source_file = b.path("bindings/zig/runtime.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc_abi_c", .module = translate_abi.createModule() }},
    });
    const cli_options = b.addOptions();
    cli_options.addOption([]const u8, "source_root", b.root.joinString(b.allocator, ".") catch @panic("OOM"));
    cli_options.addOption(u32, "abi_version", @import("src/artifact/abi.zig").version);
    const host_inspect = b.createModule(.{
        .root_source_file = b.path("src/zgc/core/inspect.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const host_zgc = b.addModule("zgc_frontend", .{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc_inspect_impl", .module = host_inspect }},
    });
    const cli = b.addExecutable(.{
        .name = "zgc",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cli/main.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = b.graph.host.result.os.tag == .linux,
            .imports = &.{
                .{ .name = "build_options", .module = cli_options.createModule() },
                .{ .name = "zgc", .module = host_zgc },
            },
        }),
    });
    b.installArtifact(cli);
    _ = b.addModule("zgc_inspect_cli", .{
        .root_source_file = b.path("src/cli/inspect.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc_inspect_impl", .module = inspect_mod }},
    });
    _ = b.addModule("zgc_executable_runner", .{
        .root_source_file = b.path("src/artifact/executable_runner.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc", .module = zgc_mod }},
    });
    _ = b.addModule("zgc_executable_abi", .{
        .root_source_file = b.path("src/artifact/executable_abi.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc", .module = zgc_mod }},
    });
    _ = b.addModule("zgc_inspectable_executable_abi", .{
        .root_source_file = b.path("src/artifact/inspectable_executable_abi.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zgc", .module = zgc_mod }},
    });
    b.installFile("bindings/c/zgc_executable.h", "include/zgc_executable.h");

    // Tests and benchmarks are configured only for this repository's own build.
    if (comptime @import("root").root != @This()) return;

    // tests
    const test_embed_params = b.createModule(.{
        .root_source_file = b.path("tests/fixtures/embed_params.zig"),
        .target = target,
        .optimize = optimize,
    });
    // Private reference API and implementation types for parity tests.
    const internal_mod = b.createModule(.{
        .root_source_file = b.path("src/internal.zig"),
        .target = target,
        .optimize = optimize,
    });

    internal_mod.addImport("zgc_inspect_impl", inspect_mod);

    const test_mod = b.addModule("zgc_tests", .{
        .root_source_file = b.path("tests/tests.zig"),
        .target = target,
        .optimize = optimize,
    });

    test_mod.addImport("zgc_internal", internal_mod);
    test_mod.addImport("embed_params", test_embed_params);
    inline for (.{
        .{ "life_graph", "examples/conways-game-of-life/src/life-graph.zig" },
        .{ "lbm_graph", "examples/fluid-dynamics/src/lbm-graph.zig" },
        .{ "free_surface_graph", "examples/fluid-dynamics/src/free-surface/graph.zig" },
        .{ "classifier_graph", "examples/mnist-digit-classifier/src/classifier-graph.zig" },
    }) |entry| {
        const graph_module = b.createModule(.{
            .root_source_file = b.path(entry[1]),
            .imports = &.{.{ .name = "zgc", .module = internal_mod }},
            .target = target,
            .optimize = optimize,
        });
        if (comptime std.mem.eql(u8, entry[0], "classifier_graph")) {
            graph_module.addImport("model_params", b.createModule(.{
                .root_source_file = b.path("examples/mnist-digit-classifier/model_params/params.zig"),
            }));
        }
        test_mod.addImport(entry[0], graph_module);
    }

    const tests = b.addTest(.{
        .root_module = test_mod,
    });

    var runner_definition = Builder.init(b.allocator);
    const runner_input = runner_definition.sources(enum(usize) { input }).input(.input, .f32, &.{4});
    runner_definition.output(runner_definition.relu(runner_input));
    const runner_graph = @import("src/build/graph.zig").addGraphWith(b, cli, zgc_mod, .{
        .name = "runner-fixture",
        .semantic = runner_definition.finish(),
        .target = target,
        .optimize = optimize,
    });
    const runner_test_executable = runner_graph.module;
    const runner_test_module = b.createModule(.{
        .root_source_file = b.path("src/artifact/executable_runner.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "executable", .module = runner_test_executable },
            .{ .name = "zgc", .module = zgc_mod },
        },
    });
    const runner_test_exe = b.addExecutable(.{
        .name = "zgc-executable-runner-test",
        .root_module = runner_test_module,
    });
    runner_test_exe.forceUndefinedSymbol(if (target.result.os.tag == .macos)
        "_zgc_runtime_run"
    else
        "zgc_runtime_run");

    const check_zgc = b.step("check-zgc", "Compile the public ZGC module");
    const zgc_object = b.addObject(.{ .name = "zgc-check", .root_module = zgc_mod });
    check_zgc.dependOn(&zgc_object.step);

    const check_runtime = b.step("check-runtime", "Compile the Zig artifact runtime module");
    const runtime_object = b.addObject(.{ .name = "zgc-runtime-check", .root_module = runtime_mod });
    check_runtime.dependOn(&runtime_object.step);

    const docs = b.step("docs", "Generate the ZGC Zig API documentation in zig-out/docs/api");
    const docs_object = b.addObject(.{ .name = "zgc-docs", .root_module = zgc_mod });
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_object.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "docs/api",
    });
    docs.dependOn(&install_docs.step);

    const check_inspect_cli = b.step("check-inspect-cli", "Compile the inspection CLI module");
    const inspect_check_mod = b.createModule(.{
        .root_source_file = b.path("src/cli/inspect.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zgc_inspect_impl", .module = inspect_mod },
            .{ .name = "executable", .module = runner_test_executable },
        },
    });
    const inspect_check_exe = b.addExecutable(.{ .name = "zgc-inspect-check", .root_module = inspect_check_mod });
    check_inspect_cli.dependOn(&inspect_check_exe.step);

    const check_runner = b.step("check-executable-runner", "Compile the executable runner module");
    check_runner.dependOn(&runner_test_exe.step);

    const check_abi = b.step("check-executable-abi", "Compile the executable ABI module");
    const abi_check_mod = b.createModule(.{
        .root_source_file = b.path("src/artifact/executable_abi.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zgc", .module = zgc_mod },
            .{ .name = "executable", .module = runner_test_executable },
        },
    });
    const abi_check_object = b.addObject(.{ .name = "zgc-abi-check", .root_module = abi_check_mod });
    check_abi.dependOn(&abi_check_object.step);

    const check_inspectable_abi = b.step("check-inspectable-executable-abi", "Compile the inspectable ABI module");
    const inspectable_abi_check_mod = b.createModule(.{
        .root_source_file = b.path("src/artifact/inspectable_executable_abi.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zgc", .module = zgc_mod },
            .{ .name = "executable", .module = runner_test_executable },
        },
    });
    const inspectable_abi_check_object = b.addObject(.{ .name = "zgc-inspectable-abi-check", .root_module = inspectable_abi_check_mod });
    check_inspectable_abi.dependOn(&inspectable_abi_check_object.step);

    const check_cli_step = b.step("check-cli", "Compile the CLI without installing it");
    check_cli_step.dependOn(&cli.step);

    const check_tests_step = b.step("check-tests", "Compile tests without running them");
    check_tests_step.dependOn(&tests.step);
    check_tests_step.dependOn(&runner_test_exe.step);

    const check_step = b.step("check", "Compile library modules, CLI, and tests without running them");
    check_step.dependOn(check_cli_step);
    check_step.dependOn(check_tests_step);
    check_step.dependOn(check_zgc);
    check_step.dependOn(check_runtime);
    check_step.dependOn(check_inspect_cli);
    check_step.dependOn(check_runner);
    check_step.dependOn(check_abi);
    check_step.dependOn(check_inspectable_abi);

    const run_mod_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&runner_test_exe.step);

    // Verify the runtime-to-comptime boundary in separate compiler processes.
    // The replay compilation cannot see the original frontend definition.
    var fixture_definition = Builder.init(b.allocator);
    const FixtureSources = enum(usize) { input, weights };
    const fixture_sources = fixture_definition.sources(FixtureSources);
    const fixture_input = fixture_sources.input(.input, .f32, &.{ 2, 2 });
    const fixture_weights = fixture_sources.parameter(.weights, .f32, &.{ 2, 2 });
    const fixture_product = fixture_definition.matmul(fixture_input, fixture_weights);
    fixture_definition.output(fixture_definition.relu(fixture_definition.add(fixture_product, fixture_definition.scalar(.f32, 1))));
    fixture_definition.output(fixture_definition.sum(fixture_product, .{ .axes = &.{1} }));
    fixture_definition.configureSources(FixtureSources, &.{
        .{ .source = .input, .binding = .bound },
        .{ .source = .weights, .binding = memory.Source.embed(std.mem.sliceAsBytes(&[_]f32{ 2, 1, 0, 3 })) },
    });
    const fixture_graph = @import("src/build/graph.zig").addGraphWith(b, cli, zgc_mod, .{
        .name = "fixture",
        .semantic = fixture_definition.finish(),
        .target = target,
        .optimize = optimize,
        .bind_outputs = true,
        .max_executables = 24,
        .max_composition_attempts = 64,
    });
    const replay_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fixtures/plan_replay.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zgc", .module = zgc_mod },
                .{ .name = "executable_zgir", .module = fixture_graph.module },
            },
        }),
    });
    const executable_zgir_test = b.step("test-executable-zgir", "Export and independently materialize executable ZGIR");
    executable_zgir_test.dependOn(&b.addRunArtifact(replay_test).step);
    test_step.dependOn(executable_zgir_test);

    const python = b.option(
        []const u8,
        "python",
        "Python interpreter for bindings tests",
    ) orelse "python3";

    const timing_test = b.addSystemCommand(&.{ python, "tests/cli_timing.py" });
    timing_test.addArtifactArg(cli);
    const timing_test_step = b.step("test-cli-timing", "Check compiler stage timings and artifact output");
    timing_test_step.dependOn(&timing_test.step);
    test_step.dependOn(timing_test_step);

    const bindings_smoke = b.addSystemCommand(
        &.{ python, "bindings/tests/smoke.py" },
    );
    bindings_smoke.addArtifactArg(cli);
    const bindings_test_step = b.step("test-bindings", "Exercise C, Python, and JavaScript/TypeScript bindings");
    bindings_test_step.dependOn(&bindings_smoke.step);

    const js_build = b.addSystemCommand(&.{ "npm", "run", "build" });
    js_build.setCwd(b.path("bindings/js"));
    const js_smoke = b.addSystemCommand(&.{"node"});
    js_smoke.addFileArg(b.path("bindings/js/test/smoke.mjs"));
    js_smoke.step.dependOn(&js_build.step);
    inline for (.{ false, true }) |bound_outputs| {
        const wasm = b.addRunArtifact(cli);
        wasm.addArg("compile");
        wasm.addFileArg(b.path("bindings/tests/fixtures/smoke.zgir"));
        wasm.addArgs(&.{ "--target", "wasm32-freestanding", "-o" });
        const artifact = wasm.addOutputFileArg(if (bound_outputs) "bound.wasm" else "owned.wasm");
        if (bound_outputs) wasm.addArg("--bind-outputs");
        js_smoke.addFileArg(artifact);
    }
    const js_test_step = b.step("test-js-bindings", "Exercise the WASM JavaScript/TypeScript runtime");
    js_test_step.dependOn(&js_smoke.step);
    bindings_test_step.dependOn(js_test_step);

    // benchmarks
    const benchmark_name = b.option([]const u8, "benchmark", "Specialized graph benchmark to run") orelse "dense";
    const benchmark_iterations = b.option(usize, "iterations", "Benchmark invocations per timed sample (0 calibrates to sample_ms)") orelse 0;
    const benchmark_runs = b.option(usize, "runs", "Number of timed samples") orelse 30;
    const benchmark_warmup = b.option(usize, "warmup_iterations", "Untimed warmup invocations (0 warms for warmup_ms)") orelse 0;
    const benchmark_sample_ms = b.option(usize, "sample_ms", "Minimum duration of each automatically calibrated timed sample") orelse 250;
    const benchmark_warmup_ms = b.option(usize, "warmup_ms", "Duration of the automatic untimed warmup") orelse 2_000;
    const benchmark_target = b.option([]const u8, "optimization_target", "Executable selection: balanced, memory, fast, or small") orelse "balanced";
    const benchmark_frontier_index = b.option(usize, "frontier_index", "Force this zero-based retained executable index") orelse std.math.maxInt(usize);
    const benchmark_results_file = b.option([]const u8, "out", "Append benchmark records to a JSON index file") orelse "";

    const benchmark_options = b.addOptions();
    benchmark_options.addOption(usize, "iterations", benchmark_iterations);
    benchmark_options.addOption(usize, "runs", benchmark_runs);
    benchmark_options.addOption(usize, "warmup_iterations", benchmark_warmup);
    benchmark_options.addOption(usize, "sample_ms", benchmark_sample_ms);
    benchmark_options.addOption(usize, "warmup_ms", benchmark_warmup_ms);
    benchmark_options.addOption([]const u8, "optimization_target", benchmark_target);
    benchmark_options.addOption(usize, "frontier_index", benchmark_frontier_index);
    benchmark_options.addOption([]const u8, "results_file", benchmark_results_file);
    const benchmark_options_module = benchmark_options.createModule();
    const benchmark_case = benchmarkCase(b, cli, zgc_mod, target, optimize, benchmark_name, benchmark_target, benchmark_frontier_index);

    const benchmark_exe = b.addExecutable(.{
        .name = "zgc-benchmark",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmarks/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = target.result.os.tag == .macos,
            .imports = &.{
                .{ .name = "build_options", .module = benchmark_options_module },
                .{ .name = "benchmark_case", .module = benchmark_case },
            },
        }),
    });
    const run_benchmark = b.addRunArtifact(benchmark_exe);
    const benchmark_step = b.step("benchmark", "Run the graph selected by -Dbenchmark");
    benchmark_step.dependOn(&run_benchmark.step);

    const check_workloads = b.step("check-workloads", "Compile every benchmark workload without running it");
    const benchmark_suite = b.step("benchmark-suite", "Build and run all benchmark workloads sequentially");
    var previous_workload_run: ?*std.Build.Step = null;
    inline for (.{ "contraction", "reduction", "fusion", "dense", "lbm", "conway" }) |name| {
        const workload = benchmarkCase(b, cli, zgc_mod, target, optimize, name, benchmark_target, benchmark_frontier_index);
        const workload_exe = b.addExecutable(.{
            .name = "zgc-benchmark-check-" ++ name,
            .root_module = b.createModule(.{
                .root_source_file = b.path("benchmarks/main.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = target.result.os.tag == .macos,
                .imports = &.{
                    .{ .name = "build_options", .module = benchmark_options_module },
                    .{ .name = "benchmark_case", .module = workload },
                },
            }),
        });
        check_workloads.dependOn(&workload_exe.step);

        const run_workload = b.addRunArtifact(workload_exe);
        if (previous_workload_run) |previous| run_workload.step.dependOn(previous);
        previous_workload_run = &run_workload.step;
    }
    benchmark_suite.dependOn(previous_workload_run.?);
    check_step.dependOn(check_workloads);
}

fn benchmarkCase(
    b: *std.Build,
    compiler: *std.Build.Step.Compile,
    backend: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    name: []const u8,
    selection: []const u8,
    frontier_index: usize,
) *std.Build.Module {
    var builder = Builder.init(b.allocator);
    @import("src/build/benchmark_graphs.zig").define(name, &builder);
    const graph = @import("src/build/graph.zig").addGraphWith(b, compiler, backend, .{
        .name = b.fmt("benchmark-{s}", .{name}),
        .semantic = builder.finish(),
        .target = target,
        .optimize = optimize,
        .selection_target = std.meta.stringToEnum(@FieldType(GraphOptions, "selection_target"), selection) orelse
            @panic("optimization_target must be balanced, memory, fast, or small"),
        .frontier_index = if (frontier_index == std.math.maxInt(usize)) null else frontier_index,
    });
    return b.createModule(.{
        .root_source_file = b.path(b.fmt("benchmarks/workloads/{s}.zig", .{name})),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "compiled_model", .module = graph.module },
            .{ .name = "benchmark_dimensions", .module = b.createModule(.{
                .root_source_file = b.path("src/build/benchmark_dimensions.zig"),
                .target = target,
                .optimize = optimize,
            }) },
        },
    });
}
