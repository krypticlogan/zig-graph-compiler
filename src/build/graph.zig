const std = @import("std");

pub const Options = struct {
    name: []const u8,
    /// Supply either a host graph source file or an existing document.
    source: ?std.Build.LazyPath = null,
    imports: []const std.Build.Module.Import = &.{},
    semantic: ?@import("../zgc/ir/semantic.zig").Document = null,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    bind_outputs: bool = false,
    selection_target: enum { balanced, fast, memory, small } = .balanced,
    frontier_index: ?usize = null,
    max_executables: usize = 128,
    max_composition_attempts: usize = 1024,
    search_time: ?[]const u8 = null,
};

pub const Graph = struct {
    module: *std.Build.Module,
    semantic_zgir: std.Build.LazyPath,
    executable_zgir: std.Build.LazyPath,
    optimize_step: *std.Build.Step.Run,
};

/// Write frontend-produced semantic ZGIR, optimize, and specialize for the target.
pub fn addGraph(b: *std.Build, dependency: *std.Build.Dependency, options: Options) Graph {
    const compiler = dependency.artifact("zgc");
    const backend = dependency.module("zgc");
    const source = options.source orelse return addGraphWith(b, compiler, backend, options);
    if (options.semantic != null) @panic("supply only one of source and semantic");

    const frontend = dependency.module("zgc_frontend");
    const model = b.createModule(.{
        .root_source_file = source,
        .target = b.graph.host,
        .optimize = options.optimize,
        .imports = options.imports,
    });
    model.addImport("zgc", frontend);
    const exporter = b.addExecutable(.{
        .name = b.fmt("{s}-export", .{options.name}),
        .root_module = b.createModule(.{
            .root_source_file = dependency.path("src/artifact/semantic_zgir_exporter.zig"),
            .target = b.graph.host,
            .optimize = options.optimize,
            .imports = &.{
                .{ .name = "zgc", .module = frontend },
                .{ .name = "executable", .module = model },
            },
        }),
    });
    const run = b.addRunArtifact(exporter);
    const semantic = run.captureStdOut(.{ .basename = b.fmt("{s}.semantic.zgir", .{options.name}) });
    return optimizeGraph(b, compiler, backend, options, semantic);
}

pub fn addGraphWith(
    b: *std.Build,
    compiler: *std.Build.Step.Compile,
    backend_api: *std.Build.Module,
    options: Options,
) Graph {
    if (options.source != null or options.imports.len != 0) @panic("graph source imports require addGraph with a source file");
    const document = options.semantic orelse @panic("supply source or semantic");
    document.validate() catch |err| @panic(@errorName(err));
    var serialized: std.Io.Writer.Allocating = .init(b.allocator);
    @import("../zgc/ir/semantic.zig").write(&serialized.writer, document) catch @panic("cannot serialize semantic ZGIR");
    const semantic = b.addWriteFiles().add(b.fmt("{s}.semantic.zgir", .{options.name}), serialized.written());
    return optimizeGraph(b, compiler, backend_api, options, semantic);
}

fn optimizeGraph(
    b: *std.Build,
    compiler: *std.Build.Step.Compile,
    backend_api: *std.Build.Module,
    options: Options,
    semantic: std.Build.LazyPath,
) Graph {
    const optimize = b.addRunArtifact(compiler);
    optimize.addArg("optimize");
    optimize.addFileArg(semantic);
    optimize.addArg("-o");
    const executable = optimize.addOutputFileArg("executable.zgir.zig");
    optimize.addArgs(&.{
        "--selection-target",         @tagName(options.selection_target),
        "--max-executables",          b.fmt("{d}", .{options.max_executables}),
        "--max-composition-attempts", b.fmt("{d}", .{options.max_composition_attempts}),
    });
    if (options.bind_outputs) optimize.addArg("--bind-outputs");
    if (options.frontier_index) |index| optimize.addArgs(&.{ "--frontier-index", b.fmt("{d}", .{index}) });
    if (options.search_time) |duration| optimize.addArgs(&.{ "--search-time", duration });
    // The semantic file contents and compiler arguments are build-cache inputs.
    const module = b.createModule(.{
        .root_source_file = executable,
        .target = options.target,
        .optimize = options.optimize,
        .imports = &.{.{ .name = "zgc", .module = backend_api }},
    });
    return .{ .module = module, .semantic_zgir = semantic, .executable_zgir = executable, .optimize_step = optimize };
}
