//! Compiler stages, file handling, and artifact toolchain orchestration.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const zgc = @import("zgc");
const search_defaults: zgc.compiler.SearchOptions = .{};

pub const Stage = enum { compile, extract, optimize, emit };
const CompileOption = enum {
    @"-o",
    @"--output",
    @"-O",
    @"--optimize",
    @"--target",
    @"--cpu",
    @"--selection-target",
    @"--frontier-index",
    @"--max-executables",
    @"--max-composition-attempts",
    @"--search-time",
    @"--zig",
    @"--zgc-root",
    @"--cache-dir",
    @"--cache-output",
    @"--bind-outputs",
    @"--name",
    @"--artifact",
    @"--import",
    @"--time",
};
const OptimizeMode = enum { Debug, ReleaseSafe, ReleaseFast, ReleaseSmall };
pub fn cachePath(init: std.process.Init, configured: ?[]const u8) ![]const u8 {
    const allocator = init.arena.allocator();
    const cwd = try std.process.currentPathAlloc(init.io, allocator);
    const path = configured orelse init.environ_map.get("ZGC_CACHE_DIR") orelse ".zgc-cache";
    return std.fs.path.resolve(allocator, &.{ cwd, path });
}

const DefinitionImport = struct { name: []const u8, path: []const u8 };

pub fn run(init: std.process.Init, args: []const []const u8, stderr: *std.Io.Writer, stage: Stage) !void {
    const allocator = init.arena.allocator();
    var filtered: std.ArrayList([]const u8) = .empty;
    var show_time = false;
    for (args) |arg| {
        if (std.meta.stringToEnum(CompileOption, arg)) |option| {
            if (option == .@"--time") {
                show_time = true;
                continue;
            }
        }
        try filtered.append(allocator, arg);
    }
    var timings: Timings = .{ .enabled = show_time };
    const start = std.Io.Clock.awake.now(init.io).nanoseconds;
    const output = try compileArtifact(init, filtered.items, stderr, stage, &timings) orelse return;
    const elapsed = std.Io.Clock.awake.now(init.io).nanoseconds - start;
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout_writer.interface.print("{s}\n", .{output});
    try stdout_writer.interface.flush();
    if (show_time) {
        try timings.write(stderr, elapsed);
        try stderr.flush();
    }
}

const ArtifactKind = enum {
    shared,
    static,
    executable,
    wasm,
};

const wasm_exports = [_][]const u8{
    "zgc_abi_version",
    "zgc_executable_structural_fingerprint",
    "zgc_runtime_size",
    "zgc_runtime_alignment",
    "zgc_runtime_mutable_bytes",
    "zgc_runtime_init",
    "zgc_runtime_deinit",
    "zgc_runtime_run",
    "zgc_executable_source_count",
    "zgc_executable_get_source_descriptor",
    "zgc_runtime_copy_source",
    "zgc_runtime_bind_source",
    "zgc_executable_output_count",
    "zgc_executable_get_output_descriptor",
    "zgc_executable_get_output_binding",
    "zgc_runtime_bind_output",
    "zgc_runtime_output_view",
    "zgc_runtime_copy_output",
    "zgc_wasm_alloc",
    "zgc_wasm_free",
};

/// Compile semantic ZGIR or a Zig frontend into the requested artifact.
fn compileArtifact(init: std.process.Init, args: []const []const u8, stderr: *std.Io.Writer, stage: Stage, timings: *Timings) anyerror!?[]const u8 {
    const started = if (timings.enabled) std.Io.Clock.awake.now(init.io).nanoseconds else null;
    const previous_extraction = timings.extraction_ns orelse 0;
    defer timings.finish(init.io, stage, started, previous_extraction);
    const allocator = init.arena.allocator();
    var input: ?[]const u8 = null;
    var output: ?[]const u8 = null;
    var optimize: OptimizeMode = .ReleaseFast;
    var target: ?[]const u8 = null;
    var cpu: ?[]const u8 = null;
    var selection_target: zgc.OptimizationTarget = .balanced;
    var frontier_index: ?usize = null;
    var max_executables: ?usize = null;
    var max_composition_attempts: ?usize = null;
    var search_time_ns: ?u64 = null;
    var zig: []const u8 = "zig";
    var source_root: []const u8 = init.environ_map.get("ZGC_SOURCE_ROOT") orelse build_options.source_root;
    var cache_dir: ?[]const u8 = null;
    var cached_output = false;
    var bind_outputs = false;
    var requested_name: ?[]const u8 = null;
    var artifact_kind: ArtifactKind = .shared;
    var artifact_kind_explicit = false;
    var imports: std.ArrayList(DefinitionImport) = .empty;

    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (isHelp(arg)) {
            try compileUsage(stderr);
            return null;
        }
        if (std.meta.stringToEnum(CompileOption, arg)) |option| {
            switch (option) {
                .@"-o", .@"--output" => {
                    index += 1;
                    if (index == args.len) return error.MissingOutputPath;
                    output = args[index];
                },
                .@"-O", .@"--optimize" => {
                    index += 1;
                    if (index == args.len) return error.MissingOptimizeMode;
                    optimize = std.meta.stringToEnum(OptimizeMode, args[index]) orelse return error.InvalidOptimizeMode;
                },
                .@"--target" => {
                    index += 1;
                    if (index == args.len) return error.MissingTarget;
                    target = args[index];
                },
                .@"--cpu" => {
                    index += 1;
                    if (index == args.len) return error.MissingCpu;
                    cpu = args[index];
                },
                .@"--selection-target" => {
                    index += 1;
                    if (index == args.len) return error.MissingSelectionTarget;
                    selection_target = std.meta.stringToEnum(zgc.OptimizationTarget, args[index]) orelse return error.InvalidSelectionTarget;
                },
                .@"--frontier-index" => {
                    index += 1;
                    if (index == args.len) return error.MissingFrontierIndex;
                    frontier_index = try std.fmt.parseInt(usize, args[index], 10);
                },
                .@"--max-executables" => {
                    index += 1;
                    if (index == args.len) return error.MissingSearchLimit;
                    max_executables = try std.fmt.parseInt(usize, args[index], 10);
                    if (max_executables.? == 0) return error.InvalidSearchLimit;
                },
                .@"--max-composition-attempts" => {
                    index += 1;
                    if (index == args.len) return error.MissingSearchLimit;
                    max_composition_attempts = try std.fmt.parseInt(usize, args[index], 10);
                },
                .@"--search-time" => {
                    index += 1;
                    if (index == args.len) return error.MissingSearchTime;
                    search_time_ns = try parseDuration(args[index]);
                },
                .@"--zig" => {
                    index += 1;
                    if (index == args.len) return error.MissingZigPath;
                    zig = args[index];
                },
                .@"--zgc-root" => {
                    index += 1;
                    if (index == args.len) return error.MissingSourceRoot;
                    source_root = args[index];
                },
                .@"--cache-dir" => {
                    index += 1;
                    if (index == args.len) return error.MissingCachePath;
                    cache_dir = args[index];
                },
                .@"--cache-output" => cached_output = true,
                .@"--bind-outputs" => bind_outputs = true,
                .@"--name" => {
                    index += 1;
                    if (index == args.len) return error.MissingArtifactName;
                    requested_name = args[index];
                },
                .@"--artifact" => {
                    index += 1;
                    if (index == args.len) return error.MissingArtifactKind;
                    artifact_kind = std.meta.stringToEnum(ArtifactKind, args[index]) orelse return error.InvalidArtifactKind;
                    artifact_kind_explicit = true;
                },
                .@"--import" => {
                    index += 1;
                    if (index == args.len) return error.MissingImport;
                    const equal = std.mem.indexOfScalar(u8, args[index], '=') orelse return error.InvalidImport;
                    if (equal == 0 or equal + 1 == args[index].len) return error.InvalidImport;
                    try imports.append(allocator, .{ .name = args[index][0..equal], .path = args[index][equal + 1 ..] });
                },
                .@"--time" => unreachable,
            }
        } else if (arg.len != 0 and arg[0] == '-') {
            try stderr.print("unknown compile option: {s}\n", .{arg});
            return error.InvalidOption;
        } else if (input == null) {
            input = arg;
        } else return error.MultipleInputs;
    }

    const input_path = input orelse return error.MissingInput;
    const is_zgir = std.mem.eql(u8, std.fs.path.extension(input_path), ".zgir");
    if (stage == .emit and is_zgir) return error.EmissionRequiresExecutableZgir;
    if (stage == .optimize or stage == .extract) {
        if (target != null or cpu != null) return error.OptimizationStageRequiresHostTool;
        if (artifact_kind_explicit) return error.InvalidStageOption;
        artifact_kind = .executable;
    }
    if (!is_zgir and !std.mem.eql(u8, std.fs.path.extension(input_path), ".zig")) return error.ExpectedDefinition;
    if (is_zgir and imports.items.len != 0) return error.GraphDoesNotAcceptImports;
    if (stage == .emit and (bind_outputs or selection_target != .balanced or frontier_index != null or max_executables != null or max_composition_attempts != null or search_time_ns != null)) return error.EmissionDoesNotAcceptOptimizationOptions;
    if (stage == .extract and (bind_outputs or selection_target != .balanced or frontier_index != null or max_executables != null or max_composition_attempts != null or search_time_ns != null)) return error.ExtractionDoesNotAcceptOptimizationOptions;
    if (cached_output and output != null) return error.ConflictingOutputOptions;
    if (requested_name) |name| {
        if (!validArtifactName(name)) return error.InvalidArtifactName;
    }

    const cwd = try std.process.currentPathAlloc(init.io, allocator);
    const cache_root = try cachePath(init, cache_dir);
    const zig_cache = try std.fs.path.join(allocator, &.{ cache_root, "zig" });
    const absolute_input = try std.fs.path.resolve(allocator, &.{ cwd, input_path });
    const absolute_root = try std.fs.path.resolve(allocator, &.{ cwd, source_root });
    const target_query = if (target) |triple| try std.Target.Query.parse(.{ .arch_os_abi = triple }) else null;
    const target_os = if (target_query) |query| query.os_tag orelse builtin.os.tag else builtin.os.tag;
    const target_arch = if (target_query) |query| query.cpu_arch orelse builtin.cpu.arch else builtin.cpu.arch;
    const browser_wasm = target_arch == .wasm32 and target_os == .freestanding;
    if (browser_wasm) {
        if (!artifact_kind_explicit or artifact_kind == .executable) artifact_kind = .wasm;
        if (artifact_kind == .shared) return error.WasmSharedLibraryUnsupported;
    } else if (artifact_kind == .wasm) return error.WasmTargetRequired;
    const search_text = try std.fmt.allocPrint(allocator, "search:{d}:{d}:{?d}", .{ max_executables orelse search_defaults.max_executables, max_composition_attempts orelse search_defaults.max_composition_attempts, search_time_ns });
    const output_path = if (cached_output) blk: {
        var digest: [32]u8 = undefined;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(try std.Io.Dir.readFileAlloc(.cwd(), init.io, absolute_input, allocator, .limited(1024 * 1024 * 1024)));
        if (!is_zgir) hasher.update(absolute_input);
        hasher.update(absolute_root);
        hasher.update(@tagName(optimize));
        hasher.update(target orelse "native");
        hasher.update(cpu orelse "default-cpu");
        hasher.update(@tagName(selection_target));
        hasher.update(search_text);
        hasher.update(zig);
        hasher.update(if (bind_outputs) "outputs:bound" else "outputs:owned");
        hasher.update(@tagName(artifact_kind));
        hasher.update(@tagName(stage));
        if (frontier_index) |value| hasher.update(try std.fmt.allocPrint(allocator, "{d}", .{value}));
        for (imports.items) |item| {
            const path = try std.fs.path.resolve(allocator, &.{ cwd, item.path });
            hasher.update(item.name);
            hasher.update(path);
            hasher.update(try std.Io.Dir.readFileAlloc(.cwd(), init.io, path, allocator, .limited(1024 * 1024 * 1024)));
        }
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        const filename = if (stage == .optimize or stage == .extract)
            try zgirOutput(allocator, requested_name orelse input_path, stage)
        else
            try defaultOutput(allocator, requested_name orelse input_path, target_os, artifact_kind);
        break :blk try std.fs.path.join(allocator, &.{ cache_root, "executables", &hex, filename });
    } else output orelse if (stage == .optimize or stage == .extract)
        try zgirOutput(allocator, requested_name orelse input_path, stage)
    else
        try defaultOutput(allocator, requested_name orelse input_path, target_os, artifact_kind);
    const absolute_output = try std.fs.path.resolve(allocator, &.{ cwd, output_path });
    if (cached_output) try std.Io.Dir.createDirPath(.cwd(), init.io, std.fs.path.dirname(absolute_output).?);
    // Unified compilation always hands selected executable ZGIR to the backend.
    if (stage == .compile) {
        const work_dir = try createWorkDir(init, zig_cache);
        defer std.Io.Dir.deleteTree(.cwd(), init.io, work_dir) catch {};
        const intermediate = try std.fs.path.join(allocator, &.{ work_dir, "executable.zgir.zig" });
        var optimization_args: std.ArrayList([]const u8) = .empty;
        try optimization_args.appendSlice(allocator, &.{ absolute_input, "-o", intermediate, "--zig", zig, "--zgc-root", absolute_root, "--cache-dir", cache_root, "-O", @tagName(optimize), "--selection-target", @tagName(selection_target) });
        if (bind_outputs) try optimization_args.append(allocator, "--bind-outputs");
        if (search_time_ns) |value| try optimization_args.appendSlice(allocator, &.{ "--search-time", try std.fmt.allocPrint(allocator, "{d}ns", .{value}) });
        if (frontier_index) |value| try optimization_args.appendSlice(allocator, &.{ "--frontier-index", try std.fmt.allocPrint(allocator, "{d}", .{value}) });
        if (max_executables) |value| try optimization_args.appendSlice(allocator, &.{ "--max-executables", try std.fmt.allocPrint(allocator, "{d}", .{value}) });
        if (max_composition_attempts) |value| try optimization_args.appendSlice(allocator, &.{ "--max-composition-attempts", try std.fmt.allocPrint(allocator, "{d}", .{value}) });
        for (imports.items) |item| try optimization_args.appendSlice(allocator, &.{ "--import", try std.fmt.allocPrint(allocator, "{s}={s}", .{ item.name, item.path }) });
        _ = try compileArtifact(init, optimization_args.items, stderr, .optimize, timings);
        var emission_args: std.ArrayList([]const u8) = .empty;
        try emission_args.appendSlice(allocator, &.{ intermediate, "-o", absolute_output, "--artifact", @tagName(artifact_kind), "--zig", zig, "--zgc-root", absolute_root, "--cache-dir", cache_root, "-O", @tagName(optimize) });
        if (target) |value| try emission_args.appendSlice(allocator, &.{ "--target", value });
        if (cpu) |value| try emission_args.appendSlice(allocator, &.{ "--cpu", value });
        return try compileArtifact(init, emission_args.items, stderr, .emit, timings);
    }

    // Semantic files are loaded by this process. Zig modules only need a
    // frontend exporter, whose output is independent of optimization options.
    if (stage == .optimize or (stage == .extract and is_zgir)) {
        var semantic_path = absolute_input;
        const work_dir = if (is_zgir) null else try createWorkDir(init, zig_cache);
        defer if (work_dir) |path| std.Io.Dir.deleteTree(.cwd(), init.io, path) catch {};
        if (work_dir) |path| {
            semantic_path = try std.fs.path.join(allocator, &.{ path, "semantic.zgir" });
            var extraction_args: std.ArrayList([]const u8) = .empty;
            try extraction_args.appendSlice(allocator, &.{ absolute_input, "-o", semantic_path, "--zig", zig, "--zgc-root", absolute_root, "--cache-dir", cache_root });
            for (imports.items) |item| try extraction_args.appendSlice(allocator, &.{ "--import", try std.fmt.allocPrint(allocator, "{s}={s}", .{ item.name, item.path }) });
            _ = try compileArtifact(init, extraction_args.items, stderr, .extract, timings);
        }
        const text = try std.Io.Dir.readFileAlloc(.cwd(), init.io, semantic_path, allocator, .unlimited);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        var line: usize = undefined;
        const document = zgc.semantic_zgir.parseWithLine(arena.allocator(), text, &line) catch |err| {
            if (err == error.OutOfMemory) return err;
            try stderr.print("{s}:{d}: malformed ZGIR\n", .{ semantic_path, line });
            return error.ReportedMalformedZgir;
        };
        var file = try std.Io.Dir.createFileAtomic(.cwd(), init.io, absolute_output, .{ .replace = true });
        defer file.deinit(init.io);
        var buffer: [16384]u8 = undefined;
        var writer = file.file.writer(init.io, &buffer);
        if (stage == .extract) {
            try zgc.semantic_zgir.write(&writer.interface, document);
        } else {
            var deadline: Deadline = .{ .io = init.io, .budget_ns = search_time_ns orelse 0 };
            const interrupt: zgc.compiler.Interrupt = .{ .context = &deadline, .requested = Deadline.expired };
            var result = try zgc.compiler.run(allocator, document, .{
                .outputs = if (bind_outputs) .bound else .owned,
                .selection = .{ .target = selection_target, .frontier_index = frontier_index },
                .search = .{ .max_executables = max_executables orelse search_defaults.max_executables, .max_composition_attempts = max_composition_attempts orelse search_defaults.max_composition_attempts, .interrupt = if (search_time_ns != null) &interrupt else null },
            });
            defer result.deinit(allocator);
            try zgc.executable_zgir.writeZig(&writer.interface, result.program);
            timings.candidates = result.candidates_evaluated;
            timings.composition_attempts = result.composition_attempts;
            timings.termination = @tagName(result.termination);
        }
        try writer.interface.flush();
        try file.replace(init.io);
        return absolute_output;
    }
    const definition_path = if (stage == .extract) absolute_input else try std.fs.path.join(allocator, &.{ absolute_root, "src", "artifact", "executable_zgir_backend.zig" });
    const graph_path: ?[]const u8 = if (stage == .emit) absolute_input else null;
    const artifact_root = if (stage == .extract) "semantic_zgir_exporter.zig" else switch (artifact_kind) {
        .shared, .static => "executable_abi.zig",
        .executable => "executable_runner.zig",
        .wasm => "wasm_executable_abi.zig",
    };
    const abi_path = try std.fs.path.join(allocator, &.{ absolute_root, "src", "artifact", artifact_root });
    const root_path = try std.fs.path.join(allocator, &.{ absolute_root, "src", "root.zig" });
    const inspect_path = try std.fs.path.join(allocator, &.{ absolute_root, "src", "zgc", "core", "inspect.zig" });
    const inspect_arg = try std.fmt.allocPrint(allocator, "-Mzgc_inspect_impl={s}", .{inspect_path});
    const optimize_arg = try std.fmt.allocPrint(allocator, "-O{s}", .{@tagName(optimize)});
    const root_arg = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{abi_path});
    const executable_arg = try std.fmt.allocPrint(allocator, "-Mexecutable={s}", .{definition_path});
    const zgc_arg = try std.fmt.allocPrint(allocator, "-Mzgc={s}", .{root_path});
    const work_dir = if (stage == .extract) try createWorkDir(init, zig_cache) else null;
    defer if (work_dir) |path| std.Io.Dir.deleteTree(.cwd(), init.io, path) catch {};
    const compiler_output = if (work_dir) |path|
        try std.fs.path.join(allocator, &.{ path, if (builtin.os.tag == .windows) "semantic-zgir-exporter.exe" else "semantic-zgir-exporter" })
    else
        absolute_output;
    const output_arg = try std.fmt.allocPrint(allocator, "-femit-bin={s}", .{compiler_output});
    var command: std.ArrayList([]const u8) = .empty;
    try command.appendSlice(allocator, &.{ zig, if (artifact_kind == .executable or artifact_kind == .wasm) "build-exe" else "build-lib", optimize_arg });
    if (artifact_kind == .shared) try command.append(allocator, "-dynamic");
    if (artifact_kind == .static) try command.append(allocator, "-static");
    if (artifact_kind == .wasm) {
        try command.appendSlice(allocator, &.{ "-fno-entry", "--export-memory" });
        for (wasm_exports) |name| {
            try command.append(allocator, try std.fmt.allocPrint(allocator, "--export={s}", .{name}));
        }
    }
    if (artifact_kind == .shared and target_os == .linux) {
        try command.append(allocator, try std.fmt.allocPrint(
            allocator,
            "-fsoname={s}",
            .{std.fs.path.basename(absolute_output)},
        ));
    }
    if (target) |value| {
        try command.appendSlice(allocator, &.{ "-target", value });
    }
    if (cpu) |value| {
        try command.appendSlice(allocator, &.{ "-mcpu", value });
    }
    try command.appendSlice(allocator, &.{ "--dep", "executable", "--dep", "zgc", root_arg, "--dep", "zgc" });
    if (graph_path != null) try command.appendSlice(allocator, &.{ "--dep", "graph" });
    if (graph_path == null) for (imports.items) |item| try command.appendSlice(allocator, &.{ "--dep", item.name });
    try command.appendSlice(allocator, &.{ executable_arg, "--dep", "zgc_inspect_impl", zgc_arg, inspect_arg });
    if (graph_path) |path| {
        try command.appendSlice(allocator, &.{ "--dep", "zgc" });
        for (imports.items) |item| try command.appendSlice(allocator, &.{ "--dep", item.name });
        try command.append(allocator, try std.fmt.allocPrint(allocator, "-Mgraph={s}", .{path}));
    }
    for (imports.items) |item| {
        const path = try std.fs.path.resolve(allocator, &.{ cwd, item.path });
        try command.append(allocator, try std.fmt.allocPrint(allocator, "-M{s}={s}", .{ item.name, path }));
    }
    try command.append(allocator, output_arg);

    if (stage == .emit) try std.Io.Dir.createDirPath(.cwd(), init.io, zig_cache);
    var environment = try init.environ_map.clone(allocator);
    defer environment.deinit();
    try environment.put("ZIG_LOCAL_CACHE_DIR", zig_cache);
    const result = try std.process.run(allocator, init.io, .{
        .argv = command.items,
        .environ_map = &environment,
        .stdout_limit = .limited(16 * 1024 * 1024),
        .stderr_limit = .limited(16 * 1024 * 1024),
    });
    if (result.stdout.len != 0) try stderr.writeAll(result.stdout);
    if (result.stderr.len != 0) try stderr.writeAll(result.stderr);
    switch (result.term) {
        .exited => |code| if (code != 0) return error.CompilerFailed,
        else => return error.CompilerFailed,
    }

    if (stage == .extract) {
        const exported = try std.process.run(allocator, init.io, .{
            .argv = &.{compiler_output},
            .stdout_limit = .limited(1024 * 1024 * 1024),
            .stderr_limit = .limited(16 * 1024 * 1024),
        });
        if (exported.stderr.len != 0) try stderr.writeAll(exported.stderr);
        switch (exported.term) {
            .exited => |code| if (code != 0) return error.StageExecutionFailed,
            else => return error.StageExecutionFailed,
        }
        var file = try std.Io.Dir.createFileAtomic(.cwd(), init.io, absolute_output, .{ .replace = true });
        defer file.deinit(init.io);
        try file.file.writeStreamingAll(init.io, exported.stdout);
        try file.replace(init.io);
    }

    return absolute_output;
}

fn createWorkDir(init: std.process.Init, cache: []const u8) ![]const u8 {
    const allocator = init.arena.allocator();
    try std.Io.Dir.createDirPath(.cwd(), init.io, cache);
    while (true) {
        var random: [16]u8 = undefined;
        init.io.random(&random);
        const suffix = std.fmt.bytesToHex(random, .lower);
        const path = try std.fs.path.join(allocator, &.{ cache, &suffix });
        std.Io.Dir.createDir(.cwd(), init.io, path, .default_dir) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        return path;
    }
}

fn parseDuration(text: []const u8) !u64 {
    const units = .{ .{ "ns", @as(f64, 1) }, .{ "us", @as(f64, 1_000) }, .{ "ms", @as(f64, 1_000_000) }, .{ "s", @as(f64, 1_000_000_000) } };
    inline for (units) |unit| {
        if (std.mem.endsWith(u8, text, unit[0])) {
            const number = try std.fmt.parseFloat(f64, text[0 .. text.len - unit[0].len]);
            const nanos = number * unit[1];
            if (!std.math.isFinite(nanos) or nanos < 0 or nanos >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return error.InvalidSearchTime;
            return @intFromFloat(nanos);
        }
    }
    return error.InvalidSearchTime;
}

fn zgirOutput(allocator: std.mem.Allocator, input: []const u8, stage: Stage) ![]const u8 {
    return std.fmt.allocPrint(allocator, "{s}.{s}", .{ inputStem(input), if (stage == .extract) "semantic.zgir" else "executable.zgir.zig" });
}

fn defaultOutput(allocator: std.mem.Allocator, input: []const u8, target_os: std.Target.Os.Tag, kind: ArtifactKind) ![]const u8 {
    const stem = inputStem(input);
    const suffix = switch (kind) {
        .shared => switch (target_os) {
            .windows => ".dll",
            .macos, .ios, .tvos, .watchos, .visionos => ".dylib",
            else => ".so",
        },
        .static => if (target_os == .windows) ".lib" else ".a",
        .executable => if (target_os == .windows) ".exe" else "",
        .wasm => ".wasm",
    };
    return std.fmt.allocPrint(allocator, "{s}{s}{s}", .{ if (kind == .static and target_os != .windows) "lib" else "", stem, suffix });
}

fn inputStem(input: []const u8) []const u8 {
    const basename = std.fs.path.basename(input);
    for ([_][]const u8{ ".semantic.zgir", ".executable.zgir.zig" }) |suffix| {
        if (std.mem.endsWith(u8, basename, suffix)) return basename[0 .. basename.len - suffix.len];
    }
    return basename[0 .. basename.len - std.fs.path.extension(basename).len];
}

fn validArtifactName(name: []const u8) bool {
    if (name.len == 0 or name[0] == '.') return false;
    for (name) |byte| {
        if (!std.ascii.isAlphanumeric(byte) and byte != '-' and byte != '_' and byte != '.') return false;
    }
    return true;
}

fn compileUsage(writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\usage: zgc compile <graph.zgir|definition.zig> [-o <artifact>] [options]
        \\       zgc extract <graph.zgir|definition.zig> [-o <model.semantic.zgir>]
        \\       zgc optimize <semantic.zgir|graph.zgir|definition.zig> [-o <model.executable.zgir.zig>]
        \\       zgc emit <model.executable.zgir.zig> [-o <artifact>] [emission options]
        \\
        \\options:
        \\  -o, --output <path>      output artifact path
        \\  --artifact <kind>        shared (host default), static, executable, or wasm (wasm32-freestanding default)
        \\  -O, --optimize <mode>   Debug, ReleaseSafe, ReleaseFast, or ReleaseSmall
        \\  --target <triple>        Zig compilation target
        \\  --cpu <model>            Zig CPU model and features (for example, cortex_m0plus)
        \\  --selection-target <name>  balanced, memory, fast, or small
        \\  --frontier-index <n>   select a retained executable by index
        \\  --max-executables <n>  cap searched schedules for ZGIR (default 128)
        \\  --max-composition-attempts <n>  cap local search branches (default 1024)
        \\  --search-time <duration>  optional search budget (for example, 100ms or 10s)
        \\  --zig <path>             Zig executable (default: zig from PATH)
        \\  --zgc-root <path>        ZGC source checkout
        \\  --cache-dir <path>       local Zig and graph cache (default: .zgc-cache)
        \\  --cache-output           emit under the artifact cache
        \\  --bind-outputs           require caller storage for every output (semantic ZGIR)
        \\  --name <name>            cached artifact filename stem
        \\  --import <name=path>     Zig module import (repeatable for .zig definitions)
        \\  --time                   report extraction, optimization, emission, and total time
        \\
    );
}

const Timings = struct {
    enabled: bool,
    extraction_ns: ?i96 = null,
    optimization_ns: ?i96 = null,
    emission_ns: ?i96 = null,
    candidates: usize = 0,
    composition_attempts: usize = 0,
    termination: []const u8 = "",

    fn finish(self: *Timings, io: std.Io, stage: Stage, started: ?i96, previous_extraction: i96) void {
        const start = started orelse return;
        const elapsed = std.Io.Clock.awake.now(io).nanoseconds - start;
        switch (stage) {
            .compile => {},
            .extract => self.extraction_ns = (self.extraction_ns orelse 0) + elapsed,
            // Optimization may first extract a Zig definition. Account for
            // that nested stage once, under extraction.
            .optimize => self.optimization_ns = (self.optimization_ns orelse 0) + elapsed -
                ((self.extraction_ns orelse 0) - previous_extraction),
            .emit => self.emission_ns = (self.emission_ns orelse 0) + elapsed,
        }
    }

    fn seconds(nanoseconds: i96) f64 {
        return @as(f64, @floatFromInt(nanoseconds)) / std.time.ns_per_s;
    }

    fn write(self: Timings, writer: *std.Io.Writer, total: i96) !void {
        if (self.extraction_ns) |elapsed| try writer.print("extraction: {d:.6} s\n", .{seconds(elapsed)});
        if (self.optimization_ns) |elapsed| try writer.print("optimization: {d:.6} s, {d} candidates, {d} composition attempts, {s}\n", .{
            seconds(elapsed), self.candidates, self.composition_attempts, self.termination,
        });
        if (self.emission_ns) |elapsed| try writer.print("emission: {d:.6} s\n", .{seconds(elapsed)});
        try writer.print("total: {d:.6} s\n", .{seconds(total)});
    }
};

fn isHelp(argument: []const u8) bool {
    return std.mem.eql(u8, argument, "help") or std.mem.eql(u8, argument, "-h") or std.mem.eql(u8, argument, "--help");
}

const Deadline = struct {
    io: std.Io,
    budget_ns: u64,
    start_ns: ?i96 = null,
    fn expired(context: *anyopaque) bool {
        const deadline: *@This() = @ptrCast(@alignCast(context));
        const now = std.Io.Clock.awake.now(deadline.io).nanoseconds;
        if (deadline.start_ns == null) deadline.start_ns = now;
        return now - deadline.start_ns.? >= deadline.budget_ns;
    }
};
