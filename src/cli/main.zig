const std = @import("std");
const build_options = @import("build_options");
const timing = @import("time.zig");
const Library = @import("library.zig").Library;
const compiler = @import("compiler.zig");

const Command = enum { inspect, cache, compile, extract, optimize, emit, time };

const CacheAction = enum { path, clear };
const CacheOption = enum { @"--cache-dir" };
const InspectSection = enum(u32) {
    all = 0,
    summary = 1,
    @"raw-graph" = 2,
    @"semantic-graph" = 3,
    executable = 4,
    representations = 5,
    tree = 6,
    @"memory-plan" = 7,
};
const TimeOption = enum { @"--runs", @"--warmup-ms", @"--warmup-iterations", @"--sample-ms", @"--iterations", @"--out" };

const HelpAlias = enum { help, @"-h", @"--help" };

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len == 2 and (std.mem.eql(u8, args[1], "--version") or
        std.mem.eql(u8, args[1], "-V") or std.mem.eql(u8, args[1], "version")))
    {
        var buffer: [128]u8 = undefined;
        var output = std.Io.File.stdout().writer(init.io, &buffer);
        try output.interface.print("zgc {s}\n", .{@import("zgc").version_string});
        try output.interface.flush();
        return;
    }

    var stderr_buffer: [4096]u8 = undefined;
    var stderr_writer = std.Io.File.stderr().writer(init.io, &stderr_buffer);
    const stderr = &stderr_writer.interface;
    defer stderr.flush() catch {};

    if (args.len < 2 or isHelp(args[1])) {
        try usage(stderr);
        return;
    }
    const command = std.meta.stringToEnum(Command, args[1]) orelse {
        try stderr.print("unknown command: {s}\n\n", .{args[1]});
        try usage(stderr);
        try stderr.flush();
        std.process.exit(2);
    };
    const result = switch (command) {
        .inspect => inspect(init, args[2..], stderr),
        .cache => cache(init, args[2..], stderr),
        .compile => compiler.run(init, args[2..], stderr, .compile),
        .extract => compiler.run(init, args[2..], stderr, .extract),
        .optimize => compiler.run(init, args[2..], stderr, .optimize),
        .emit => compiler.run(init, args[2..], stderr, .emit),
        .time => timeCommand(init, args[2..], stderr),
    };
    result catch |err| {
        if (err != error.ReportedMalformedZgir) try stderr.print("zgc {s} failed: {s}\n", .{ @tagName(command), @errorName(err) });
        try stderr.flush();
        std.process.exit(1);
    };
}

fn cache(init: std.process.Init, args: []const []const u8, stderr: *std.Io.Writer) !void {
    if (args.len == 1 and isHelp(args[0])) {
        try cacheUsage(stderr);
        return;
    }
    if (args.len == 0) {
        try cacheUsage(stderr);
        return error.MissingCacheAction;
    }
    var configured: ?[]const u8 = null;
    var index: usize = 1;
    while (index < args.len) : (index += 1) {
        if (std.meta.stringToEnum(CacheOption, args[index]) == null) return error.InvalidCacheOption;
        index += 1;
        if (index == args.len) return error.MissingCachePath;
        configured = args[index];
    }
    const path = try compiler.cachePath(init, configured);
    const action = std.meta.stringToEnum(CacheAction, args[0]) orelse {
        try cacheUsage(stderr);
        return error.InvalidCacheAction;
    };
    switch (action) {
        .path => {
            var stdout_buffer: [4096]u8 = undefined;
            var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
            try stdout_writer.interface.print("{s}\n", .{path});
            try stdout_writer.interface.flush();
        },
        .clear => {
            const cwd = try std.process.currentPathAlloc(init.io, init.arena.allocator());
            if (std.mem.eql(u8, path, cwd) or std.mem.eql(u8, path, std.fs.path.sep_str)) return error.UnsafeCachePath;
            if (init.environ_map.get("HOME")) |home| {
                if (std.mem.eql(u8, path, home)) return error.UnsafeCachePath;
            }
            try std.Io.Dir.deleteTree(.cwd(), init.io, path);
        },
    }
}

fn inspect(init: std.process.Init, args: []const []const u8, stderr: *std.Io.Writer) !void {
    if (args.len == 1 and isHelp(args[0])) {
        try inspectUsage(stderr);
        return;
    }
    if (args.len == 0 or args.len > 2) {
        try inspectUsage(stderr);
        return error.InvalidArguments;
    }
    const section = if (args.len == 2) std.meta.stringToEnum(InspectSection, args[1]) orelse {
        try inspectUsage(stderr);
        return error.InvalidInspectionSection;
    } else InspectSection.all;
    const allocator = init.arena.allocator();
    const cwd = try std.process.currentPathAlloc(init.io, allocator);
    const library_path = try std.fs.path.resolve(allocator, &.{ cwd, args[0] });
    var library = try Library.open(allocator, library_path);
    defer library.close();
    const abi_version = library.lookup(*const fn () callconv(.c) u32, "zgc_abi_version") orelse return error.NotZgcExecutable;
    if (abi_version() != build_options.abi_version) return error.IncompatibleAbiVersion;
    const render = library.lookup(*const fn (u32, ?[*]u8, usize, ?*usize) callconv(.c) c_int, "zgc_executable_inspect") orelse {
        try stderr.writeAll("this executable has no inspection export; use the zgc_inspectable_executable_abi build module\n");
        return error.InspectionUnavailable;
    };
    var required: usize = 0;
    if (render(@backingInt(section), null, 0, &required) != 0) return error.InspectionFailed;
    const bytes = try allocator.alloc(u8, required);
    if (render(@backingInt(section), bytes.ptr, bytes.len, &required) != 0) return error.InspectionFailed;
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try stdout_writer.interface.writeAll(bytes[0..required]);
    try stdout_writer.interface.flush();
}

fn timeCommand(init: std.process.Init, args: []const []const u8, stderr: *std.Io.Writer) !void {
    var options: timing.Options = .{};
    var input: ?[]const u8 = null;
    var json_path: ?[]const u8 = null;

    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (isHelp(arg)) {
            try timeUsage(stderr);
            return;
        }
        if (std.meta.stringToEnum(TimeOption, arg)) |option| {
            index += 1;
            if (index == args.len) return if (option == .@"--out") error.MissingOutputPath else error.MissingOptionValue;
            if (option == .@"--out") {
                json_path = args[index];
                continue;
            }
            const number = try std.fmt.parseInt(usize, args[index], 10);
            switch (option) {
                .@"--runs" => options.runs = number,
                .@"--warmup-ms" => options.warmup_ms = number,
                .@"--warmup-iterations" => options.warmup_iterations = number,
                .@"--sample-ms" => options.sample_ms = number,
                .@"--iterations" => options.iterations = number,
                .@"--out" => unreachable,
            }
        } else if (arg.len != 0 and arg[0] == '-') {
            return error.InvalidTimeOption;
        } else if (input == null) {
            input = arg;
        } else {
            return error.MultipleInputs;
        }
    }

    const source = input orelse {
        try timeUsage(stderr);
        return error.MissingInput;
    };
    if (std.mem.eql(u8, std.fs.path.extension(source), ".zgir")) return error.ExpectedExecutableLibrary;
    if (options.runs == 0 or (options.iterations == 0 and options.sample_ms == 0)) return error.InvalidTimingConfiguration;
    try timing.run(init, source, options, build_options.abi_version, json_path);
}

fn isHelp(arg: []const u8) bool {
    return std.meta.stringToEnum(HelpAlias, arg) != null;
}

fn usage(writer: *std.Io.Writer) !void {
    try writer.print("zgc {s}\n\n", .{@import("zgc").version_string});
    try writer.writeAll(
        \\usage: zgc <command> [options]
        \\
        \\commands:
        \\  compile    specialize a .zgir or Zig definition and emit an artifact
        \\  extract    extract a semantic ZGIR document
        \\  optimize   optimize semantic ZGIR into executable ZGIR
        \\  emit       materialize executable ZGIR without graph optimization
        \\  inspect    show metadata and graph representations from a shared library
        \\  time       measure a compiled executable runtime
        \\  cache      show or clear the compiler cache
        \\  version    show the ZGC version (also --version or -V)
        \\
        \\run 'zgc <command> --help' for command options
        \\
    );
}

fn cacheUsage(writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\usage: zgc cache <path|clear> [--cache-dir <path>]
        \\
    );
}

fn inspectUsage(writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\usage: zgc inspect <executable-library> [all|summary|raw-graph|semantic-graph|executable|representations|tree|memory-plan]
        \\
        \\The default section is all. Inspection loads the library but does not initialize or run the runtime.
        \\
    );
}

fn timeUsage(writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\usage: zgc time <executable-library> [options]
        \\
        \\timing options:
        \\  --runs <n>                 timed samples (default: 30)
        \\  --warmup-ms <n>            warmup duration (default: 2000)
        \\  --warmup-iterations <n>    fixed warmup iterations instead
        \\  --sample-ms <n>            target duration per sample (default: 250)
        \\  --iterations <n>           fixed iterations per sample instead
        \\  --out <path>               append a timing record to a JSON array
        \\
        \\Sources are initialized to zero. Setup is excluded from runtime samples.
        \\Compile .zgir files first with 'zgc compile'; use its --time flag to time compilation.
        \\
    );
}
