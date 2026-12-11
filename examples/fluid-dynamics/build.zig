const std = @import("std");
const zgc = @import("zgc");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zgc_dep = b.dependency("zgc", .{
        .target = target,
        .optimize = optimize,
    });
    const zgc_mod = zgc_dep.module("zgc");
    var lbm_definition = zgc.Builder.init(b.allocator);
    @import("src/lbm-graph.zig").Graph(zgc.frontend).define(&lbm_definition);
    const lbm_graph = zgc.addGraph(b, zgc_dep, .{
        .name = "lbm",
        .semantic = lbm_definition.finish(),
        .target = target,
        .optimize = optimize,
    });
    const model_step = b.step("model", "Compile the D2Q9 graph");
    model_step.dependOn(&lbm_graph.optimize_step.step);

    const lbm_abi = b.createModule(.{
        .root_source_file = zgc_dep.path("src/artifact/executable_abi.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "executable", .module = lbm_graph.module },
            .{ .name = "zgc", .module = zgc_mod },
        },
    });
    const lbm_library = b.addLibrary(.{
        .name = "lbm-model",
        .linkage = .dynamic,
        .root_module = lbm_abi,
    });
    lbm_library.forceUndefinedSymbol(if (target.result.os.tag == .macos) "_zgc_runtime_run" else "zgc_runtime_run");
    const build_lbm_library = b.step("lbm-model", "Build the LBM shared library");
    build_lbm_library.dependOn(&b.addInstallArtifact(lbm_library, .{}).step);
    const raylib_dep = b.dependency("raylib_zig", .{
        .target = target,
        .optimize = optimize,
    });
    if (b.graph.needed_lazy_dependencies.count() != 0)
        return error.LazyDependencyNeeded;

    const raylib_mod = raylib_dep.module("raylib");
    const raylib_artifact = raylib_dep.artifact("raylib");

    const viewer = b.addExecutable(.{
        .name = "fluid_dynamics",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "model_executable", .module = lbm_graph.module },
                .{ .name = "zgc", .module = zgc_mod },
                .{ .name = "raylib", .module = raylib_mod },
            },
            .link_libc = true,
        }),
    });
    viewer.root_module.linkLibrary(raylib_artifact);
    b.installArtifact(viewer);
    const run = b.addRunArtifact(viewer);
    run.addPassthruArgs();
    run.step.dependOn(b.getInstallStep());
    b.step("run", "Run the D2Q9 fluid viewer").dependOn(&run.step);

    var free_surface_definition = zgc.Builder.init(b.allocator);
    @import("src/free-surface/graph.zig").Graph(zgc.frontend).define(&free_surface_definition);
    const free_surface_graph = zgc.addGraph(b, zgc_dep, .{
        .name = "free-surface",
        .semantic = free_surface_definition.finish(),
        .target = target,
        .optimize = optimize,
    });
    const free_surface_viewer = b.addExecutable(.{
        .name = "free_surface",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/free-surface/viewer.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "model_executable", .module = free_surface_graph.module },
                .{ .name = "zgc", .module = zgc_mod },
                .{ .name = "raylib", .module = raylib_mod },
            },
            .link_libc = true,
        }),
    });
    free_surface_viewer.root_module.linkLibrary(raylib_artifact);
    const install_experimental = b.addInstallArtifact(free_surface_viewer, .{});
    b.step("experimental-build", "Build the free-surface viewer").dependOn(&install_experimental.step);
    const experimental = b.addRunArtifact(free_surface_viewer);
    experimental.addPassthruArgs();
    experimental.step.dependOn(&install_experimental.step);
    b.step("experimental", "Run the free-surface viewer").dependOn(&experimental.step);
}
