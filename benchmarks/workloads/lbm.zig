const std = @import("std");
const dimensions = @import("benchmark_dimensions").Lbm;
const Executable = @import("compiled_model").Executable;

const H = dimensions.H;
const W = dimensions.W;

fn directLbmStep(
    comptime DirectHeight: usize,
    comptime DirectWidth: usize,
    src: *const [DirectHeight * DirectWidth * 9]f32,
    dst: *[DirectHeight * DirectWidth * 9]f32,
    omega: f32,
) void {
    @setRuntimeSafety(false);

    const f = src;
    const out = dst;

    for (0..DirectHeight) |y| {
        for (0..DirectWidth) |x| {
            const base = (y * DirectWidth + x) * 9;

            // ---------------------------------------------------------
            // Load the complete D2Q9 state for this lattice cell.
            // ---------------------------------------------------------

            const f0 = f[base + 0];
            const f1 = f[base + 1];
            const f2 = f[base + 2];
            const f3 = f[base + 3];
            const f4 = f[base + 4];
            const f5 = f[base + 5];
            const f6 = f[base + 6];
            const f7 = f[base + 7];
            const f8 = f[base + 8];

            // ---------------------------------------------------------
            // Macroscopic quantities.
            //
            // Directions:
            //
            //   6 2 5
            //    \|/
            //   3 0 1
            //    /|\
            //   7 4 8
            //
            // cx = { 0, 1, 0,-1, 0, 1,-1,-1, 1 }
            // cy = { 0, 0, 1, 0,-1, 1, 1,-1,-1 }
            // ---------------------------------------------------------

            const rho =
                f0 + f1 + f2 +
                f3 + f4 + f5 +
                f6 + f7 + f8;

            const inv_rho = 1.0 / rho;

            const jx =
                f1 - f3 +
                f5 - f6 -
                f7 + f8;

            const jy =
                f2 - f4 +
                f5 + f6 -
                f7 - f8;

            const ux = jx * inv_rho;
            const uy = jy * inv_rho;

            const u_sq = ux * ux + uy * uy;

            // Common equilibrium component:
            //
            // feq_i = w_i * rho *
            //          (1 + 3 eu + 4.5 eu² - 1.5 u²)
            const common = 1.0 - 1.5 * u_sq;

            // ---------------------------------------------------------
            // Equilibrium + BGK collision.
            //
            // Instead of creating:
            //
            // eu
            // eu²
            // polynomial
            // feq
            // delta
            // post_collision
            //
            // as separate tensors, everything remains scalar/local.
            // ---------------------------------------------------------

            const feq0 =
                (4.0 / 9.0) *
                rho *
                common;

            const eu1 = ux;
            const feq1 =
                (1.0 / 9.0) *
                rho *
                (common + 3.0 * eu1 + 4.5 * eu1 * eu1);

            const eu2 = uy;
            const feq2 =
                (1.0 / 9.0) *
                rho *
                (common + 3.0 * eu2 + 4.5 * eu2 * eu2);

            const eu3 = -ux;
            const feq3 =
                (1.0 / 9.0) *
                rho *
                (common + 3.0 * eu3 + 4.5 * eu3 * eu3);

            const eu4 = -uy;
            const feq4 =
                (1.0 / 9.0) *
                rho *
                (common + 3.0 * eu4 + 4.5 * eu4 * eu4);

            const eu5 = ux + uy;
            const feq5 =
                (1.0 / 36.0) *
                rho *
                (common + 3.0 * eu5 + 4.5 * eu5 * eu5);

            const eu6 = -ux + uy;
            const feq6 =
                (1.0 / 36.0) *
                rho *
                (common + 3.0 * eu6 + 4.5 * eu6 * eu6);

            const eu7 = -ux - uy;
            const feq7 =
                (1.0 / 36.0) *
                rho *
                (common + 3.0 * eu7 + 4.5 * eu7 * eu7);

            const eu8 = ux - uy;
            const feq8 =
                (1.0 / 36.0) *
                rho *
                (common + 3.0 * eu8 + 4.5 * eu8 * eu8);

            const p0 = f0 + omega * (feq0 - f0);
            const p1 = f1 + omega * (feq1 - f1);
            const p2 = f2 + omega * (feq2 - f2);
            const p3 = f3 + omega * (feq3 - f3);
            const p4 = f4 + omega * (feq4 - f4);
            const p5 = f5 + omega * (feq5 - f5);
            const p6 = f6 + omega * (feq6 - f6);
            const p7 = f7 + omega * (feq7 - f7);
            const p8 = f8 + omega * (feq8 - f8);

            // ---------------------------------------------------------
            // Streaming.
            //
            // Push each post-collision population directly into its
            // destination cell in dst.
            //
            // There is no separate shift/roll pass.
            // ---------------------------------------------------------

            out[(y * DirectWidth + x) * 9 + 0] = p0;

            if (x + 1 < DirectWidth) out[(y * DirectWidth + x + 1) * 9 + 1] = p1 else out[base + 3] = p1;
            if (y + 1 < DirectHeight) out[((y + 1) * DirectWidth + x) * 9 + 2] = p2 else out[base + 4] = p2;
            if (x > 0) out[(y * DirectWidth + x - 1) * 9 + 3] = p3 else out[base + 1] = p3;
            if (y > 0) out[((y - 1) * DirectWidth + x) * 9 + 4] = p4 else out[base + 2] = p4;

            if (x + 1 < DirectWidth and y + 1 < DirectHeight) out[((y + 1) * DirectWidth + x + 1) * 9 + 5] = p5 else out[base + 7] = p5;
            if (x > 0 and y + 1 < DirectHeight) out[((y + 1) * DirectWidth + x - 1) * 9 + 6] = p6 else out[base + 8] = p6;
            if (x > 0 and y > 0) out[((y - 1) * DirectWidth + x - 1) * 9 + 7] = p7 else out[base + 5] = p7;
            if (x + 1 < DirectWidth and y > 0) out[((y - 1) * DirectWidth + x + 1) * 9 + 8] = p8 else out[base + 6] = p8;
        }
    }
}

const cell_count = H * W;
const population_count = cell_count * 9;
const fluid_weights = [9]f32{
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
};
const cx_values = [9]f32{ 0, 1, 0, -1, 0, 1, -1, -1, 1 };
const cy_values = [9]f32{ 0, 0, 1, 0, -1, 1, 1, -1, -1 };

var zgc_runtime = Executable.Runtime.init();
var zgc_populations: [population_count]f32 = undefined;
var direct_populations: [population_count]f32 = undefined;
var direct_output: [population_count]f32 = undefined;

pub const ZgcBenchmark = struct {
    pub const CompiledExecutable = Executable;

    pub const name = "graph/application/lbm-d2q9/180x320/zgc";
    pub const default_iterations = 1;
    pub const default_warmup_iterations = 1;
    pub const work_items_per_invocation: f64 = cell_count;
    pub const work_unit = "cells";
    pub const bytes_per_invocation: f64 = 2 * @sizeOf(f32) * population_count;

    pub fn init() ZgcBenchmark {
        zgc_runtime = Executable.Runtime.init();
        initializePopulations(&zgc_populations);
        zgc_runtime.copyInput(.f, &zgc_populations) catch unreachable;
        zgc_runtime.copyInput(.omega, &.{1.0}) catch unreachable;
        zgc_runtime.copySource(.cx, &cx_values) catch unreachable;
        zgc_runtime.copySource(.cy, &cy_values) catch unreachable;
        zgc_runtime.copySource(.weights, &fluid_weights) catch unreachable;
        return .{};
    }

    pub fn validate(_: *ZgcBenchmark) !void {
        zgc_runtime.run();
        const rest_population = zgc_runtime.outputView(0).get(.{ H / 2, W / 2, 0 });
        if (!std.math.isFinite(rest_population) or
            !std.math.approxEqAbs(f32, rest_population, fluid_weights[0], 1e-5))
        {
            return error.IncorrectResult;
        }
    }

    pub fn run(_: *ZgcBenchmark, iterations: usize) void {
        for (0..iterations) |_| {
            zgc_runtime.run();
            std.mem.doNotOptimizeAway(zgc_runtime.outputView(0).storage);
        }
    }
};

pub const DirectBenchmark = struct {
    pub const name = "graph/application/lbm-d2q9/180x320/direct";
    pub const default_iterations = ZgcBenchmark.default_iterations;
    pub const default_warmup_iterations = ZgcBenchmark.default_warmup_iterations;
    pub const work_items_per_invocation = ZgcBenchmark.work_items_per_invocation;
    pub const work_unit = ZgcBenchmark.work_unit;
    pub const bytes_per_invocation = ZgcBenchmark.bytes_per_invocation;

    pub fn init() DirectBenchmark {
        initializePopulations(&direct_populations);
        return .{};
    }

    pub fn validate(_: *DirectBenchmark) !void {
        directLbmStep(H, W, &direct_populations, &direct_output, 1.0);
        const rest_population = direct_output[((H / 2) * W + W / 2) * 9];
        if (!std.math.isFinite(rest_population) or
            !std.math.approxEqAbs(f32, rest_population, fluid_weights[0], 1e-5))
        {
            return error.IncorrectResult;
        }
    }

    pub fn run(_: *DirectBenchmark, iterations: usize) void {
        for (0..iterations) |_| {
            directLbmStep(H, W, &direct_populations, &direct_output, 1.0);
            std.mem.doNotOptimizeAway(&direct_output);
        }
    }
};

fn initializePopulations(populations: *[population_count]f32) void {
    for (0..cell_count) |cell| {
        for (fluid_weights, 0..) |weight, direction| {
            populations[cell * 9 + direction] = weight;
        }
    }
}
