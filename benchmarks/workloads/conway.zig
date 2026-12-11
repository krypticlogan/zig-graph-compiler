const std = @import("std");
const dimensions = @import("benchmark_dimensions").Conway;
pub const Executable = @import("compiled_model").Executable;

const width = dimensions.width;
const height = dimensions.height;
const cell_count = width * height;

pub const ZgcBenchmark = struct {
    const Self = @This();
    pub const CompiledExecutable = Executable;

    pub const name = "graph/application/conway/120x88/zgc";
    pub const default_iterations = 100;
    pub const default_warmup_iterations = 10;
    pub const work_items_per_invocation: f64 = cell_count;
    pub const work_unit = "cells";
    pub const bytes_per_invocation: f64 = 2 * cell_count;

    runtime: Executable.Runtime,
    world: [cell_count]bool,

    pub fn init() Self {
        var result: Self = .{ .runtime = Executable.Runtime.init(), .world = undefined };
        initializeWorld(&result.world);
        return result;
    }

    pub fn prepare(self: *Self) !void {
        try self.runtime.bindInput(.world, &self.world);
    }

    pub fn validate(self: *Self) !void {
        self.runtime.run();
        var expected: [cell_count]bool = undefined;
        directStep(&self.world, &expected);
        if (!std.mem.eql(bool, &expected, self.runtime.outputView(0).storage)) return error.IncorrectResult;
    }

    pub fn run(self: *Self, iterations: usize) void {
        for (0..iterations) |_| {
            self.runtime.run();
            std.mem.doNotOptimizeAway(self.runtime.outputView(0).storage);
        }
    }
};

pub const DirectBenchmark = struct {
    const Self = @This();

    pub const name = "graph/application/conway/120x88/direct";
    pub const default_iterations = ZgcBenchmark.default_iterations;
    pub const default_warmup_iterations = ZgcBenchmark.default_warmup_iterations;
    pub const work_items_per_invocation = ZgcBenchmark.work_items_per_invocation;
    pub const work_unit = ZgcBenchmark.work_unit;
    pub const bytes_per_invocation = ZgcBenchmark.bytes_per_invocation;

    world: [cell_count]bool,
    output: [cell_count]bool,

    pub fn init() Self {
        var result: Self = undefined;
        initializeWorld(&result.world);
        return result;
    }

    pub fn validate(self: *Self) !void {
        directStep(&self.world, &self.output);
    }

    pub fn run(self: *Self, iterations: usize) void {
        for (0..iterations) |_| {
            directStep(&self.world, &self.output);
            std.mem.doNotOptimizeAway(&self.output);
        }
    }
};

fn initializeWorld(world: *[cell_count]bool) void {
    for (world, 0..) |*cell, index| {
        cell.* = ((index * 17 + index / width * 13) % 23) < 7;
    }
}

fn directStep(world: *const [cell_count]bool, output: *[cell_count]bool) void {
    @setRuntimeSafety(false);
    for (1..height - 1) |row| {
        const above = world[(row - 1) * width ..][0..width];
        const current = world[row * width ..][0..width];
        const below = world[(row + 1) * width ..][0..width];
        const result = output[row * width ..][0..width];
        for (1..width - 1) |column| {
            var neighbors: u8 = 0;
            neighbors += @intFromBool(above[column - 1]);
            neighbors += @intFromBool(above[column]);
            neighbors += @intFromBool(above[column + 1]);
            neighbors += @intFromBool(current[column - 1]);
            neighbors += @intFromBool(current[column + 1]);
            neighbors += @intFromBool(below[column - 1]);
            neighbors += @intFromBool(below[column]);
            neighbors += @intFromBool(below[column + 1]);
            result[column] = neighbors == 3 or (current[column] and neighbors == 2);
        }
    }
    for (0..width) |column| {
        stepBoundary(world, output, 0, column);
        stepBoundary(world, output, height - 1, column);
    }
    for (1..height - 1) |row| {
        stepBoundary(world, output, row, 0);
        stepBoundary(world, output, row, width - 1);
    }
}

fn stepBoundary(world: *const [cell_count]bool, output: *[cell_count]bool, row: usize, column: usize) void {
    var neighbors: u8 = 0;
    const row_start = if (row == 0) 0 else row - 1;
    const row_end = @min(row + 1, height - 1);
    const column_start = if (column == 0) 0 else column - 1;
    const column_end = @min(column + 1, width - 1);
    for (row_start..row_end + 1) |neighbor_row| {
        for (column_start..column_end + 1) |neighbor_column| {
            if ((neighbor_row != row or neighbor_column != column) and
                world[neighbor_row * width + neighbor_column]) neighbors += 1;
        }
    }
    const alive = world[row * width + column];
    output[row * width + column] = neighbors == 3 or (alive and neighbors == 2);
}
