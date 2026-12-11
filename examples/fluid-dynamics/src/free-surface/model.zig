const zgc = @import("zgc");
const graph = @import("graph.zig").Graph(zgc);
pub const H = graph.H;
pub const W = graph.W;
pub const Cell = graph.Cell;

pub const Executable = @import("model_executable").Executable;

/// Host-side initializer for a partially filled, stationary container.
/// Arrays are logical row-major. All perimeter cells are solid.
/// `waterline` is a continuous Y coordinate: cells at larger Y are submerged.
/// The one-cell fractional layer is the initial liquid/gas interface.
pub fn initialize(
    f: *[H * W * 9]f32,
    mass: *[H * W]f32,
    state: *[H * W]f32,
    waterline: f32,
) void {
    for (0..H) |y| {
        for (0..W) |x| {
            const idx = y * W + x;
            const wall = x == 0 or y == 0 or x == W - 1 or y == H - 1;
            const cell_top: f32 = @floatFromInt(y);
            const fraction = @max(0.0, @min(1.0, cell_top + 1.0 - waterline));
            state[idx] = if (wall) Cell.solid else if (fraction <= 0.0) Cell.gas else if (fraction >= 1.0) Cell.liquid else Cell.interface;
            mass[idx] = if (wall) 0.0 else fraction;
            for (graph.weights, 0..) |w, i| f[idx * 9 + i] = w;
        }
    }
}
