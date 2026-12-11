const zgc = @import("zgc");
const graph = @import("life-graph.zig").Graph(zgc);
pub const width = graph.width;
pub const height = graph.height;
pub const cell_count = graph.cell_count;

pub const Executable = @import("model_executable").Executable;

pub fn step(runtime: *Executable.Runtime, world: *[cell_count]bool) void {
    // State remains outside the graph: bind the current generation, execute,
    // then feed the produced generation back into the application-owned buffer.
    runtime.bindInput(.world, world) catch unreachable;
    runtime.run();
    @memcpy(world, runtime.outputView(0).storage);
}
