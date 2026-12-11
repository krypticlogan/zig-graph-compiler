const zgc = @import("zgc");
const graph = @import("classifier-graph.zig").Graph(zgc, @import("model_params"));
pub const batch_size = graph.batch_size;
pub const input_size = graph.input_size;
pub const hidden_size_1 = graph.hidden_size_1;
pub const hidden_size_2 = graph.hidden_size_2;
pub const output_size = graph.output_size;
pub const Sources = graph.Sources;

pub const Executable = @import("model_executable").Executable;

pub fn bindInput(runtime: *Executable.Runtime, input: *const [input_size]f32) void {
    // Binding supplies only runtime storage; its dtype and geometry were fixed
    // by the graph at build time.
    runtime.bindInput(.input, input) catch unreachable;
}
