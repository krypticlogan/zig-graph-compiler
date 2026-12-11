const std = @import("std");
const zgc = @import("zgc");
const graph = @import("executable");

comptime {
    if (!@hasDecl(graph, "define"))
        @compileError("semantic ZGIR extraction requires 'pub fn define(builder: *zgc.Builder) void'");
}

pub fn main() !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var buffer: [16384]u8 = undefined;
    var output = std.Io.File.stdout().writer(io, &buffer);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var builder = zgc.Builder.init(arena.allocator());
    graph.define(&builder);
    const semantic = builder.finish();
    try semantic.validate();
    try zgc.semantic_zgir.write(&output.interface, semantic);
    try output.interface.flush();
}
