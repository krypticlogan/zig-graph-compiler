const std = @import("std");

pub fn define(b: anytype) void {
    const sources = b.sources(enum(usize) { input, weights });
    const input = sources.input(.input, .f32, &.{ 2, 2 });
    const weights = sources.parameter(.weights, .f32, &.{ 2, 2 });
    const product = b.matmul(input, weights);
    b.output(b.relu(b.add(product, b.scalar(.f32, 1))));
    b.output(b.sum(product, .{ .axes = &.{1} }));
    b.configureSources(enum(usize) { input, weights }, &.{
        .{ .source = .input, .binding = .bound },
        .{ .source = .weights, .binding = .{ .embedded = .{ .bytes = std.mem.sliceAsBytes(&[_]f32{ 2, 1, 0, 3 }), .order = .logical } } },
    });
}
