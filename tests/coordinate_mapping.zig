const std = @import("std");
const internal = @import("zgc_internal");
const Graph = internal.Graph;
const Tensor = internal.api.Tensor;
const Op = internal.Op;
const Coordinates = internal.analysis.coordinates;

test "logical pull maps preserve shift, slice, concat order and constant fill" {
    const capacity: Graph.Capacity = .{
        .max_nodes = 3,
        .max_input_refs = 4,
        .max_tensors = 4,
        .max_outputs = 1,
        .max_sources = 1,
        .max_rank = 1,
    };
    const G = Graph.Graph(capacity, Op);
    const Shape = Tensor.Shape(1);
    const Layout = Tensor.Layout(1);
    const graph: G = comptime blk: {
        var g: G = .init();
        const full = Shape.init(&.{4});
        const half = Shape.init(&.{2});
        _ = g.insertTensor(.{ .dtype = .f32, .shape = full, .layout = Layout.contiguous(full), .storage_tensor = 0, .origin = .{ .source = 0 } });
        _ = g.insertTensor(.{ .dtype = .f32, .shape = full, .layout = Layout.contiguous(full), .storage_tensor = 1, .origin = .{ .node = 0 } });
        var sliced_layout = Layout.contiguous(half);
        sliced_layout.offset = 1;
        _ = g.insertTensor(.{ .dtype = .f32, .shape = half, .layout = sliced_layout, .storage_tensor = 1, .origin = .{ .node = 1 } });
        _ = g.insertTensor(.{ .dtype = .f32, .shape = full, .layout = Layout.contiguous(full), .storage_tensor = 3, .origin = .{ .node = 2 } });
        g.insertRef(0);
        g.insertNode(.{ .op = .{ .compute = .{ .shift = .{ .offsets = &.{1}, .boundary = .edge } } }, .input_start = 0, .input_count = 1, .result = 1 });
        g.insertRef(1);
        g.insertNode(.{ .op = .{ .view = .{ .slice = .{ .axis = 0, .start = 1, .length = 2, .step = 1 } } }, .input_start = 1, .input_count = 1, .result = 2 });
        g.insertRef(2);
        g.insertRef(2);
        g.insertNode(.{ .op = .{ .compute = .{ .concat = .{ .axis = 0 } } }, .input_start = 2, .input_count = 2, .result = 3 });
        g.insertOutput(3);
        break :blk g;
    };
    const facts = comptime Coordinates.Analysis(capacity).analyze(graph);
    try std.testing.expectEqual(@as(usize, 3), facts.count);
    const shifted_map = comptime facts.forNode(0).?.*;
    const shifted = shifted_map.resolve(.{0}).?;
    try std.testing.expectEqual(@as(usize, 0), shifted.tensor);
    try std.testing.expectEqual(@as(usize, 0), shifted.coordinates[0]);
    const sliced_map = comptime facts.forNode(1).?.*;
    const sliced = sliced_map.resolve(.{0}).?;
    try std.testing.expectEqual(@as(usize, 1), sliced.tensor);
    try std.testing.expectEqual(@as(usize, 1), sliced.coordinates[0]);
    const concatenated_map = comptime facts.forNode(2).?.*;
    const concatenated = concatenated_map.resolve(.{3}).?;
    try std.testing.expectEqual(@as(usize, 2), concatenated.tensor);
    try std.testing.expectEqual(@as(usize, 1), concatenated.coordinates[0]);

    const Map = Coordinates.Mapping(1);
    const fill_map: Map = .{
        .shape = &.{4},
        .cases = &.{.{
            .input = 0,
            .coordinates = &.{.{ .shift = .{ .dimension = 0, .extent = 4, .offset = 1, .boundary = .constant } }},
        }},
        .fallback = 4,
    };
    const fill = fill_map.resolve(.{0}).?;
    try std.testing.expectEqual(@as(usize, 4), fill.tensor);
    try std.testing.expectEqual(@as(usize, 0), fill.rank);
}

test "pointwise input access represents broadcasting without changing value expressions" {
    const capacity: Graph.Capacity = .{
        .max_nodes = 1,
        .max_input_refs = 1,
        .max_tensors = 1,
        .max_outputs = 1,
        .max_sources = 1,
        .max_rank = 2,
    };
    const Shape = Tensor.Shape(2);
    const Mapper = Coordinates.Mapper(capacity);
    const access = comptime Mapper.pointwiseInput(Shape.init(&.{ 2, 3 }), Shape.init(&.{ 1, 3 }), 7).?;
    const resolved = access.resolve(.{ 1, 2 }).?;
    try std.testing.expectEqual(@as(usize, 7), resolved.tensor);
    try std.testing.expectEqual(@as(usize, 0), resolved.coordinates[0]);
    try std.testing.expectEqual(@as(usize, 2), resolved.coordinates[1]);
    try std.testing.expect((comptime Mapper.pointwiseInput(Shape.init(&.{ 2, 3 }), Shape.init(&.{ 2, 2 }), 7)) == null);
}
