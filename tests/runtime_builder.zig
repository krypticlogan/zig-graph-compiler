const std = @import("std");
const zgc = @import("zgc_internal").public_api;

fn affine(input: zgc.Expression, bias: zgc.Expression) zgc.Expression {
    return input.add(bias).relu();
}

test "runtime builder matches textual semantic ZGIR and owns operation attributes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var b = zgc.Builder.init(arena.allocator());
    const Sources = enum(usize) { input };
    var shape = [_]usize{ 2, 3 };
    const input = b.expr(b.sources(Sources).input(.input, .f32, &shape));
    shape[0] = 100;
    const zero = b.expr(b.scalar(.f32, 0));
    var before = [_]usize{ 1, 0 };
    const padded = input.pad(zero, .{ .before = &before, .after = &.{ 0, 1 } });
    before[0] = 99;
    const value = padded.transpose(-1, 0).slice(.{ .axis = 0, .start = 1 })
        .unsqueeze(-1).squeeze(-1).permute(&.{ 1, 0 }).contiguous()
        .flatten(.{}).reshape(&.{ 3, 3 }).shift(&.{ 1, -1 }, .{ .constant = zero.value });
    b.output(value.apply(affine, .{zero}).value);
    b.configureSources(Sources, &.{.{ .source = .input, .binding = .bound }});
    const document = b.finish();
    try document.validate();
    const parsed = try zgc.semantic_zgir.parse(arena.allocator(),
        \\zgir 1
        \\%0 = input(name="input", dtype=f32, shape=[2,3], binding=bound)
        \\%1 = scalar(dtype=f32, value=0)
        \\%2 = pad(%0, %1, before=[1,0], after=[0,1])
        \\%3 = transpose(%2, axis_a=-1, axis_b=0)
        \\%4 = slice(%3, axis=0, start=1, end=null, step=1)
        \\%5 = unsqueeze(%4, axis=-1)
        \\%6 = squeeze(%5, axis=-1)
        \\%7 = permute(%6, axes=[1,0])
        \\%8 = contiguous(%7)
        \\%9 = flatten(%8, start_axis=0, end_axis=-1)
        \\%10 = reshape(%9, shape=[3,3])
        \\%11 = shift(%10, offsets=[1,-1], boundary=constant, fill=%1)
        \\%12 = add(%11,%1)
        \\%13 = relu(%12)
        \\outputs = [%13]
    );
    try std.testing.expectEqualDeep(parsed, document);
    var encoded: std.Io.Writer.Allocating = .init(arena.allocator());
    try zgc.semantic_zgir.write(&encoded.writer, document);
    const roundtrip = try zgc.semantic_zgir.parse(arena.allocator(), encoded.written());
    try std.testing.expectEqualDeep(document, roundtrip);
    var result = try zgc.compiler.run(std.testing.allocator, roundtrip, .{});
    defer result.deinit(std.testing.allocator);
    try result.program.validate();
}

test "runtime sources preserve sparse keys and copy embedded data" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var b = zgc.Builder.init(arena.allocator());
    const Sources = enum(usize) { input = 2, weights = 7 };
    const sources = b.sources(Sources);
    const input = sources.input(.input, .f32, &.{ 2, 2 });
    const weights = sources.parameter(.weights, .f32, &.{ 2, 2 });
    b.output(b.matmul(input, weights));
    var data = [_]f32{ 1, 2, 3, 4 };
    b.configureSources(Sources, &.{
        .{ .source = .input, .binding = .bound },
        .{ .source = .weights, .binding = zgc.memory.Source.embed(std.mem.sliceAsBytes(&data)) },
    });
    data[0] = 99;
    const document = b.finish();
    try document.validate();
    try std.testing.expectEqual(2, document.graph.source_ct);
    try std.testing.expectEqual(8, document.graph.sources.len);
    try std.testing.expect(document.graph.sources[0] == null);
    try std.testing.expectEqualStrings("weights", document.source_names[7]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), document.source_bindings[7].embedded.bytes);
    var result = try zgc.compiler.run(std.testing.allocator, document, .{});
    defer result.deinit(std.testing.allocator);
    try result.program.validate();
}

test "runtime builders grow independently and can interleave" {
    var first_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer first_arena.deinit();
    var second_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer second_arena.deinit();
    var first = zgc.Builder.init(first_arena.allocator());
    var second = zgc.Builder.init(second_arena.allocator());
    const Sources = enum(usize) { input };
    var value = first.sources(Sources).input(.input, .f32, &.{4});
    const other = second.sources(Sources).input(.input, .f32, &.{ 2, 3, 4 });
    for (0..4096) |_| {
        value = first.relu(value);
        _ = second.scalar(.f32, 1);
    }
    first.output(value);
    second.output(second.sum(other, .{}));
    try first.finish().validate();
    try second.finish().validate();
    try std.testing.expectEqual(4096, first.finish().graph.node_ct);
    try std.testing.expectEqual(1, second.finish().graph.node_ct);
}

test "neural network extensions construct runtime graphs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var b = zgc.Builder.init(arena.allocator());
    const Sources = enum(usize) { input, weights, bias };
    const Dense = zgc.ext.nn.Dense(Sources);
    const Network = zgc.ext.nn.Sequential(&[_]Dense{.{
        .weights = .weights,
        .bias = .bias,
        .output_size = 3,
        .activation = .softmax,
        .weight_layout = .output_input,
    }});
    const input = b.sources(Sources).input(.input, .f32, &.{ 2, 4 });
    b.output(Network.apply(&b, input));
    const graph = b.finish();
    try graph.validate();
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, graph.graph.tensors[graph.graph.outputs[0]].shape.slice());
}

test "image extension accepts runtime dimensions" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var b = zgc.Builder.init(arena.allocator());
    const value = zgc.ext.img.input(&b, enum(usize) { image }, .image, .f32, .{
        .batch = 1,
        .height = 3,
        .width = 4,
        .channels = 2,
    });
    b.output(value);
    try b.finish().validate();
    try std.testing.expectEqualSlices(usize, &.{ 1, 3, 4, 2 }, value.shape.slice());
}

test "semantic ZGIR rejects inconsistent shape and source records" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var builder = zgc.Builder.init(arena.allocator());
    const input = builder.sources(enum(usize) { input }).input(.input, .f32, &.{4});
    builder.output(input);
    var document = builder.finish();

    var tensors = [_]zgc.semantic_zgir.TensorInfo{document.graph.tensors[0]};
    document.graph.tensors = &tensors;
    tensors[0].shape.rank = 0;
    try std.testing.expectError(error.InvalidTensorGeometry, document.validate());

    tensors[0].shape.rank = 1;
    document.graph.source_ct = 0;
    try std.testing.expectError(error.InvalidSourceTable, document.validate());
}
