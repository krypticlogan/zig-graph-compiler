const std = @import("std");
const zgc = @import("zgc_internal").api;

fn checkText(comptime text: []const u8) !void {
    @setEvalBranchQuota(10_000_000);
    const frontend = zgc.semantic_zgir.fromText(text);
    var input_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer input_arena.deinit();
    const expected = zgc.semantic_zgir.fromDefinition(frontend.definition, &frontend.source_configuration);
    const document = try zgc.semantic_zgir.parse(input_arena.allocator(), text);
    try std.testing.expectEqualDeep(expected, document);
    var serialized: std.Io.Writer.Allocating = .init(input_arena.allocator());
    try zgc.semantic_zgir.writeDefinition(&serialized.writer, frontend.definition, &frontend.source_configuration);
    const constants = try zgc.semantic_zgir.parse(input_arena.allocator(), serialized.written());
    try std.testing.expectEqualDeep(document, constants);
    var result = try zgc.compiler.run(std.testing.allocator, document, .{});
    defer result.deinit(std.testing.allocator);
    try result.program.validate();
}

test "semantic reader matches frontend shape, view and boundary normalization" {
    try checkText(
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
        \\%12 = concat([%11,%10], axis=-1)
        \\%13 = mean(%12, axes=[-1], keep_dims=true)
        \\%14 = broadcast_to(%13, shape=[3,6])
        \\%15 = windows(%14, sizes=[2], strides=null, dilations=null)
        \\outputs = [%15]
    );
    try checkText(
        \\zgir 1
        \\%0 = input(name="channels", dtype=f32, shape=[2,4], binding=owned)
        \\%1 = relu(%0)
        \\%2 = slice_loop(%1, axis=0, iterations=[iteration(offsets=[1], boundary=wrap),iteration(offsets=[-1], boundary=wrap)])
        \\outputs = [%2]
    );
}

test "frontends produce logical views before physical layout preparation" {
    const text =
        \\zgir 1
        \\%0 = input(name="input", dtype=f32, shape=[2,3], binding=owned)
        \\%1 = transpose(%0, axis_a=0, axis_b=1)
        \\%2 = flatten(%1, start_axis=0, end_axis=-1)
        \\outputs = [%2]
    ;
    const frontend = zgc.semantic_zgir.fromText(text);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const direct = zgc.semantic_zgir.fromDefinition(frontend.definition, &frontend.source_configuration);
    const parsed = try zgc.semantic_zgir.parse(arena.allocator(), text);
    try std.testing.expectEqualDeep(direct, parsed);
    var serialized: std.Io.Writer.Allocating = .init(arena.allocator());
    try zgc.semantic_zgir.writeDefinition(&serialized.writer, frontend.definition, &frontend.source_configuration);
    try std.testing.expect(std.mem.indexOf(u8, serialized.written(), "strides") == null);
    try std.testing.expect(std.mem.indexOf(u8, serialized.written(), "storage_tensor") == null);
    const roundtrip = try zgc.semantic_zgir.parse(arena.allocator(), serialized.written());
    try std.testing.expectEqualDeep(direct, roundtrip);
}

test "one optimizer accepts unrelated graph sizes and deep live chains" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for ([_]usize{ 1, 4096, 3 }) |count| {
        var text: std.Io.Writer.Allocating = .init(arena.allocator());
        try text.writer.writeAll("zgir 1\n%0 = input(name=\"input\", dtype=f32, shape=[4], binding=bound)\n");
        for (0..count) |index| try text.writer.print("%{d} = relu(%{d})\n", .{ index + 1, index });
        try text.writer.print("outputs = [%{d}]\n", .{count});
        const document = try zgc.semantic_zgir.parse(arena.allocator(), text.written());
        var result = try zgc.compiler.run(std.testing.allocator, document, .{ .search = .{ .max_executables = 1 } });
        defer result.deinit(std.testing.allocator);
        try result.program.validate();
        try std.testing.expectEqual(count, result.semantic_nodes);
        try std.testing.expectEqual(count, result.program.invocations.len);
        try std.testing.expectEqual(count + 1, result.program.tensors.len);
    }
}

test "selected executable owns names and data independently of its input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    const document = try zgc.semantic_zgir.parse(arena.allocator(),
        \\zgir 1
        \\%0 = input(name="user_input", dtype=f32, shape=[4], binding=bound)
        \\%1 = neg(%0)
        \\outputs = [%1]
    );
    var result = try zgc.compiler.run(std.testing.allocator, document, .{});
    arena.deinit();
    defer result.deinit(std.testing.allocator);
    try result.program.validate();
    try std.testing.expectEqualStrings("user_input", result.program.source_names[0]);
}
