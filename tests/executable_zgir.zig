const std = @import("std");
const zgc = @import("zgc_internal").api;
const IR = zgc.executable_zgir;

const Sources = enum(usize) { input, weights };
const definition = blk: {
    var b = zgc.DefinitionBuilder.init();
    const sources = b.sources(Sources);
    const input = sources.input(.input, .f32, &.{ 2, 2 });
    const weights = sources.parameter(.weights, .f32, &.{ 2, 2 });
    const product = b.matmul(input, weights);
    b.output(b.relu(b.add(product, b.scalar(.f32, 1))));
    b.output(b.sum(product, .{ .axes = &.{1} }));
    break :blk b.finish();
};

test "selected executable plan independently materializes kernels and storage" {
    const Original = definition.executable();
    const plan = comptime IR.capture(Original);
    const Replayed = zgc.materialize(Sources, plan);
    try plan.validate();
    try std.testing.expectEqual(Original.structural_fingerprint, Replayed.structural_fingerprint);
    try std.testing.expectEqual(Original.memory_plan.byte_count, Replayed.memory_plan.byte_count);
    try std.testing.expectEqual(Original.memory_plan.alignment, Replayed.memory_plan.alignment);
    try std.testing.expectEqualSlices(?usize, &Original.output_plan.root_output_indices, &Replayed.output_plan.root_output_indices);
    try std.testing.expectEqual(@sizeOf(Original.Runtime), @sizeOf(Replayed.Runtime));
    var original = Original.Runtime.init();
    var replayed = Replayed.Runtime.init();
    try original.copyInput(.input, &.{ -1, 2, 3, -4 });
    try replayed.copyInput(.input, &.{ -1, 2, 3, -4 });
    try original.copySource(.weights, &.{ 2, 1, 0, 3 });
    try replayed.copySource(.weights, &.{ 2, 1, 0, 3 });
    original.run();
    replayed.run();
    inline for (0..2) |output| {
        const expected = original.outputView(output);
        const actual = replayed.outputView(output);
        for (0..expected.len()) |index| try std.testing.expectEqual(expected.storage[expected.elementOffsetFromLinear(index)], actual.storage[actual.elementOffsetFromLinear(index)]);
    }
}

test "selected executable plan preserves bound IO and embedded parameters" {
    const bytes = comptime std.mem.sliceAsBytes(&[_]f32{ 2, 1, 0, 3 });
    const Original = definition.executableWith(.{
        .sources = &.{
            .{ .source = .input, .binding = .bound },
            .{ .source = .weights, .binding = zgc.memory.Source.embed(bytes) },
        },
        .outputs = .bound,
    });
    const Replayed = zgc.materialize(Sources, Original.executable_zgir);
    var runtime = Replayed.Runtime.init();
    try runtime.bindInput(.input, &.{ -1, 2, 3, -4 });
    var first: [4]f32 = undefined;
    var second: [2]f32 = undefined;
    try runtime.bindOutput(0, &first);
    try runtime.bindOutput(1, &second);
    runtime.run();
    try std.testing.expectEqualSlices(f32, &.{ 0, 6, 7, 0 }, &first);
    try std.testing.expectEqualSlices(f32, &.{ 3, -3 }, &second);
    const Abi = zgc.artifact.ABI.Adapter(Replayed);
    try std.testing.expectEqual(Original.structural_fingerprint, Abi.executableStructuralFingerprint());
}

test "runtime plan validation rejects incompatible and malformed metadata" {
    const Original = definition.executable();
    var plan = Original.executable_zgir;
    plan.version += 1;
    try std.testing.expectError(error.UnsupportedPlanVersion, plan.validate());
    plan = Original.executable_zgir;
    plan.materialized = &.{};
    try std.testing.expectError(error.InvalidPlanLength, plan.validate());
    plan = Original.executable_zgir;
    plan.outputs = &.{plan.tensors.len};
    try std.testing.expectError(error.InvalidReference, plan.validate());
    plan = Original.executable_zgir;
    plan.storage.alignment = 3;
    try std.testing.expectError(error.InvalidStorage, plan.validate());
}
