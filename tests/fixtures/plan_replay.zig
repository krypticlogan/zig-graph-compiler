//! This compilation receives only the generated plan module. It has no import
//! of the original definition or the optimizer's selected candidate.
const std = @import("std");
const Executable = @import("executable_zgir").Executable;
const zgc = @import("zgc");

test "serialized plan independently reconstructs executable ABI and results" {
    try std.testing.expectEqualStrings("input", @tagName(Executable.SourceKeyType.input));
    try std.testing.expectEqual(@as(usize, 1), @backingInt(Executable.SourceKeyType.weights));
    const Api = zgc.artifact.ABI.Adapter(Executable);
    var storage: [@sizeOf(Executable.Runtime)]u8 align(@alignOf(Executable.Runtime)) = undefined;
    try std.testing.expectEqual(.ok, Api.runtimeInit(&storage, storage.len));
    const input = [_]f32{ -1, 2, 3, -4 };
    var first: [4]f32 = undefined;
    var second: [2]f32 = undefined;
    try std.testing.expectEqual(.ok, Api.runtimeBindSource(&storage, 0, &input, @sizeOf(@TypeOf(input))));
    try std.testing.expectEqual(.ok, Api.runtimeBindOutput(&storage, 0, &first, @sizeOf(@TypeOf(first))));
    try std.testing.expectEqual(.ok, Api.runtimeBindOutput(&storage, 1, &second, @sizeOf(@TypeOf(second))));
    try std.testing.expectEqual(.ok, Api.runtimeRun(&storage));
    try std.testing.expectEqualSlices(f32, &.{ 0, 6, 7, 0 }, &first);
    try std.testing.expectEqualSlices(f32, &.{ 3, -3 }, &second);
}
