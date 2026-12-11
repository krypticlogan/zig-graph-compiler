const std = @import("std");
const Dtype = @import("storage/dtype.zig").Dtype;

/// Return the rank carried by either a counting-pass value (`rank`) or a
/// materialized graph value (`shape.rank`).
pub fn rankOf(value: anytype) usize {
    const Value = @TypeOf(value);
    if (@hasField(Value, "rank")) return value.rank;
    if (@hasField(Value, "shape")) return value.shape.rank;
    if (@inComptime()) @compileError("graph validation requires values with rank metadata") else @panic("invalid tensor operation");
}

pub fn inputCountIs(inputs: anytype, expected: usize) bool {
    return inputs.len == expected;
}

pub fn ranksAre(inputs: anytype, expected: []const usize) bool {
    if (inputs.len != expected.len) return false;
    for (expected, 0..) |rank, index| {
        if (rankOf(inputs[index]) != rank) return false;
    }
    return true;
}

pub fn ranksMatch(inputs: anytype) bool {
    if (inputs.len < 2) return true;
    const first_rank = rankOf(inputs[0]);
    for (inputs[1..]) |input| {
        if (rankOf(input) != first_rank) return false;
    }
    return true;
}

pub fn dtypesMatch(inputs: anytype) bool {
    if (inputs.len < 2) return true;
    const first_dtype = inputs[0].dtype;
    for (inputs[1..]) |input| {
        if (input.dtype != first_dtype) return false;
    }
    return true;
}

pub fn dtypeIs(value: anytype, expected: Dtype) bool {
    return value.dtype == expected;
}

pub fn dtypeKindIs(value: anytype, expected: Dtype.Kind) bool {
    return value.dtype.kind() == expected;
}

pub fn dtypeIsNumeric(value: anytype) bool {
    return value.dtype.kind() != .boolean;
}

pub fn shapesMatch(lhs: anytype, rhs: anytype) bool {
    return std.mem.eql(usize, lhs.shape.slice(), rhs.shape.slice());
}

pub fn extentsBroadcast(lhs_extent: usize, rhs_extent: usize) bool {
    return lhs_extent == rhs_extent or lhs_extent == 1 or rhs_extent == 1;
}

pub fn shapesBroadcast(lhs: anytype, rhs: anytype) bool {
    const lhs_shape = lhs.shape.slice();
    const rhs_shape = rhs.shape.slice();
    const aligned_rank = @min(lhs_shape.len, rhs_shape.len);

    for (0..aligned_rank) |axis_from_end| {
        const lhs_extent = lhs_shape[lhs_shape.len - 1 - axis_from_end];
        const rhs_extent = rhs_shape[rhs_shape.len - 1 - axis_from_end];
        if (!extentsBroadcast(lhs_extent, rhs_extent)) return false;
    }
    return true;
}

pub fn reductionAxesAreValid(value: anytype, axes: u64) bool {
    const rank = rankOf(value);
    if (axes == 0 or rank > 64) return false;
    if (rank == 64) return true;
    return axes < (@as(u64, 1) << @intCast(rank));
}

pub fn extentsMatch(
    lhs: anytype,
    lhs_axis: usize,
    rhs: anytype,
    rhs_axis: usize,
) bool {
    if (lhs_axis >= rankOf(lhs) or rhs_axis >= rankOf(rhs)) return false;
    return lhs.shape.at(lhs_axis) == rhs.shape.at(rhs_axis);
}

pub fn axisIsValid(value: anytype, axis: i8) bool {
    if (axis < 0) return false;
    return @as(usize, @intCast(axis)) < rankOf(value);
}

pub fn requireInputCount(
    operation: []const u8,
    inputs: anytype,
    expected: usize,
) void {
    if (!inputCountIs(inputs, expected)) {
        if (@inComptime()) @compileError(std.fmt.comptimePrint(
            "{s} requires exactly {d} input(s)",
            .{ operation, expected },
        )) else @panic("invalid tensor operation");
    }
}

pub fn requireRanks(
    operation: []const u8,
    inputs: anytype,
    expected: []const usize,
) void {
    if (!ranksAre(inputs, expected)) {
        if (@inComptime()) @compileError(std.fmt.comptimePrint(operation ++ " input ranks are invalid\nExpected: {any}", .{expected})) else @panic("invalid tensor operation");
    }
}

pub fn requireMatchingRanks(operation: []const u8, inputs: anytype) void {
    if (!ranksMatch(inputs)) {
        if (@inComptime()) @compileError(operation ++ " input ranks must match") else @panic("invalid tensor operation");
    }
}

pub fn requireMatchingDtypes(operation: []const u8, inputs: anytype) void {
    if (!dtypesMatch(inputs)) {
        if (@inComptime()) @compileError(operation ++ " input dtypes must match") else @panic("invalid tensor operation");
    }
}

pub fn requireDtype(
    operation: []const u8,
    value: anytype,
    expected: Dtype,
) void {
    if (!dtypeIs(value, expected)) {
        if (@inComptime()) @compileError(operation ++ " does not support the provided dtype") else @panic("invalid tensor operation");
    }
}

pub fn requireDtypeKind(
    operation: []const u8,
    value: anytype,
    expected: Dtype.Kind,
) void {
    if (!dtypeKindIs(value, expected)) {
        if (@inComptime()) @compileError(operation ++ " does not support the provided dtype kind") else @panic("invalid tensor operation");
    }
}

pub fn requireNumericDtype(operation: []const u8, value: anytype) void {
    if (!dtypeIsNumeric(value)) {
        if (@inComptime()) @compileError(operation ++ " requires a numeric tensor") else @panic("invalid tensor operation");
    }
}

pub fn requireMatchingShapes(
    operation: []const u8,
    lhs: anytype,
    rhs: anytype,
) void {
    if (!shapesMatch(lhs, rhs)) {
        if (@inComptime()) @compileError(operation ++ " input shapes must match") else @panic("invalid tensor operation");
    }
}

pub fn requireMatchingExtents(
    operation: []const u8,
    lhs: anytype,
    lhs_axis: usize,
    rhs: anytype,
    rhs_axis: usize,
) void {
    if (!extentsMatch(lhs, lhs_axis, rhs, rhs_axis)) {
        if (@inComptime()) @compileError(operation ++ " contracted dimensions must match") else @panic("invalid tensor operation");
    }
}

pub fn requireAxis(
    operation: []const u8,
    value: anytype,
    axis: i8,
) void {
    if (!axisIsValid(value, axis)) {
        if (@inComptime()) @compileError(operation ++ " axis is outside the input rank") else @panic("invalid tensor operation");
    }
}

pub fn requireReductionAxes(
    operation: []const u8,
    value: anytype,
    axes: u64,
) void {
    if (!reductionAxesAreValid(value, axes)) {
        if (@inComptime()) @compileError(operation ++ " requires one or more unique axes within the input rank") else @panic("invalid tensor operation");
    }
}
