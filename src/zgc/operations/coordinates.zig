const ShiftBoundary = @import("semantic.zig").Op.Compute.ShiftAttrs.Boundary;

/// Map an output coordinate to its source coordinate for a shift.
/// A null result selects the constant-fill input.
pub fn shifted(coordinate: usize, extent: usize, offset: isize, boundary: ShiftBoundary) ?usize {
    return switch (boundary) {
        .wrap => blk: {
            const displacement = positiveRemainder(offset, extent);
            break :blk if (coordinate >= displacement)
                coordinate - displacement
            else
                extent - (displacement - coordinate);
        },
        .edge => blk: {
            if (offset >= 0) {
                const displacement: usize = @intCast(offset);
                break :blk if (displacement >= extent or coordinate < displacement)
                    0
                else
                    coordinate - displacement;
            }
            const displacement: usize = @intCast(@abs(offset));
            break :blk if (displacement >= extent or coordinate >= extent - displacement)
                extent - 1
            else
                coordinate + displacement;
        },
        .reflect => blk: {
            if (extent == 1) break :blk 0;
            const period = @as(u128, extent - 1) * 2;
            const displacement = positiveRemainderWide(offset, period);
            const phase = if (@as(u128, coordinate) >= displacement)
                @as(u128, coordinate) - displacement
            else
                period - (displacement - coordinate);
            break :blk @intCast(if (phase < extent) phase else period - phase);
        },
        .constant => blk: {
            if (offset >= 0) {
                const displacement: usize = @intCast(offset);
                if (displacement > coordinate) break :blk null;
                break :blk coordinate - displacement;
            }
            const displacement: usize = @intCast(@abs(offset));
            if (displacement >= extent or coordinate >= extent - displacement) break :blk null;
            break :blk coordinate + displacement;
        },
    };
}

/// A maximal output interval with a constant source step.
pub const Run = struct {
    output_start: usize,
    length: usize,
    source_start: ?usize,
    source_step: isize,
};

pub fn Runs(comptime extent: usize) type {
    return struct {
        values: [extent]Run = undefined,
        count: usize = 0,
    };
}

pub fn runs(comptime extent: usize, offset: isize, boundary: ShiftBoundary) Runs(extent) {
    var result: Runs(extent) = .{};
    result.count = fillRuns(&result.values, extent, offset, boundary);
    return result;
}

pub fn nativeRuns(extent: usize, offset: isize, boundary: ShiftBoundary) []const Run {
    const values = @import("../compiler/memory.zig").alloc(Run, extent);
    const count = fillRuns(values, extent, offset, boundary);
    return values[0..count];
}

pub fn runsSlice(extent: usize, offset: isize, boundary: ShiftBoundary) []const Run {
    if (@inComptime()) {
        const result = runs(extent, offset, boundary);
        return @import("../compiler/memory.zig").copy(Run, result.values[0..result.count]);
    }
    return nativeRuns(extent, offset, boundary);
}

pub fn runCount(extent: usize, offset: isize, boundary: ShiftBoundary) usize {
    if (@inComptime()) return runs(extent, offset, boundary).count;
    return nativeRuns(extent, offset, boundary).len;
}

fn fillRuns(values: []Run, extent: usize, offset: isize, boundary: ShiftBoundary) usize {
    var result: struct { values: []Run, count: usize } = .{ .values = values, .count = 0 };
    if (boundary == .constant) {
        if (offset >= 0) {
            const displacement: usize = @intCast(offset);
            if (displacement >= extent) {
                result.values[0] = .{ .output_start = 0, .length = extent, .source_start = null, .source_step = 0 };
                result.count = 1;
                return result.count;
            }
            if (displacement != 0) {
                result.values[result.count] = .{ .output_start = 0, .length = displacement, .source_start = null, .source_step = 0 };
                result.count += 1;
            }
            result.values[result.count] = .{ .output_start = displacement, .length = extent - displacement, .source_start = 0, .source_step = 1 };
            result.count += 1;
            return result.count;
        }

        const displacement: usize = @intCast(@abs(offset));
        if (displacement >= extent) {
            result.values[0] = .{ .output_start = 0, .length = extent, .source_start = null, .source_step = 0 };
            result.count = 1;
            return result.count;
        }
        result.values[0] = .{ .output_start = 0, .length = extent - displacement, .source_start = displacement, .source_step = 1 };
        result.count = 1;
        if (displacement != 0) {
            result.values[1] = .{ .output_start = extent - displacement, .length = displacement, .source_start = null, .source_step = 0 };
            result.count = 2;
        }
        return result.count;
    }

    var coordinate: usize = 0;
    while (coordinate < extent) {
        const first = shifted(coordinate, extent, offset, boundary);
        var length: usize = 1;
        var step: isize = 0;
        if (coordinate + 1 < extent) {
            const second = shifted(coordinate + 1, extent, offset, boundary);
            if (first == null and second == null) {
                while (coordinate + length < extent and shifted(coordinate + length, extent, offset, boundary) == null) {
                    length += 1;
                }
            } else if (first != null and second != null) {
                step = @as(isize, @intCast(second.?)) - @as(isize, @intCast(first.?));
                if (step >= -1 and step <= 1) {
                    var previous = second.?;
                    length = 2;
                    while (coordinate + length < extent) {
                        const next = shifted(coordinate + length, extent, offset, boundary) orelse break;
                        if (@as(isize, @intCast(next)) - @as(isize, @intCast(previous)) != step) break;
                        previous = next;
                        length += 1;
                    }
                }
            }
        }
        result.values[result.count] = .{ .output_start = coordinate, .length = length, .source_start = first, .source_step = step };
        result.count += 1;
        coordinate += length;
    }
    return result.count;
}

fn positiveRemainder(offset: isize, extent: usize) usize {
    return @intCast(positiveRemainderWide(offset, extent));
}

fn positiveRemainderWide(offset: isize, period: u128) u128 {
    return @intCast(@mod(@as(i128, offset), @as(i128, @intCast(period))));
}
