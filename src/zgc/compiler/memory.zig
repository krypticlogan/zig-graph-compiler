//! Ownership for compiler intermediates. A compilation installs its allocator
//! explicitly; static reference evaluation needs no allocator.
const std = @import("std");
threadlocal var active: ?std.mem.Allocator = null;

pub const Scope = struct {
    previous: ?std.mem.Allocator,
    previous_dimensions: @import("../core/graph.zig").Capacity,

    pub fn enter(compilation_allocator: std.mem.Allocator) Scope {
        const previous = active;
        active = compilation_allocator;
        return .{ .previous = previous, .previous_dimensions = dimensions };
    }

    pub fn leave(scope: Scope) void {
        active = scope.previous;
        dimensions = scope.previous_dimensions;
    }
};

pub fn allocator() std.mem.Allocator {
    return active orelse @panic("compiler allocation requires an active allocator scope");
}

pub fn alloc(comptime T: type, len: usize) []T {
    if (@inComptime()) {
        comptime var values: [len]T = undefined;
        return &values;
    }
    return allocator().alloc(T, len) catch @panic("compiler allocation failed");
}

pub fn freeze(value: anytype) *const @TypeOf(value) {
    if (@inComptime()) {
        const frozen = value;
        return &frozen;
    }
    const result = allocator().create(@TypeOf(value)) catch @panic("compiler allocation failed");
    result.* = value;
    return result;
}

pub fn copy(comptime T: type, values: []const T) []const T {
    if (@inComptime()) {
        const frozen = values[0..].*;
        return &frozen;
    }
    return allocator().dupe(T, values) catch @panic("compiler allocation failed");
}

/// Copy pointer-bearing IR into compilation-owned storage before a builder's
/// stack buffers go out of scope.
pub fn clone(value: anytype) @TypeOf(value) {
    const T = @TypeOf(value);
    return switch (@typeInfo(T)) {
        .pointer => |pointer| switch (pointer.size) {
            .slice => result: {
                const result = alloc(pointer.child, value.len);
                for (result, value) |*destination, source| destination.* = clone(source);
                break :result if (@inComptime()) copy(pointer.child, result) else result;
            },
            .one => freeze(clone(value.*)),
            else => @compileError("unsupported pointer in executable ZGIR"),
        },
        .optional => if (value) |present| clone(present) else null,
        .array => result: {
            var result: T = undefined;
            for (&result, value) |*destination, source| destination.* = clone(source);
            break :result result;
        },
        .@"struct" => |info| result: {
            var result = value;
            inline for (info.field_names) |name| @field(result, name) = clone(@field(value, name));
            break :result result;
        },
        .@"union" => switch (value) {
            inline else => |payload, tag| @unionInit(T, @tagName(tag), clone(payload)),
        },
        else => value,
    };
}

pub fn fail(message: []const u8) noreturn {
    if (@inComptime()) @compileError(message);
    @panic(message);
}

pub fn destroy(owned_allocator: std.mem.Allocator, value: anytype) void {
    switch (@typeInfo(@TypeOf(value))) {
        .pointer => |pointer| switch (pointer.size) {
            .slice => {
                for (value) |element| destroy(owned_allocator, element);
                owned_allocator.free(value);
            },
            .one => {
                destroy(owned_allocator, value.*);
                owned_allocator.destroy(value);
            },
            else => @compileError("unsupported owned compiler pointer"),
        },
        .optional => if (value) |present| destroy(owned_allocator, present),
        .array => for (value) |element| destroy(owned_allocator, element),
        .@"struct" => |info| inline for (info.field_names) |name| destroy(owned_allocator, @field(value, name)),
        .@"union" => switch (value) {
            inline else => |payload| destroy(owned_allocator, payload),
        },
        else => {},
    }
}

threadlocal var dimensions: @import("../core/graph.zig").Capacity = .{};
pub fn sizes() @import("../core/graph.zig").Capacity {
    if (@inComptime()) return .{};
    return dimensions;
}
pub fn setSizes(value: @import("../core/graph.zig").Capacity) void {
    dimensions = value;
}
pub fn size(comptime bounds: ?@import("../core/graph.zig").Capacity, comptime field: []const u8) usize {
    return if (bounds) |known| @field(known, field) else @field(dimensions, field);
}
pub fn bound(comptime bounds: ?@import("../core/graph.zig").Capacity, comptime field: []const u8) ?usize {
    return if (bounds) |known| @field(known, field) else null;
}
pub fn rank(comptime bounds: ?@import("../core/graph.zig").Capacity) ?usize {
    return bound(bounds, "max_rank");
}
pub fn Array(comptime T: type, comptime count: ?usize) type {
    return if (count) |n| [n]T else []T;
}
pub fn array(comptime T: type, comptime count: ?usize, actual: usize, value: T) Array(T, count) {
    if (count) |_| return @splat(value);
    const result = alloc(T, actual);
    @memset(result, value);
    return result;
}
pub fn mutableCopy(comptime T: type, values: []const T) []T {
    const result = alloc(T, values.len);
    @memcpy(result, values);
    return result;
}
pub fn append(comptime T: type, values: *[]T, value: T) void {
    const grown = alloc(T, values.len + 1);
    @memcpy(grown[0..values.len], values.*);
    grown[values.len] = value;
    values.* = grown;
}

/// Allocate graph-sized fields for a fresh compiler workspace.
pub fn init(comptime T: type) T {
    return initialize(@as(T, .{}));
}
pub fn initialize(value: anytype) @TypeOf(value) {
    const T = @TypeOf(value);
    if (@typeInfo(T) != .@"struct") return value;
    var result = if (@hasDecl(T, "workspace")) T.workspace(value) else value;
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        const F = @FieldType(T, name);
        if (@typeInfo(F) == .@"struct") @field(result, name) = initialize(@field(result, name));
    }
    return result;
}

/// Grow an indexed buffer without changing stable element IDs.
pub fn appendAt(comptime T: type, storage: *[]T, index: usize, value: T) void {
    if (index == storage.len) {
        const grown = alloc(T, @max(index + 1, storage.len * 2));
        @memcpy(grown[0..index], storage.*);
        storage.* = grown;
    }
    storage.*[index] = value;
}

pub const SizeScope = struct {
    previous: @import("../core/graph.zig").Capacity,
    pub fn enter(value: @import("../core/graph.zig").Capacity) SizeScope {
        const previous = dimensions;
        dimensions = value;
        return .{ .previous = previous };
    }
    pub fn leave(scope: SizeScope) void {
        dimensions = scope.previous;
    }
};
