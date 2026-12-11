//! Structural equality for immutable compiler data, independent of allocation.
const std = @import("std");

pub fn equal(lhs: anytype, rhs: @TypeOf(lhs)) bool {
    const T = @TypeOf(lhs);
    switch (@typeInfo(T)) {
        .@"struct" => |info| {
            if (info.layout == .@"packed") return lhs == rhs;
            inline for (info.field_names) |name| {
                if (!equal(@field(lhs, name), @field(rhs, name))) return false;
            }
            return true;
        },
        .@"union" => |info| {
            const Tag = info.tag_type orelse return std.meta.eql(lhs, rhs);
            const left_tag: Tag = lhs;
            const right_tag: Tag = rhs;
            if (left_tag != right_tag) return false;
            return switch (lhs) {
                inline else => |value, tag| equal(value, @field(rhs, @tagName(tag))),
            };
        },
        .array => {
            for (lhs, rhs) |left, right| if (!equal(left, right)) return false;
            return true;
        },
        .pointer => |info| switch (info.size) {
            .slice => {
                if (lhs.len != rhs.len) return false;
                if (lhs.ptr == rhs.ptr) return true;
                for (lhs, rhs) |left, right| if (!equal(left, right)) return false;
                return true;
            },
            .one => return lhs == rhs or equal(lhs.*, rhs.*),
            else => return lhs == rhs,
        },
        .optional => {
            const left = lhs orelse return rhs == null;
            const right = rhs orelse return false;
            return equal(left, right);
        },
        else => return std.meta.eql(lhs, rhs),
    }
}
