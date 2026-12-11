//! Executable ZGIR encoding as generated Zig constants. Values are
//! written field by field; native pointers, padding, and allocator state never
//! enter the file. The generated module imports only the public backend API.
const std = @import("std");
const IR = @import("executable.zig");

pub fn write(writer: *std.Io.Writer, plan: IR.Program) !void {
    try plan.validate();
    try writer.writeAll(
        \\// Generated executable ZGIR. Do not edit.
        \\const zgc = @import("zgc");
        \\pub const program: zgc.executable_zgir.Program =
        \\
    );
    try value(writer, plan);
    try writer.writeAll(
        \\;
        \\pub const Sources = zgc.executable_zgir.SourceKey(program);
        \\pub const Executable = zgc.materialize(Sources, program);
        \\
    );
}

pub fn value(writer: *std.Io.Writer, item: anytype) std.Io.Writer.Error!void {
    const T = @TypeOf(item);
    switch (@typeInfo(T)) {
        .bool => try writer.writeAll(if (item) "true" else "false"),
        .int => try writer.print("{d}", .{item}),
        .float => {
            // Preserve NaNs, infinities, signed zero, and exact literal bits.
            const Bits = @Int(.unsigned, @bitSizeOf(T));
            try writer.print("@as({s}, @bitCast(@as({s}, {d})))", .{ @typeName(T), @typeName(Bits), @as(Bits, @bitCast(item)) });
        },
        .@"enum" => try writer.print("@enumFromInt({d})", .{@backingInt(item)}),
        .optional => if (item) |present| try value(writer, present) else try writer.writeAll("null"),
        .array => {
            try writer.writeAll(".{");
            for (item) |element| {
                try value(writer, element);
                try writer.writeAll(",");
            }
            try writer.writeAll("}");
        },
        .pointer => |pointer| {
            if (pointer.size != .slice) @compileError("executable ZGIR may contain slices only");
            if (pointer.child == u8) {
                try writer.print("\"{f}\"", .{std.zig.fmtString(item)});
            } else {
                try writer.writeAll("&.{");
                for (item) |element| {
                    try value(writer, element);
                    try writer.writeAll(",");
                }
                try writer.writeAll("}");
            }
        },
        .@"struct" => |structure| {
            try writer.writeAll(".{");
            inline for (structure.field_names) |name| {
                try writer.print(".{f}=", .{std.zig.fmtId(name)});
                try value(writer, @field(item, name));
                try writer.writeAll(",");
            }
            try writer.writeAll("}");
        },
        .@"union" => {
            switch (item) {
                inline else => |payload, tag| {
                    const name = @tagName(tag);
                    if (@TypeOf(payload) == void) {
                        try writer.print(".{f}", .{std.zig.fmtId(name)});
                    } else {
                        try writer.print(".{{ .{f}=", .{std.zig.fmtId(name)});
                        try value(writer, payload);
                        try writer.writeAll("}");
                    }
                },
            }
        },
        else => @compileError("unsupported generated constant: " ++ @typeName(T)),
    }
}
