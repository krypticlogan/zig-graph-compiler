//! Reader for the language-neutral semantic ZGIR syntax.
const std = @import("std");
const Memory = @import("../compiler/memory.zig");
const Tensor = @import("../core/tensor.zig");
const Semantic = @import("semantic.zig");
const ir = @import("../frontend/serialized.zig");
const Dtype = @import("../storage/dtype.zig").Dtype;
const Builder = @import("semantic_builder.zig").Builder;
const Value = Builder.Value;
const ParseError = error{InvalidSemanticZgir};

pub fn parse(text: []const u8, line_number: *usize) !Semantic.Document {
    line_number.* = 1;
    var lines = std.mem.splitScalar(u8, text, '\n');
    if (!std.mem.eql(u8, std.mem.trim(u8, lines.next() orelse "", " \t\r"), "zgir 1")) return error.UnsupportedSemanticZgirVersion;
    var builder: Builder = .{};
    var values: std.ArrayList(Value) = .empty;
    var names: std.ArrayList([:0]const u8) = .empty;
    var bindings: std.ArrayList(@import("../storage/source.zig").Binding) = .empty;
    var outputs_seen = false;
    while (lines.next()) |raw| {
        line_number.* += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (outputs_seen) return error.UnexpectedSemanticZgirStatement;
        if (std.mem.startsWith(u8, line, "outputs")) {
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.InvalidSemanticZgir;
            if (!std.mem.eql(u8, std.mem.trim(u8, line[0..eq], " \t"), "outputs")) return error.InvalidSemanticZgir;
            const ids = try referenceIndices(.{ .text = std.mem.trim(u8, line[eq + 1 ..], " \t") }, values.items.len);
            for (ids) |id| builder.graph.insertOutput(values.items[id].id);
            outputs_seen = true;
            continue;
        }
        const call = try parseCall(line, values.items.len);
        const value: Value = if (call.operation == .input or call.operation == .parameter or call.operation == .constant) source: {
            const source_id = names.items.len;
            const name = try std.json.parseFromSlice([]const u8, Memory.allocator(), (try call.attr("name")).text, .{ .allocate = .alloc_always });
            try names.append(Memory.allocator(), try Memory.allocator().dupeSentinel(u8, name.value, 0));
            const binding: @import("../storage/source.zig").Binding = switch (try parseAtom(try call.attr("binding"))) {
                .owned => .owned,
                .bound => .bound,
                else => return error.InvalidSourceBinding,
            };
            try bindings.append(Memory.allocator(), binding);
            const extents = try integers(try call.attr("shape"), usize);
            for (extents) |extent| if (extent == 0) return error.InvalidSemanticZgir;
            const shape = Tensor.Shape(null).init(extents);
            const id = builder.graph.tensor_ct;
            const dtype = try parseDtype(try call.attr("dtype"));
            _ = builder.graph.insertTensor(.{ .dtype = dtype, .shape = .{ .rank = shape.rank, .dims = shape.slice() }, .origin = .{ .source = source_id } });
            builder.graph.insertSource(source_id, .{ .kind = switch (call.operation) {
                .input => .input,
                .parameter => .parameter,
                .constant => .constant,
                else => unreachable,
            }, .tensor = id });
            var dimensions = Memory.sizes();
            dimensions.max_rank = @max(dimensions.max_rank, shape.rank);
            Memory.setSizes(dimensions);
            break :source .{ .id = id, .dtype = dtype, .shape = shape };
        } else try replay(&builder, call, values.items);
        try values.append(Memory.allocator(), value);
    }
    if (!outputs_seen) return error.MissingGraphOutputs;
    return Semantic.fromGraph(builder.graph, names.items, bindings.items);
}
fn replay(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    return switch (c.operation) {
        .scalar => try scalar(b, try parseDtype(try c.attr("dtype")), try c.attr("value")),
        .full => try full(b, try parseDtype(try c.attr("dtype")), try c.attr("shape"), try c.attr("value")),
        .relu => b.relu(try c.value(0, v)),
        .exp => b.exp(try c.value(0, v)),
        .neg => b.neg(try c.value(0, v)),
        .abs => b.abs(try c.value(0, v)),
        .sqrt => b.sqrt(try c.value(0, v)),
        .log => b.log(try c.value(0, v)),
        .reciprocal => b.reciprocal(try c.value(0, v)),
        .copy => b.copy(try c.value(0, v)),
        .contiguous => b.contiguous(try c.value(0, v)),
        .add => b.add(try c.value(0, v), try c.value(1, v)),
        .sub => b.sub(try c.value(0, v), try c.value(1, v)),
        .mul => b.mul(try c.value(0, v), try c.value(1, v)),
        .div => b.div(try c.value(0, v), try c.value(1, v)),
        .minimum => b.minimum(try c.value(0, v), try c.value(1, v)),
        .maximum => b.maximum(try c.value(0, v), try c.value(1, v)),
        .equal => b.equal(try c.value(0, v), try c.value(1, v)),
        .not_equal => b.notEqual(try c.value(0, v), try c.value(1, v)),
        .less_than => b.lessThan(try c.value(0, v), try c.value(1, v)),
        .less_equal => b.lessEqual(try c.value(0, v), try c.value(1, v)),
        .greater_than => b.greaterThan(try c.value(0, v), try c.value(1, v)),
        .greater_equal => b.greaterEqual(try c.value(0, v), try c.value(1, v)),
        .logical_and => b.logicalAnd(try c.value(0, v), try c.value(1, v)),
        .logical_or => b.logicalOr(try c.value(0, v), try c.value(1, v)),
        .logical_not => b.logicalNot(try c.value(0, v)),
        .matmul => b.matmul(try c.value(0, v), try c.value(1, v)),
        .clamp => b.clamp(try c.value(0, v), try c.value(1, v), try c.value(2, v)),
        .where => b.where(try c.value(0, v), try c.value(1, v), try c.value(2, v)),
        .pad => try pad(b, c, v),
        .shift => try shift(b, c, v),
        .sum, .mean, .min, .max => try reduction(b, c, v),
        .concat => try concat(b, c, v),
        .softmax => b.softmax(try c.value(0, v), try int(i8, try c.attr("axis"))),
        .transpose => b.transpose(try c.value(0, v), try int(i8, try c.attr("axis_a")), try int(i8, try c.attr("axis_b"))),
        .reshape => try reshape(b, c, v),
        .broadcast_to => try broadcast(b, c, v),
        .flatten => b.flatten(try c.value(0, v), .{ .start_axis = try int(i8, try c.attr("start_axis")), .end_axis = try int(i8, try c.attr("end_axis")) }),
        .squeeze => b.squeeze(try c.value(0, v), try int(i8, try c.attr("axis"))),
        .unsqueeze => b.unsqueeze(try c.value(0, v), try int(i8, try c.attr("axis"))),
        .permute => try permute(b, c, v),
        .slice => try slice(b, c, v),
        .windows => try windows(b, c, v),
        .slice_loop => try sliceLoop(b, c, v),
        .input, .parameter, .constant => unreachable,
    };
}

fn scalar(b: *Builder, d: Dtype, x: Segment) ParseError!Value {
    return switch (d) {
        .f32 => b.scalar(.f32, try number(f32, x)),
        .f16 => b.scalar(.f16, try number(f16, x)),
        .i8 => b.scalar(.i8, try int(i8, x)),
        .i32 => b.scalar(.i32, try int(i32, x)),
        .u8 => b.scalar(.u8, try int(u8, x)),
        .bool => b.scalar(.bool, try boolean(x)),
    };
}
fn full(b: *Builder, d: Dtype, s: Segment, x: Segment) ParseError!Value {
    const shape = try integers(s, usize);
    return switch (d) {
        .f32 => b.full(.f32, shape, try number(f32, x)),
        .f16 => b.full(.f16, shape, try number(f16, x)),
        .i8 => b.full(.i8, shape, try int(i8, x)),
        .i32 => b.full(.i32, shape, try int(i32, x)),
        .u8 => b.full(.u8, shape, try int(u8, x)),
        .bool => b.full(.bool, shape, try boolean(x)),
    };
}
fn pad(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const before = try integers(try c.attr("before"), usize);
    const after = try integers(try c.attr("after"), usize);
    return b.pad(try c.value(0, v), try c.value(1, v), .{ .before = before, .after = after });
}
fn shift(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const offsets = try integers(try c.attr("offsets"), isize);
    return switch (try parseAtom(try c.attr("boundary"))) {
        .wrap => b.shift(try c.value(0, v), offsets, .wrap),
        .edge => b.shift(try c.value(0, v), offsets, .edge),
        .reflect => b.shift(try c.value(0, v), offsets, .reflect),
        .constant => b.shift(try c.value(0, v), offsets, .{ .constant = try reference(try c.attr("fill"), v) }),
        else => return error.InvalidSemanticZgir,
    };
}
fn sliceLoop(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const encoded = try c.attr("iterations");
    var items = try listParts(encoded);
    const result = Memory.alloc(Builder.SliceLoopIteration, try listLen(encoded));
    var index: usize = 0;
    while (try items.next()) |item| : (index += 1) {
        const body = try nestedBody(item, "iteration");
        const offsets_text = try namedPart(body, "offsets");
        const offsets = try integers(offsets_text, isize);
        const boundary = try namedPart(body, "boundary");
        result[index] = .{
            .offsets = offsets,
            .boundary = if (std.mem.startsWith(u8, boundary.text, "redirect("))
                .{ .redirect = try int(usize, try firstNestedArgument(boundary, "redirect")) }
            else switch (try parseAtom(boundary)) {
                .wrap => .wrap,
                .edge => .edge,
                .reflect => .reflect,
                else => return error.InvalidSemanticZgir,
            },
        };
    }
    return b.sliceLoop(try c.value(0, v), .{
        .axis = try int(i8, try c.attr("axis")),
        .iterations = result,
    });
}
fn reduction(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const x = try c.value(0, v);
    const keep = try boolean(try c.attr("keep_dims"));
    const a = try c.attr("axes");
    if (std.mem.eql(u8, a.text, "null")) return reduce(b, c.operation, x, .{ .keep_dims = keep });
    const axes = try integers(a, i8);
    return reduce(b, c.operation, x, .{ .axes = axes, .keep_dims = keep });
}
fn reduce(b: *Builder, op: ir.Operation, x: Value, o: @import("../frontend/options.zig").ReductionOptions) Value {
    return switch (op) {
        .sum => b.sum(x, o),
        .mean => b.mean(x, o),
        .min => b.min(x, o),
        .max => b.max(x, o),
        else => unreachable,
    };
}
fn concat(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const xs = try references(try c.arg(0), v);
    return b.concat(xs, try int(i8, try c.attr("axis")));
}
fn reshape(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const s = try integers(try c.attr("shape"), usize);
    return b.reshape(try c.value(0, v), s);
}
fn broadcast(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const s = try integers(try c.attr("shape"), usize);
    return b.broadcastTo(try c.value(0, v), s);
}
fn permute(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const a = try integers(try c.attr("axes"), i8);
    return b.permute(try c.value(0, v), a);
}
fn slice(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const e = try c.attr("end");
    return b.slice(try c.value(0, v), .{ .axis = try int(i8, try c.attr("axis")), .start = try int(usize, try c.attr("start")), .end = if (std.mem.eql(u8, e.text, "null")) null else try int(usize, e), .step = try int(usize, try c.attr("step")) });
}
fn windows(b: *Builder, c: Call, v: []const Value) ParseError!Value {
    const sizes = try integers(try c.attr("sizes"), usize);
    const st = try c.attr("strides");
    const di = try c.attr("dilations");
    if (isNull(st) and isNull(di)) return b.windows(try c.value(0, v), .{ .sizes = sizes });
    if (isNull(st)) {
        const ds = try integers(di, usize);
        return b.windows(try c.value(0, v), .{ .sizes = sizes, .dilations = ds });
    }
    if (isNull(di)) {
        const ss = try integers(st, usize);
        return b.windows(try c.value(0, v), .{ .sizes = sizes, .strides = ss });
    }
    const ss = try integers(st, usize);
    const ds = try integers(di, usize);
    return b.windows(try c.value(0, v), .{ .sizes = sizes, .strides = ss, .dilations = ds });
}

const Segment = struct { text: []const u8 };
const Named = struct { name: []const u8, value: Segment };
const Call = struct {
    operation: ir.Operation,
    args: []const Segment,
    attrs: []const Named,
    fn arg(s: Call, i: usize) ParseError!Segment {
        if (i >= s.args.len) return error.InvalidSemanticZgir;
        return s.args[i];
    }
    fn attr(s: Call, comptime name: []const u8) ParseError!Segment {
        for (s.attrs) |a| if (std.mem.eql(u8, a.name, name)) return a.value;
        return error.InvalidSemanticZgir;
    }
    fn value(s: Call, i: usize, v: []const Value) ParseError!Value {
        return reference(try s.arg(i), v);
    }
};
fn parseCall(line: []const u8, expected: usize) ParseError!Call {
    const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.InvalidSemanticZgir;
    const lhs = std.mem.trim(u8, line[0..eq], " \t");
    if (lhs.len < 2 or lhs[0] != '%' or (std.fmt.parseInt(usize, lhs[1..], 10) catch return error.InvalidSemanticZgir) != expected) return error.InvalidSemanticZgir;
    const rhs = std.mem.trim(u8, line[eq + 1 ..], " \t");
    const open = std.mem.indexOfScalar(u8, rhs, '(') orelse return error.InvalidSemanticZgir;
    if (rhs.len == 0 or rhs[rhs.len - 1] != ')') return error.InvalidSemanticZgir;
    const op = std.meta.stringToEnum(ir.Operation, std.mem.trim(u8, rhs[0..open], " \t")) orelse return error.InvalidSemanticZgir;
    const body = Segment{ .text = rhs[open + 1 .. rhs.len - 1] };
    var data: struct { args: []Segment, attrs: []Named, ac: usize = 0, nc: usize = 0 } = .{ .args = Memory.alloc(Segment, line.len), .attrs = Memory.alloc(Named, line.len) };
    var it = Parts.init(body);
    var named = false;
    while (try it.next()) |part| if (topEqual(part.text)) |at| {
        named = true;
        data.attrs[data.nc] = .{ .name = std.mem.trim(u8, part.text[0..at], " \t"), .value = .{ .text = std.mem.trim(u8, part.text[at + 1 ..], " \t") } };
        data.nc += 1;
    } else {
        if (named) return error.InvalidSemanticZgir;
        data.args[data.ac] = part;
        data.ac += 1;
    };
    return .{ .operation = op, .args = data.args[0..data.ac], .attrs = data.attrs[0..data.nc] };
}

const Parts = struct {
    s: Segment,
    i: usize = 0,
    fn init(s: Segment) Parts {
        return .{ .s = s };
    }
    fn next(self: *Parts) ParseError!?Segment {
        while (self.i < self.s.text.len and std.ascii.isWhitespace(self.s.text[self.i])) self.i += 1;
        if (self.i == self.s.text.len) return null;
        const start = self.i;
        var square: usize = 0;
        var round: usize = 0;
        var quote = false;
        var escape = false;
        while (self.i < self.s.text.len) : (self.i += 1) {
            const ch = self.s.text[self.i];
            if (quote) {
                if (escape) escape = false else if (ch == '\\') escape = true else if (ch == '"') quote = false;
                continue;
            }
            switch (ch) {
                '"' => quote = true,
                '[' => square += 1,
                ']' => if (square == 0) return error.InvalidSemanticZgir else {
                    square -= 1;
                },
                '(' => round += 1,
                ')' => if (round == 0) return error.InvalidSemanticZgir else {
                    round -= 1;
                },
                ',' => if (square == 0 and round == 0) break,
                else => {},
            }
        }
        if (square != 0 or round != 0 or quote) return error.InvalidSemanticZgir;
        const end = self.i;
        if (self.i < self.s.text.len) self.i += 1;
        return .{ .text = std.mem.trim(u8, self.s.text[start..end], " \t") };
    }
};

fn listParts(s: Segment) ParseError!Parts {
    if (s.text.len < 2 or s.text[0] != '[' or s.text[s.text.len - 1] != ']') return error.InvalidSemanticZgir;
    return Parts.init(.{ .text = s.text[1 .. s.text.len - 1] });
}
fn nestedBody(s: Segment, comptime name: []const u8) ParseError!Segment {
    if (!std.mem.startsWith(u8, s.text, name ++ "(") or s.text[s.text.len - 1] != ')') return error.InvalidSemanticZgir;
    return .{ .text = s.text[name.len + 1 .. s.text.len - 1] };
}
fn firstNestedArgument(s: Segment, comptime name: []const u8) ParseError!Segment {
    var parts = Parts.init(try nestedBody(s, name));
    return (try parts.next()) orelse return error.InvalidSemanticZgir;
}
fn namedPart(body: Segment, comptime name: []const u8) ParseError!Segment {
    var parts = Parts.init(body);
    while (try parts.next()) |part| {
        const at = topEqual(part.text) orelse continue;
        if (std.mem.eql(u8, std.mem.trim(u8, part.text[0..at], " \t"), name)) {
            return .{ .text = std.mem.trim(u8, part.text[at + 1 ..], " \t") };
        }
    }
    return error.InvalidSemanticZgir;
}
fn listLen(s: Segment) ParseError!usize {
    var it = try listParts(s);
    var n: usize = 0;
    while ((try it.next()) != null) n += 1;
    return n;
}
fn integers(s: Segment, comptime T: type) ParseError![]T {
    const out = Memory.alloc(T, try listLen(s));
    var it = try listParts(s);
    var i: usize = 0;
    while (try it.next()) |x| : (i += 1) out[i] = try int(T, x);
    return out;
}
fn references(s: Segment, v: []const Value) ParseError![]Value {
    const out = Memory.alloc(Value, try listLen(s));
    var it = try listParts(s);
    var i: usize = 0;
    while (try it.next()) |x| : (i += 1) out[i] = try reference(x, v);
    return out;
}
fn referenceIndices(s: Segment, limit: usize) ParseError![]usize {
    const out = Memory.alloc(usize, try listLen(s));
    var it = try listParts(s);
    var i: usize = 0;
    while (try it.next()) |x| : (i += 1) {
        if (x.text.len < 2 or x.text[0] != '%') return error.InvalidSemanticZgir;
        out[i] = std.fmt.parseInt(usize, x.text[1..], 10) catch return error.InvalidSemanticZgir;
        if (out[i] >= limit) return error.InvalidSemanticZgir;
    }
    return out;
}
fn reference(s: Segment, v: []const Value) ParseError!Value {
    if (s.text.len < 2 or s.text[0] != '%') return error.InvalidSemanticZgir;
    const id = std.fmt.parseInt(usize, s.text[1..], 10) catch return error.InvalidSemanticZgir;
    if (id >= v.len) return error.InvalidSemanticZgir;
    return v[id];
}
fn int(comptime T: type, s: Segment) ParseError!T {
    return std.fmt.parseInt(T, s.text, 10) catch return error.InvalidSemanticZgir;
}
fn number(comptime T: type, s: Segment) ParseError!T {
    return std.fmt.parseFloat(T, s.text) catch return error.InvalidSemanticZgir;
}
fn boolean(s: Segment) ParseError!bool {
    if (std.mem.eql(u8, s.text, "true")) return true;
    if (std.mem.eql(u8, s.text, "false")) return false;
    return error.InvalidSemanticZgir;
}
fn parseAtom(s: Segment) ParseError!ir.Atom {
    return std.meta.stringToEnum(ir.Atom, s.text) orelse return error.InvalidSemanticZgir;
}
fn parseDtype(s: Segment) ParseError!Dtype {
    return switch (try parseAtom(s)) {
        .f32 => .f32,
        .f16 => .f16,
        .i8 => .i8,
        .i32 => .i32,
        .u8 => .u8,
        .bool => .bool,
        else => return error.InvalidSemanticZgir,
    };
}
fn isNull(s: Segment) bool {
    return std.mem.eql(u8, s.text, "null");
}
fn topEqual(text: []const u8) ?usize {
    var sq: usize = 0;
    var ro: usize = 0;
    var q = false;
    var esc = false;
    for (text, 0..) |ch, i| {
        if (q) {
            if (esc) esc = false else if (ch == '\\') esc = true else if (ch == '"') q = false;
            continue;
        }
        switch (ch) {
            '"' => q = true,
            '[' => sq += 1,
            ']' => sq -= 1,
            '(' => ro += 1,
            ')' => ro -= 1,
            '=' => if (sq == 0 and ro == 0) return i,
            else => {},
        }
    }
    return null;
}
