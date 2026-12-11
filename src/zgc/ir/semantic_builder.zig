//! Runtime construction of semantic ZGIR. Allocations belong to the caller’s arena.
const std = @import("std");
const Memory = @import("../compiler/memory.zig");
const Tensor = @import("../core/tensor.zig");
const op_module = @import("../operations/semantic.zig");
const Op = op_module.Op;
const Dtype = @import("../storage/dtype.zig").Dtype;
const ScalarValue = @import("../storage/dtype.zig").ScalarValue;
const Frontend = @import("../frontend/options.zig");
const ReductionOptions = Frontend.ReductionOptions;
const FlattenOptions = Frontend.FlattenOptions;
const SliceOptions = Frontend.SliceOptions;
const WindowOptions = Frontend.WindowOptions;
const PadOptions = Frontend.PadOptions;
const TensorShape = Tensor.Shape(null);
const Semantic = @import("semantic.zig");
const Source = @import("../storage/source.zig");
const TensorValue = struct { id: usize, dtype: Dtype, shape: TensorShape };

const GraphBuilder = struct {
    nodes: []Semantic.Node = &.{},
    tensors: []Semantic.TensorInfo = &.{},
    input_refs: []Tensor.Id = &.{},
    outputs: []Tensor.Id = &.{},
    sources: []?Tensor.Source = &.{},
    node_ct: usize = 0,
    tensor_ct: usize = 0,
    input_ref_ct: usize = 0,
    output_ct: usize = 0,
    source_ct: usize = 0,
    source_slots: usize = 0,

    fn insertNode(self: *@This(), node: Semantic.Node) void {
        Memory.appendAt(Semantic.Node, &self.nodes, self.node_ct, node);
        self.node_ct += 1;
    }
    pub fn insertTensor(self: *@This(), info: Semantic.TensorInfo) Tensor.Id {
        const id = self.tensor_ct;
        Memory.appendAt(Semantic.TensorInfo, &self.tensors, id, info);
        self.tensor_ct += 1;
        return id;
    }
    fn insertRef(self: *@This(), id: Tensor.Id) void {
        Memory.appendAt(Tensor.Id, &self.input_refs, self.input_ref_ct, id);
        self.input_ref_ct += 1;
    }
    pub fn insertOutput(self: *@This(), id: Tensor.Id) void {
        Memory.appendAt(Tensor.Id, &self.outputs, self.output_ct, id);
        self.output_ct += 1;
    }
    pub fn insertSource(self: *@This(), index: usize, source: Tensor.Source) void {
        while (self.source_slots <= index) : (self.source_slots += 1)
            Memory.appendAt(?Tensor.Source, &self.sources, self.source_slots, null);
        if (self.sources[index] != null) Memory.fail("a source key may only be defined once");
        self.sources[index] = source;
        self.source_ct += 1;
    }
};
pub const Builder = struct {
    const Self = @This();
    pub const Value = TensorValue;
    pub const ValueType = TensorValue;
    pub const Shape = TensorShape;
    pub const Expr = @import("../frontend/expressive.zig").Expression(Self, Value);
    pub const ShiftBoundary = union(enum) { wrap, edge, reflect, constant: Value };
    pub const SliceLoopIteration = Op.Compute.SliceLoopAttrs.Iteration;
    pub const SliceLoopOptions = struct { axis: i8, iterations: []const SliceLoopIteration };
    graph: GraphBuilder = .{},
    allocator: ?std.mem.Allocator = null,
    source_names: []const [:0]const u8 = &.{},
    source_bindings: []Source.Binding = &.{},
    max_rank: usize = 0,

    /// Use an arena whose lifetime covers construction, serialization and analysis.
    pub fn init(allocator: std.mem.Allocator) Self {
        return .{ .allocator = allocator };
    }

    fn enter(self: *const Self) Memory.Scope {
        const scope = Memory.Scope.enter(self.allocator orelse Memory.allocator());
        var sizes = Memory.sizes();
        sizes.max_rank = @max(sizes.max_rank, self.max_rank);
        Memory.setSizes(sizes);
        return scope;
    }

    pub fn expr(self: *Self, value: Value) Expr {
        return .{ .b = self, .value = value };
    }

    pub fn sources(self: *Self, comptime SourceKey: type) Sources(SourceKey) {
        const scope = self.enter();
        defer scope.leave();
        const info = @typeInfo(SourceKey).@"enum";
        var slots: usize = 0;
        inline for (info.field_values) |id| {
            if (id < 0) @compileError("source enum values must be non-negative");
            slots = @max(slots, @as(usize, @intCast(id)) + 1);
        }
        if (self.source_names.len == 0) {
            const names = Memory.alloc([:0]const u8, slots);
            @memset(names, "");
            inline for (info.field_values, info.field_names) |id, name| names[@intCast(id)] = name;
            self.source_names = names;
            self.source_bindings = Memory.alloc(Source.Binding, slots);
            @memset(self.source_bindings, .owned);
        } else {
            if (self.source_names.len != slots) Memory.fail("a definition may only use one source key type");
            inline for (info.field_values, info.field_names) |id, name| {
                if (!std.mem.eql(u8, self.source_names[@intCast(id)], name))
                    Memory.fail("a definition may only use one source key type");
            }
        }
        return .{ .builder = self };
    }

    pub fn SourceOverride(comptime SourceKey: type) type {
        return struct { source: SourceKey, binding: Source.Binding };
    }

    pub fn configureSources(self: *Self, comptime SourceKey: type, configuration: []const SourceOverride(SourceKey)) void {
        const scope = self.enter();
        defer scope.leave();
        _ = self.sources(SourceKey);
        const configured = Memory.alloc(bool, self.source_bindings.len);
        @memset(configured, false);
        for (configuration) |override| {
            const id: usize = @intCast(@backingInt(override.source));
            if (id >= self.graph.source_slots or self.graph.sources[id] == null)
                Memory.fail("source configuration refers to an undefined source");
            if (configured[id]) Memory.fail("source configuration contains a duplicate source");
            configured[id] = true;
            const source = self.graph.sources[id].?;
            const tensor = self.graph.tensors[source.tensor];
            switch (override.binding) {
                .owned => {},
                .bound => if (source.kind != .input) Memory.fail("only input sources may use runtime-bound storage"),
                .embedded => |embedded| {
                    if (source.kind != .parameter and source.kind != .constant) Memory.fail("only parameter and constant sources may be embedded");
                    if (embedded.bytes.len != tensor.shape.elementCount() * tensor.dtype.byteSize())
                        Memory.fail("embedded source byte count does not match its tensor");
                },
                .literal => Memory.fail("literal bindings are created by scalar definitions"),
            }
            self.source_bindings[id] = Memory.clone(override.binding);
        }
    }

    fn addSource(self: *Self, id: usize, kind: Tensor.Source.Kind, dtype: Dtype, extents: []const usize) Value {
        const scope = self.enter();
        defer scope.leave();
        for (extents) |extent| if (extent == 0) Memory.fail("tensor dimensions must be greater than zero");
        const shape = Shape.init(extents);
        const value: Value = .{ .id = self.graph.tensor_ct, .dtype = dtype, .shape = shape };
        self.appendTensor(.{ .value = value, .origin = .{ .source = id } });
        self.graph.insertSource(id, .{ .kind = kind, .tensor = value.id });
        return value;
    }

    pub fn output(self: *Self, value: Value) void {
        const scope = self.enter();
        defer scope.leave();
        self.graph.insertOutput(value.id);
    }

    /// The completed document borrows the caller's arena, with no graph-size type.
    pub fn finish(self: *const Self) Semantic.Document {
        return Semantic.fromGraph(self.graph, self.source_names, self.source_bindings);
    }

    fn appendTensor(self: *Self, record: struct { value: Value, origin: Tensor.Origin }) void {
        const value = record.value;
        self.max_rank = @max(self.max_rank, value.shape.rank);
        const inserted = self.graph.insertTensor(.{ .dtype = value.dtype, .shape = .{ .rank = value.shape.rank, .dims = value.shape.slice() }, .origin = record.origin });
        std.debug.assert(inserted == value.id);
    }
    fn addCompute(self: *Self, op: Op.Compute, inputs: []const Value) Value {
        var sizes = Memory.sizes();
        for (inputs) |input| sizes.max_rank = @max(sizes.max_rank, input.shape.rank);
        Memory.setSizes(sizes);
        const shape = op.inferShape(inputs, null);
        return self.addNode(.{ .compute = op }, inputs, op.inferDtype(inputs), shape);
    }
    fn addNode(self: *Self, op: Op, inputs: []const Value, dtype: Dtype, shape: Shape) Value {
        var dimensions = Memory.sizes();
        dimensions.max_rank = @max(dimensions.max_rank, shape.rank);
        Memory.setSizes(dimensions);
        self.max_rank = @max(self.max_rank, shape.rank);
        const id = self.graph.tensor_ct;
        const node_id = self.graph.node_ct;
        const info: Semantic.TensorInfo = .{ .dtype = dtype, .shape = .{ .rank = shape.rank, .dims = shape.slice() }, .origin = .{ .node = node_id } };
        _ = self.graph.insertTensor(info);
        const start = self.graph.input_ref_ct;
        for (inputs) |input| self.graph.insertRef(input.id);
        self.graph.insertNode(.{ .op = Memory.clone(op), .input_start = start, .input_count = inputs.len, .result = id });
        return .{ .id = id, .dtype = dtype, .shape = shape };
    }
    fn reductionAttrs(tensor: Value, options: ReductionOptions) Op.Compute.ReductionAttrs {
        return .{ .axes = reductionAxesMask(tensor.shape.rank, options.axes), .keep_dims = options.keep_dims };
    }
    pub fn scalar(self: *Self, comptime dtype: Dtype, value: dtype.Scalar()) Value {
        const scope = self.enter();
        defer scope.leave();
        const tensor_id = self.graph.tensor_ct;
        const tensor_value: Value = .{
            .id = tensor_id,
            .dtype = dtype,
            .shape = Shape.init(&.{}),
        };
        self.appendTensor(.{
            .value = tensor_value,
            .origin = .{ .literal = ScalarValue.init(dtype, value) },
        });
        return tensor_value;
    }

    pub fn full(
        self: *Self,
        comptime dtype: Dtype,
        extents: []const usize,
        value: dtype.Scalar(),
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const scalar_value = self.scalar(dtype, value);
        if (extents.len == 0) return scalar_value;
        return self.broadcastTo(scalar_value, extents);
    }

    pub fn relu(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.relu, &.{tensor});
    }

    pub fn exp(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.exp, &.{tensor});
    }

    pub fn neg(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.neg, &.{tensor});
    }

    pub fn abs(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.abs, &.{tensor});
    }

    pub fn sqrt(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.sqrt, &.{tensor});
    }

    pub fn log(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.log, &.{tensor});
    }

    pub fn reciprocal(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.reciprocal, &.{tensor});
    }

    pub fn add(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.add, &.{ lhs, rhs });
    }

    pub fn sub(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.sub, &.{ lhs, rhs });
    }

    pub fn mul(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.mul, &.{ lhs, rhs });
    }

    pub fn div(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.div, &.{ lhs, rhs });
    }

    pub fn minimum(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.minimum, &.{ lhs, rhs });
    }

    pub fn maximum(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.maximum, &.{ lhs, rhs });
    }

    pub fn clamp(
        self: *Self,
        tensor: Value,
        lower: Value,
        upper: Value,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.clamp, &.{ tensor, lower, upper });
    }

    pub fn equal(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.equal, &.{ lhs, rhs });
    }

    pub fn notEqual(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.not_equal, &.{ lhs, rhs });
    }

    pub fn lessThan(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.less_than, &.{ lhs, rhs });
    }

    pub fn lessEqual(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.less_equal, &.{ lhs, rhs });
    }

    pub fn greaterThan(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.greater_than, &.{ lhs, rhs });
    }

    pub fn greaterEqual(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.greater_equal, &.{ lhs, rhs });
    }

    pub fn logicalNot(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.logical_not, &.{tensor});
    }

    pub fn logicalAnd(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.logical_and, &.{ lhs, rhs });
    }

    pub fn logicalOr(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.logical_or, &.{ lhs, rhs });
    }

    pub fn where(
        self: *Self,
        condition: Value,
        when_true: Value,
        when_false: Value,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.where, &.{ condition, when_true, when_false });
    }

    /// Materialize a tensor into fresh storage. Lowering may preserve a
    /// useful physical layout while retaining the tensor's logical shape.
    pub fn copy(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.copy, &.{tensor});
    }

    /// Materialize a tensor into fresh logical row-major storage.
    pub fn contiguous(self: *Self, tensor: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.contiguous, &.{tensor});
    }

    /// Materialize constant padding around every input axis.
    pub fn pad(
        self: *Self,
        tensor: Value,
        fill: Value,
        options: PadOptions,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .pad = .{
            .before = options.before,
            .after = options.after,
        } }, &.{ tensor, fill });
    }

    /// Materialize a translated tensor with one signed offset per axis.
    /// Positive offsets move input values toward higher output coordinates.
    pub fn shift(
        self: *Self,
        tensor: Value,
        offsets: []const isize,
        boundary: ShiftBoundary,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const mode: Op.Compute.ShiftAttrs.Boundary = switch (boundary) {
            .wrap => .wrap,
            .edge => .edge,
            .reflect => .reflect,
            .constant => .constant,
        };
        const attrs: Op.Compute.ShiftAttrs = .{
            .offsets = offsets,
            .boundary = mode,
        };
        return switch (boundary) {
            .constant => |fill| self.addCompute(.{ .shift = attrs }, &.{ tensor, fill }),
            else => self.addCompute(.{ .shift = attrs }, &.{tensor}),
        };
    }

    /// Apply one statically described transform per slice without
    /// expanding the iterations into separate graph nodes.
    pub fn sliceLoop(
        self: *Self,
        tensor: Value,
        options: SliceLoopOptions,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const axis = normalizeAxis(tensor.shape.rank, options.axis);
        return self.addCompute(.{ .slice_loop = .{
            .axis = @intCast(axis),
            .iterations = options.iterations,
        } }, &.{tensor});
    }

    pub fn matmul(self: *Self, lhs: Value, rhs: Value) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.matmul, &.{ lhs, rhs });
    }

    pub fn sum(self: *Self, tensor: Value, options: ReductionOptions) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .sum = reductionAttrs(tensor, options) }, &.{tensor});
    }

    pub fn mean(self: *Self, tensor: Value, options: ReductionOptions) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .mean = reductionAttrs(tensor, options) }, &.{tensor});
    }

    pub fn min(self: *Self, tensor: Value, options: ReductionOptions) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .min = reductionAttrs(tensor, options) }, &.{tensor});
    }

    pub fn max(self: *Self, tensor: Value, options: ReductionOptions) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .max = reductionAttrs(tensor, options) }, &.{tensor});
    }

    pub fn concat(
        self: *Self,
        inputs: []const Value,
        axis: i8,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        if (inputs.len == 0) Memory.fail("concat requires at least one input");
        const normalized = normalizeAxis(inputs[0].shape.rank, axis);
        return self.addCompute(.{ .concat = .{ .axis = @intCast(normalized) } }, inputs);
    }

    pub fn softmax(self: *Self, tensor: Value, axis: i8) Value {
        const scope = self.enter();
        defer scope.leave();
        return self.addCompute(.{ .softmax = .{ .axis = @intCast(normalizeAxis(tensor.shape.rank, axis)) } }, &.{tensor});
    }

    pub fn transpose(
        self: *Self,
        tensor: Value,
        axis_a: i8,
        axis_b: i8,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const normalized_a = normalizeAxis(tensor.shape.rank, axis_a);
        const normalized_b = normalizeAxis(tensor.shape.rank, axis_b);
        const dims = Memory.mutableCopy(usize, tensor.shape.slice());
        std.mem.swap(usize, &dims[normalized_a], &dims[normalized_b]);
        const shape = Shape.init(dims);
        return self.addNode(
            .{ .view = .{ .transpose = .{
                .axis_a = @intCast(normalized_a),
                .axis_b = @intCast(normalized_b),
            } } },
            &.{tensor},
            tensor.dtype,
            shape,
        );
    }

    pub fn reshape(
        self: *Self,
        tensor: Value,
        extents: []const usize,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const shape = Shape.init(extents);
        if (shape.elementCount() != tensor.shape.elementCount()) {
            Memory.fail("reshape must preserve the tensor element count");
        }
        return self.addNode(.{ .view = .reshape }, &.{tensor}, tensor.dtype, shape);
    }

    pub fn broadcastTo(
        self: *Self,
        tensor: Value,
        extents: []const usize,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        if (tensor.shape.rank > extents.len) Memory.fail("broadcast target rank cannot be smaller than its source rank");
        for (extents) |extent| {
            if (extent == 0) Memory.fail("tensor dimensions must be greater than zero");
        }
        const rank_offset = extents.len - tensor.shape.rank;
        for (tensor.shape.slice(), 0..) |source_extent, source_axis| {
            const target_extent = extents[rank_offset + source_axis];
            if (source_extent != 1 and source_extent != target_extent) {
                Memory.fail("broadcast source extent must equal its target or be one");
            }
        }
        const shape = Shape.init(extents);
        return self.addNode(.{ .view = .broadcast }, &.{tensor}, tensor.dtype, shape);
    }

    pub fn flatten(
        self: *Self,
        tensor: Value,
        options: FlattenOptions,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const start_axis = normalizeAxis(tensor.shape.rank, options.start_axis);
        const end_axis = normalizeAxis(tensor.shape.rank, options.end_axis);
        if (start_axis > end_axis) Memory.fail("flatten start_axis must not follow end_axis");

        const output_rank = tensor.shape.rank - (end_axis - start_axis);
        const dims = Memory.alloc(usize, output_rank);
        var output_axis: usize = 0;
        for (tensor.shape.slice()[0..start_axis]) |extent| {
            dims[output_axis] = extent;
            output_axis += 1;
        }
        var flattened_extent: usize = 1;
        for (tensor.shape.slice()[start_axis .. end_axis + 1]) |extent| flattened_extent *= extent;
        dims[output_axis] = flattened_extent;
        output_axis += 1;
        for (tensor.shape.slice()[end_axis + 1 ..]) |extent| {
            dims[output_axis] = extent;
            output_axis += 1;
        }
        const shape = Shape.init(dims);

        return self.addNode(.{ .view = .{ .flatten = .{
            .start_axis = @intCast(start_axis),
            .end_axis = @intCast(end_axis),
        } } }, &.{tensor}, tensor.dtype, shape);
    }

    pub fn squeeze(self: *Self, tensor: Value, axis: i8) Value {
        const scope = self.enter();
        defer scope.leave();
        const normalized = normalizeAxis(tensor.shape.rank, axis);
        if (tensor.shape.at(normalized) != 1) Memory.fail("squeeze axis must have extent one");

        const dims = Memory.alloc(usize, tensor.shape.rank - 1);
        var output_axis: usize = 0;
        for (tensor.shape.slice(), 0..) |extent, input_axis| {
            if (input_axis == normalized) continue;
            dims[output_axis] = extent;
            output_axis += 1;
        }
        const shape = Shape.init(dims);
        return self.addNode(.{ .view = .{ .squeeze = .{ .axis = @intCast(normalized) } } }, &.{tensor}, tensor.dtype, shape);
    }

    pub fn unsqueeze(self: *Self, tensor: Value, axis: i8) Value {
        const scope = self.enter();
        defer scope.leave();
        const normalized = normalizeInsertionAxis(tensor.shape.rank, axis);
        const dims = Memory.alloc(usize, tensor.shape.rank + 1);
        for (0..dims.len) |output_axis| {
            dims[output_axis] = if (output_axis < normalized)
                tensor.shape.at(output_axis)
            else if (output_axis == normalized)
                1
            else
                tensor.shape.at(output_axis - 1);
        }
        const shape = Shape.init(dims);
        return self.addNode(.{ .view = .{ .unsqueeze = .{ .axis = @intCast(normalized) } } }, &.{tensor}, tensor.dtype, shape);
    }

    pub fn permute(
        self: *Self,
        tensor: Value,
        axes: []const i8,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        if (axes.len != tensor.shape.rank) Memory.fail("permute requires one axis for every input dimension");
        const current_axes = Memory.alloc(usize, tensor.shape.rank);
        const target_axes = Memory.alloc(usize, tensor.shape.rank);
        for (0..tensor.shape.rank) |axis| current_axes[axis] = axis;
        for (axes, 0..) |axis, index| {
            const normalized = normalizeAxis(tensor.shape.rank, axis);
            for (target_axes[0..index]) |previous| {
                if (previous == normalized) Memory.fail("permute axes must be unique");
            }
            target_axes[index] = normalized;
        }

        var result = tensor;
        for (target_axes[0..tensor.shape.rank], 0..) |target_axis, output_axis| {
            var current_position = output_axis;
            while (current_axes[current_position] != target_axis) : (current_position += 1) {}
            if (current_position == output_axis) continue;
            result = self.transpose(result, @intCast(output_axis), @intCast(current_position));
            std.mem.swap(usize, &current_axes[output_axis], &current_axes[current_position]);
        }
        return result;
    }

    pub fn slice(
        self: *Self,
        tensor: Value,
        options: SliceOptions,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const axis = normalizeAxis(tensor.shape.rank, options.axis);
        const extent = tensor.shape.at(axis);
        const end = options.end orelse extent;
        if (options.step == 0) Memory.fail("slice step must be greater than zero");
        if (options.start >= end or end > extent) {
            Memory.fail("slice bounds must select a non-empty range within the axis");
        }
        const length = (end - options.start + options.step - 1) / options.step;
        const dims = Memory.mutableCopy(usize, tensor.shape.slice());
        dims[axis] = length;
        const shape = Shape.init(dims);
        return self.addNode(.{ .view = .{ .slice = .{
            .axis = @intCast(axis),
            .start = options.start,
            .length = length,
            .step = options.step,
        } } }, &.{tensor}, tensor.dtype, shape);
    }

    /// Expose overlapping windows over the trailing input axes. Output
    /// position axes retain their input positions and window axes append
    /// to the result.
    pub fn windows(
        self: *Self,
        tensor: Value,
        options: WindowOptions,
    ) Value {
        const scope = self.enter();
        defer scope.leave();
        const attrs: Op.View.WindowAttrs = .{
            .sizes = options.sizes,
            .strides = options.strides,
            .dilations = options.dilations,
        };
        var dimensions = Memory.sizes();
        dimensions.max_rank = @max(dimensions.max_rank, tensor.shape.rank + attrs.sizes.len);
        Memory.setSizes(dimensions);
        const inferred = op_module.inferWindowsShape(&.{tensor}, attrs, null);
        return self.addNode(.{ .view = .{ .windows = attrs } }, &.{tensor}, tensor.dtype, Shape.init(inferred.slice()));
    }
};
fn reductionAxesMask(rank: usize, axes: ?[]const i8) u64 {
    return if (axes) |explicit| explicitAxesMask(rank, explicit) else allAxesMask(rank);
}

fn explicitAxesMask(rank: usize, axes: []const i8) u64 {
    if (axes.len == 0) Memory.fail("reduction axes cannot be empty");
    var result: u64 = 0;
    for (axes) |axis| {
        const mask = axisMask(rank, axis);
        if (result & mask != 0) Memory.fail("reduction axes must be unique");
        result |= mask;
    }
    return result;
}

fn allAxesMask(rank: usize) u64 {
    if (rank == 0 or rank > 64) Memory.fail("reductions support tensor ranks from 1 through 64");
    return if (rank == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rank)) - 1;
}

fn axisMask(rank: usize, requested_axis: i8) u64 {
    if (rank == 0 or rank > 64) Memory.fail("reductions support tensor ranks from 1 through 64");
    return @as(u64, 1) << @intCast(normalizeAxis(rank, requested_axis));
}

fn normalizeAxis(rank: usize, requested_axis: i8) usize {
    if (rank == 0) Memory.fail("cannot select an axis from a rank-zero tensor");
    const axis: isize = @intCast(requested_axis);
    const normalized = if (axis < 0) axis + @as(isize, @intCast(rank)) else axis;
    if (normalized < 0 or normalized >= rank) Memory.fail("axis is outside the input rank");
    return @intCast(normalized);
}

fn normalizeInsertionAxis(rank: usize, requested_axis: i8) usize {
    const axis: isize = @intCast(requested_axis);
    const normalized = if (axis < 0) axis + @as(isize, @intCast(rank + 1)) else axis;
    if (normalized < 0 or normalized > rank) Memory.fail("insertion axis is outside the output rank");
    return @intCast(normalized);
}

pub fn Sources(comptime SourceKey: type) type {
    return struct {
        builder: *Builder,
        pub fn input(self: @This(), key: SourceKey, dtype: Dtype, shape: []const usize) TensorValue {
            return self.builder.addSource(@intCast(@backingInt(key)), .input, dtype, shape);
        }
        pub fn parameter(self: @This(), key: SourceKey, dtype: Dtype, shape: []const usize) TensorValue {
            return self.builder.addSource(@intCast(@backingInt(key)), .parameter, dtype, shape);
        }
        pub fn constant(self: @This(), key: SourceKey, dtype: Dtype, shape: []const usize) TensorValue {
            return self.builder.addSource(@intCast(@backingInt(key)), .constant, dtype, shape);
        }
    };
}
