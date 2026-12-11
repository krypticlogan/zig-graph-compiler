//! Append physical invocations in bounded chunks and assemble a program once.
const Memory = @import("memory.zig");
const Graph = @import("../core/graph.zig");
const Programs = @import("../execution/program.zig");
fn Buffer(comptime T: type, comptime count: ?usize) type {
    return struct {
        len: usize = 0,
        values: Memory.Array(T, count) = if (count != null) undefined else &.{},
        fn append(self: *@This(), value: T) void {
            if (count == null) Memory.appendAt(T, &self.values, self.len, value) else self.values[self.len] = value;
            self.len += 1;
        }
    };
}

pub fn Builder(comptime capacity: ?Graph.Capacity, comptime Operation: type) type {
    return struct {
        pub fn workspace(value: @This()) @This() {
            var result = value;
            result.producers = Memory.array(?usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            return result;
        }
        const Self = @This();
        const Program = Programs.Program(capacity, Operation);
        nodes: Buffer(?Program.Invocation, Memory.bound(capacity, "max_nodes")) = .{},
        inputs: Buffer(?usize, Memory.bound(capacity, "max_input_refs")) = .{},
        outputs: Buffer(?usize, if (capacity) |c| c.max_output_refs orelse c.max_tensors else null) = .{},
        producers: Memory.Array(?usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},

        pub fn append(self: *Self, op: Operation, inputs: anytype, outputs: anytype) void {
            if (capacity != null and self.nodes.len >= Memory.size(capacity, "max_nodes")) Memory.fail("program builder exceeds node capacity");
            if (capacity != null and self.inputs.len + inputs.len > Memory.size(capacity, "max_input_refs")) Memory.fail("program builder exceeds input reference capacity");
            if (capacity != null and self.outputs.len + outputs.len > (if (capacity) |c| c.max_output_refs orelse c.max_tensors else null)) Memory.fail("program builder exceeds output reference capacity");
            const input_start = self.inputs.len;
            const output_start = self.outputs.len;
            for (inputs) |input| self.inputs.append(tensorId(input));
            for (outputs) |output| {
                const id = tensorId(output);
                self.outputs.append(id);
                self.producers[id] = self.nodes.len;
            }
            self.nodes.append(.{
                .op = op,
                .input_start = input_start,
                .input_count = inputs.len,
                .output_start = output_start,
                .output_count = outputs.len,
            });
        }

        /// Metadata is shared throughout construction; only producer origins
        /// and materialization change when invocations are appended/reordered.
        pub fn finish(self: *const Self, metadata: anytype) Program {
            var nodes: Memory.Array(?Program.Invocation, if (capacity) |c| c.max_nodes else null) = Memory.array(?Program.Invocation, if (capacity) |c| c.max_nodes else null, self.nodes.len, null);
            var inputs: Memory.Array(?usize, if (capacity) |c| c.max_input_refs else null) = Memory.array(?usize, if (capacity) |c| c.max_input_refs else null, self.inputs.len, null);
            var outputs: Memory.Array(?usize, if (capacity) |c| c.max_output_refs orelse c.max_tensors else null) = Memory.array(?usize, if (capacity) |c| c.max_output_refs orelse c.max_tensors else null, self.outputs.len, null);
            const built_nodes = self.nodes.values[0..self.nodes.len];
            const built_inputs = self.inputs.values[0..self.inputs.len];
            const built_outputs = self.outputs.values[0..self.outputs.len];
            @memcpy(nodes[0..built_nodes.len], built_nodes);
            @memcpy(inputs[0..built_inputs.len], built_inputs);
            @memcpy(outputs[0..built_outputs.len], built_outputs);

            var tensors = if (capacity == null) Memory.mutableCopy(?Program.TensorInfo, metadata.tensors[0..metadata.tensor_ct]) else metadata.tensors;
            var materialized: Memory.Array(bool, if (capacity) |c| c.max_tensors else null) = Memory.array(bool, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, false);
            for (metadata.tensors[0..metadata.tensor_ct], 0..) |tensor, id| {
                const info = tensor.?;
                materialized[id] = if (@hasField(@TypeOf(metadata), "materialized"))
                    metadata.materialized[id]
                else
                    info.origin != .node;
                if (self.producers[id]) |producer| {
                    if (info.origin != .node or info.origin.node != producer) {
                        tensors[id].?.origin = .{ .node = producer };
                    }
                    materialized[id] = true;
                }
            }
            return .{
                .nodes = nodes,
                .tensors = tensors,
                .input_refs = inputs,
                .output_refs = outputs,
                .outputs = metadata.outputs,
                .sources = metadata.sources,
                .materialized = materialized,
                .node_ct = self.nodes.len,
                .input_ref_ct = self.inputs.len,
                .output_ref_ct = self.outputs.len,
                .tensor_ct = metadata.tensor_ct,
                .output_ct = metadata.output_ct,
                .source_ct = metadata.source_ct,
            };
        }

        fn tensorId(value: anytype) usize {
            return if (@typeInfo(@TypeOf(value)) == .optional) value.? else value;
        }
    };
}
