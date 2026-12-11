const Memory = @import("../compiler/memory.zig");
const Graph = @import("../core/graph.zig");
const Tensor = @import("../core/tensor.zig");
/// A complete executable program. Its node sequence is the literal execution
/// schedule, and one invocation may write several tensors.
pub fn Program(comptime capacity: ?Graph.Capacity, Operation: type) type {
    return struct {
        const Self = @This();
        pub const max_rank = Memory.rank(capacity);
        pub const bounds = capacity;
        pub const TensorInfo = Tensor.Info(max_rank);
        pub const Invocation = struct {
            op: Operation,
            input_start: usize,
            input_count: usize,
            output_start: usize,
            output_count: usize,
        };

        nodes: if (capacity) |c| [c.max_nodes]?Invocation else []?Invocation = if (capacity != null) @splat(null) else &.{},
        tensors: if (capacity) |c| [c.max_tensors]?TensorInfo else []?TensorInfo = if (capacity != null) @splat(null) else &.{},
        input_refs: if (capacity) |c| [c.max_input_refs]?Tensor.Id else []?Tensor.Id = if (capacity != null) @splat(null) else &.{},
        output_refs: if (capacity) |c| [c.max_output_refs orelse c.max_tensors]?Tensor.Id else []?Tensor.Id = if (capacity != null) @splat(null) else &.{},
        outputs: if (capacity) |c| [c.max_outputs]?Tensor.Id else []?Tensor.Id = if (capacity != null) @splat(null) else &.{},
        sources: if (capacity) |c| [c.max_sources]?Tensor.Source else []?Tensor.Source = if (capacity != null) @splat(null) else &.{},
        materialized: if (capacity) |c| [c.max_tensors]bool else []bool = if (capacity != null) @splat(false) else &.{},

        node_ct: usize = 0,
        input_ref_ct: usize = 0,
        output_ref_ct: usize = 0,
        tensor_ct: usize = 0,
        output_ct: usize = 0,
        source_ct: usize = 0,

        pub fn sizes(self: Self) @import("../core/graph.zig").Capacity {
            var rank: usize = 0;
            for (self.tensors[0..self.tensor_ct]) |t| rank = @max(rank, t.?.shape.rank);
            return .{ .max_nodes = self.node_ct, .max_tensors = self.tensor_ct, .max_input_refs = self.input_ref_ct, .max_outputs = self.output_ct, .max_sources = self.sources.len, .max_rank = rank, .max_output_refs = if (@hasField(Self, "output_ref_ct")) self.output_ref_ct else null };
        }
        pub fn clone(self: Self) Self {
            if (capacity != null) return self;
            var result = self;
            inline for (.{ "nodes", "tensors", "input_refs", "outputs", "sources" }) |field| {
                const T = @typeInfo(@TypeOf(@field(result, field))).pointer.child;
                @field(result, field) = Memory.mutableCopy(T, @field(self, field));
            }
            if (@hasField(Self, "output_refs")) {
                result.output_refs = Memory.mutableCopy(?Tensor.Id, self.output_refs);
                result.materialized = Memory.mutableCopy(bool, self.materialized);
            }
            return result;
        }
        pub fn init() Self {
            return .{};
        }

        pub fn insertSource(program: *Self, source_index: usize, source: Tensor.Source) void {
            if (capacity == null and source_index >= program.sources.len) {
                const grown = Memory.alloc(?Tensor.Source, source_index + 1);
                @memset(grown, null);
                @memcpy(grown[0..program.sources.len], program.sources);
                program.sources = grown;
            }
            program.sources[source_index] = source;
            program.source_ct += 1;
        }

        pub fn insertInvocation(program: *Self, invocation: Invocation) void {
            if (capacity == null) Memory.appendAt(?Invocation, &program.nodes, program.node_ct, invocation) else program.nodes[program.node_ct] = invocation;
            program.node_ct += 1;
        }

        pub fn insertTensor(program: *Self, info: TensorInfo) Tensor.Id {
            const id = program.tensor_ct;
            if (capacity == null) Memory.appendAt(bool, &program.materialized, program.tensor_ct, false);
            if (capacity == null) Memory.appendAt(?TensorInfo, &program.tensors, id, info) else program.tensors[id] = info;
            program.tensor_ct += 1;
            return id;
        }

        pub fn insertInputRef(program: *Self, tensor_id: Tensor.Id) void {
            if (capacity == null) Memory.appendAt(?Tensor.Id, &program.input_refs, program.input_ref_ct, tensor_id) else program.input_refs[program.input_ref_ct] = tensor_id;
            program.input_ref_ct += 1;
        }

        pub fn insertOutputRef(program: *Self, tensor_id: Tensor.Id) void {
            if (capacity == null) Memory.appendAt(?Tensor.Id, &program.output_refs, program.output_ref_ct, tensor_id) else program.output_refs[program.output_ref_ct] = tensor_id;
            program.output_ref_ct += 1;
        }

        pub fn insertOutput(program: *Self, tensor_id: Tensor.Id) void {
            if (capacity == null) Memory.appendAt(?Tensor.Id, &program.outputs, program.output_ct, tensor_id) else program.outputs[program.output_ct] = tensor_id;
            program.output_ct += 1;
        }
    };
}
