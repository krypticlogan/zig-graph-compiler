const Memory = @import("../compiler/memory.zig");
const Tensor = @import("tensor.zig");
const Dtype = @import("../storage/dtype.zig").Dtype;
const Shape_T = Tensor.Shape_T;
pub fn Graph(comptime capacity: ?Capacity, comptime Operation: type) type {
    return struct {
        const Self = @This();
        pub const max_rank = Memory.rank(capacity);
        pub const bounds = capacity;
        pub const TensorInfo = Tensor.Info(max_rank);
        pub const Node = struct {
            op: Operation,
            input_start: usize,
            input_count: usize,
            result: Tensor.Id,
        };

        nodes: if (capacity) |c| [c.max_nodes]?Node else []?Node = if (capacity != null) @splat(null) else &.{},
        tensors: if (capacity) |c| [c.max_tensors]?TensorInfo else []?TensorInfo = if (capacity != null) @splat(null) else &.{},
        input_refs: if (capacity) |c| [c.max_input_refs]?Tensor.Id else []?Tensor.Id = if (capacity != null) @splat(null) else &.{},
        outputs: if (capacity) |c| [c.max_outputs]?Tensor.Id else []?Tensor.Id = if (capacity != null) @splat(null) else &.{},
        sources: if (capacity) |c| [c.max_sources]?Tensor.Source else []?Tensor.Source = if (capacity != null) @splat(null) else &.{},

        node_ct: usize = 0,
        input_ref_ct: usize = 0,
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
            return Self{};
        }

        pub fn insertSource(g: *Self, source_index: usize, source: Tensor.Source) void {
            if (capacity == null and source_index >= g.sources.len) {
                const grown = Memory.alloc(?Tensor.Source, source_index + 1);
                @memset(grown, null);
                @memcpy(grown[0..g.sources.len], g.sources);
                g.sources = grown;
            }
            g.sources[source_index] = source;
            g.source_ct += 1;
        }

        pub fn insertNode(g: *Self, node: Node) void {
            if (capacity == null) Memory.appendAt(?Node, &g.nodes, g.node_ct, node) else g.nodes[g.node_ct] = node;
            g.node_ct += 1;
        }

        pub fn insertTensor(g: *Self, info: TensorInfo) Tensor.Id {
            const id = g.tensor_ct;
            if (capacity == null) Memory.appendAt(?TensorInfo, &g.tensors, id, info) else g.tensors[id] = info;
            g.tensor_ct += 1;
            return id;
        }

        pub fn insertRef(g: *Self, tensor_id: Tensor.Id) void {
            if (capacity == null) Memory.appendAt(?Tensor.Id, &g.input_refs, g.input_ref_ct, tensor_id) else g.input_refs[g.input_ref_ct] = tensor_id;
            g.input_ref_ct += 1;
        }

        pub fn insertOutput(g: *Self, tensor_id: Tensor.Id) void {
            if (capacity == null) Memory.appendAt(?Tensor.Id, &g.outputs, g.output_ct, tensor_id) else g.outputs[g.output_ct] = tensor_id;
            g.output_ct += 1;
        }
    };
}

pub const Capacity = struct {
    max_nodes: usize = 0,
    max_input_refs: usize = 0,
    max_tensors: usize = 0,
    max_outputs: usize = 0,
    max_sources: usize = 0,
    max_rank: usize = 0,
    /// Null reserves one output reference per tensor during executable planning.
    /// A completed executable uses its exact output-reference count.
    max_output_refs: ?usize = null,
};
