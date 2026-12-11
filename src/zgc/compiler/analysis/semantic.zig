const Memory = @import("../memory.zig");
const Elementwise = @import("../../operations/elementwise.zig");
const Reduction = @import("../../operations/reduction.zig");
const Graph = @import("../../core/graph.zig");
const Traversal = @import("../traversal.zig");
const Coordinates = @import("coordinates.zig");

pub fn SemanticAnalysis(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn analyze(Validated: anytype) Facts(capacity) {
            const graph = Validated.graph;
            var result: Facts(capacity) = Memory.init(Facts(capacity));
            result.coordinates = Coordinates.Analysis(capacity).analyze(graph);
            result.dependencies = DependencyGraph(capacity).build(graph);
            for (0..graph.tensor_ct) |id| {
                result.use_counts[id] = result.dependencies.consumer_offsets[id + 1] -
                    result.dependencies.consumer_offsets[id];
                const tensor = graph.tensors[id].?;
                result.tensor_bytes[id] = @as(u128, tensor.shape.elementCount()) * tensor.dtype.byteSize();
                result.storage_root[id] = tensor.storage_tensor;
                result.fusion_anchor[id] = id;
            }
            for (graph.outputs[0..graph.output_ct]) |output| result.is_output[output.?] = true;
            for (result.dependencies.topological_order[0..graph.node_ct]) |node_id| {
                const node = graph.nodes[node_id].?;
                if (node.op != .compute) continue;
                result.pointwise[node_id] = Elementwise.fromCompute(node.op.compute);
                result.reductions[node_id] = Reduction.fromCompute(node.op.compute);
                const operation = result.pointwise[node_id] orelse continue;
                if (operation.isReductionCompatible() and node.input_count > 0 and
                    result.use_counts[node.result] == 1 and !result.is_output[node.result])
                {
                    const input = graph.input_refs[node.input_start].?;
                    result.fusion_anchor[node.result] = result.fusion_anchor[input];
                }
            }
            return result;
        }
    };
}

pub const Consumer = Traversal.Consumer;
pub const DependencyGraph = Traversal.Dependencies;

pub fn Facts(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn workspace(value: @This()) @This() {
            var result = value;
            result.tensor_bytes = Memory.array(u128, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, 0);
            result.storage_root = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, 0);
            result.fusion_anchor = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, 0);
            result.pointwise = Memory.array(?Elementwise.Operation, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, null);
            result.reductions = Memory.array(?Reduction.Descriptor, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, null);
            result.use_counts = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, 0);
            result.is_output = Memory.array(bool, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, false);
            return result;
        }
        // Valid only for this immutable semantic graph. Physical uses,
        // layouts and schedule-dependent lifetimes must be analyzed separately.
        tensor_bytes: Memory.Array(u128, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(0) else &.{},
        storage_root: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(0) else &.{},
        fusion_anchor: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(0) else &.{},
        pointwise: Memory.Array(?Elementwise.Operation, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(null) else &.{},
        reductions: Memory.Array(?Reduction.Descriptor, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(null) else &.{},
        use_counts: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(0) else &.{},
        is_output: Memory.Array(bool, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(false) else &.{},
        dependencies: DependencyGraph(capacity) = .{},
        coordinates: Coordinates.Facts(capacity) = .{},
    };
}
