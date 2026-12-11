//! Prepare indexed analysis graphs from frontend-produced semantic ZGIR.
const Graph = @import("../core/graph.zig");
const Op = @import("../operations/semantic.zig").Op;
const Tensor = @import("../core/tensor.zig");
const Memory = @import("memory.zig");
const Traversal = @import("traversal.zig");
const Layout = @import("../kernels/layout.zig");

pub fn count(comptime Definition: type, comptime definition: Definition) Graph.Capacity {
    var capacity: Graph.Capacity = .{
        .max_nodes = definition.node_count,
        .max_input_refs = definition.input_ref_count,
        .max_tensors = definition.tensor_count,
        .max_outputs = definition.output_count,
    };
    for (definition.tensors) |info| {
        capacity.max_rank = @max(capacity.max_rank, info.shape.rank);
        switch (info.origin) {
            .source => |id| capacity.max_sources = @max(capacity.max_sources, id + 1),
            .node, .literal => {},
        }
    }
    return capacity;
}

pub fn GraphConstruction(comptime Definition: type, comptime capacity: Graph.Capacity) type {
    return struct {
        pub fn build(comptime definition: Definition) Graph.Graph(capacity, Op) {
            var graph: Graph.Graph(capacity, Op) = .init();
            for (definition.tensors, 0..) |info, id| {
                const shape = Tensor.Shape(capacity.max_rank).init(info.shape.slice());
                _ = graph.insertTensor(.{ .dtype = info.dtype, .shape = shape, .layout = .contiguous(shape), .storage_tensor = id, .origin = info.origin });
            }
            for (definition.nodes) |node| graph.insertNode(.{ .op = node.op, .input_start = node.input_start, .input_count = node.input_count, .result = node.result });
            for (definition.input_refs) |id| graph.insertRef(id);
            for (definition.outputs) |id| graph.insertOutput(id);
            for (definition.sources, 0..) |entry, id| if (entry) |source| graph.insertSource(id, source);
            inferLayouts(&graph);
            return graph;
        }
    };
}

/// Shared runtime preparation after every frontend has produced semantic ZGIR.
pub fn fromSemantic(document: @import("../ir/semantic.zig").Document) Graph.Graph(null, Op) {
    var graph: Graph.Graph(null, Op) = .init();
    for (document.graph.tensors[0..document.graph.tensor_ct], 0..) |info, id| {
        const shape = Tensor.Shape(null).init(info.shape.slice());
        _ = graph.insertTensor(.{ .dtype = info.dtype, .shape = shape, .layout = .contiguous(shape), .storage_tensor = id, .origin = info.origin });
    }
    for (document.graph.nodes[0..document.graph.node_ct]) |node| graph.insertNode(.{ .op = node.op, .input_start = node.input_start, .input_count = node.input_count, .result = node.result });
    for (document.graph.input_refs[0..document.graph.input_ref_ct]) |id| graph.insertRef(id);
    for (document.graph.outputs[0..document.graph.output_ct]) |id| graph.insertOutput(id);
    for (document.graph.sources, 0..) |entry, id| if (entry) |source| graph.insertSource(id, source);
    inferLayouts(&graph);
    return graph;
}

fn inferLayouts(graph: anytype) void {
    const G = @TypeOf(graph.*);
    const dependencies = Traversal.Dependencies(G.bounds).build(graph.*);
    for (dependencies.topological_order[0..graph.node_ct]) |id| {
        const node = graph.nodes[id].?;
        if (node.op != .view) continue;
        var inputs = Memory.array(G.TensorInfo, Memory.bound(G.bounds, "max_input_refs"), node.input_count, undefined);
        for (0..node.input_count) |index| inputs[index] = graph.tensors[graph.input_refs[node.input_start + index].?].?;
        const result = Layout.infer(node.op.view, inputs[0..node.input_count], graph.tensors[node.result].?.shape, G.max_rank);
        graph.tensors[node.result].?.shape = result.shape;
        graph.tensors[node.result].?.layout = result.layout;
        graph.tensors[node.result].?.storage_tensor = result.storage_tensor;
    }
}
