const Memory = @import("../memory.zig");
const Set = @import("../node_set.zig").Set;
const std = @import("std");
const Structural = @import("../../ir/structural.zig");
const Graph = @import("../../core/graph.zig");
const Semantic = @import("../../operations/semantic.zig");
const Tensor = @import("../../core/tensor.zig");
const layout_ops = @import("../../kernels/layout.zig");
const matmul = @import("../planning/contraction.zig");
const Facts = @import("semantic.zig").Facts;

pub const LayoutRegime = enum {
    canonical,
    mixed,
    propagated,
    unpacked,
};

/// A physical layout condition advertised by an implementation candidate.
pub fn LayoutRequirement(comptime max_rank: ?usize) type {
    return struct {
        tensor: Tensor.Id,
        layout: ?Tensor.Layout(max_rank) = null,
        contiguous: bool = false,
    };
}

/// The physical representation produced by an implementation candidate.
pub fn LayoutResult(comptime max_rank: ?usize) type {
    return struct {
        tensor: Tensor.Id,
        layout: Tensor.Layout(max_rank),
    };
}

pub fn LayoutGroup(comptime capacity: ?Graph.Capacity) type {
    return struct {
        anchor_tensor: Tensor.Id,
        tensors: Set(Memory.bound(capacity, "max_tensors")) = .{},
        tensor_count: usize = 0,
    };
}

pub fn LayoutSelection(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn workspace(value: @This()) @This() {
            var result = value;
            result.results = Memory.array(?LayoutResult(Memory.rank(capacity)), if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            result.tensor_region = Memory.array(?usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            result.groups = Memory.array(?*const LayoutGroup(capacity), if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            return result;
        }
        results: Memory.Array(?LayoutResult(Memory.rank(capacity)), if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
        tensor_region: Memory.Array(?usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
        groups: Memory.Array(?*const LayoutGroup(capacity), if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
        region_count: usize = 0,
    };
}

pub fn LayoutCandidate(comptime capacity: ?Graph.Capacity) type {
    return struct {
        regime: LayoutRegime,
        regions: LayoutSelection(capacity),
    };
}

pub fn LayoutCandidates(comptime capacity: ?Graph.Capacity) type {
    return struct {
        values: [3]?LayoutCandidate(capacity) = @splat(null),
        count: usize = 0,

        fn add(candidates: *@This(), candidate: LayoutCandidate(capacity)) void {
            candidates.values[candidates.count] = candidate;
            candidates.count += 1;
        }
    };
}

pub fn LayoutAnalysis(comptime capacity: ?Graph.Capacity) type {
    return struct {
        const SemanticGraph = Graph.Graph(capacity, Semantic.Op);
        const Analysis = Facts(capacity);

        pub fn analyze(semantic_graph: SemanticGraph, analysis: Analysis) LayoutCandidates(capacity) {
            var candidates: LayoutCandidates(capacity) = Memory.init(LayoutCandidates(capacity));
            candidates.add(.{ .regime = .canonical, .regions = .workspace(.{}) });
            const propagated = propagate(semantic_graph, analysis, true);
            const selection = partitionChanges(semantic_graph, propagated);
            if (selection.region_count != 0) {
                candidates.add(.{ .regime = .propagated, .regions = selection });
            }
            const unpacked = propagate(semantic_graph, analysis, false);
            const unpacked_selection = partitionChanges(semantic_graph, unpacked);
            if (unpacked_selection.region_count != 0 and !Structural.equal(unpacked_selection.results, selection.results)) {
                candidates.add(.{ .regime = .unpacked, .regions = unpacked_selection });
            }
            return candidates;
        }

        pub fn applySelection(
            semantic_graph: SemanticGraph,
            selection: LayoutSelection(capacity),
        ) SemanticGraph {
            if (selection.region_count == 0) return semantic_graph;
            var graph = semantic_graph.clone();
            for (selection.results[0..semantic_graph.tensor_ct], 0..) |maybe_result, tensor_id| {
                if (maybe_result) |result| {
                    if (result.tensor != tensor_id) Memory.fail("layout result is stored under the wrong tensor identity");
                    graph.tensors[tensor_id].?.layout = result.layout;
                }
            }
            return graph;
        }

        fn partitionChanges(canonical: SemanticGraph, propagated: SemanticGraph) LayoutSelection(capacity) {
            var selection: LayoutSelection(capacity) = Memory.init(LayoutSelection(capacity));
            var changed: Memory.Array(bool, if (capacity) |c| c.max_tensors else null) = Memory.array(bool, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, false);
            for (0..canonical.tensor_ct) |tensor_id| {
                const canonical_info = canonical.tensors[tensor_id].?;
                const propagated_info = propagated.tensors[tensor_id].?;
                if (!sameLayout(canonical_info, propagated_info)) {
                    changed[tensor_id] = true;
                    selection.results[tensor_id] = .{
                        .tensor = tensor_id,
                        .layout = propagated_info.layout,
                    };
                }
            }

            var groups: Memory.Array(?LayoutGroup(capacity), if (capacity) |c| c.max_tensors else null) = Memory.array(?LayoutGroup(capacity), if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            var storage_region: Memory.Array(?usize, if (capacity) |c| c.max_tensors else null) = Memory.array(?usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
            for (0..canonical.tensor_ct) |tensor_id| {
                if (!changed[tensor_id]) continue;
                const storage_tensor = propagated.tensors[tensor_id].?.storage_tensor;
                const region_id = storage_region[storage_tensor] orelse blk: {
                    const id = selection.region_count;
                    storage_region[storage_tensor] = id;
                    groups[id] = .{ .anchor_tensor = tensor_id };
                    selection.region_count += 1;
                    break :blk id;
                };
                const group = &groups[region_id].?;
                group.tensors.set(tensor_id);
                group.tensor_count += 1;
                selection.tensor_region[tensor_id] = region_id;
            }
            for (0..selection.region_count) |region_id| {
                const frozen = groups[region_id].?;
                selection.groups[region_id] = Memory.freeze(frozen);
            }
            return selection;
        }

        fn sameLayout(lhs: SemanticGraph.TensorInfo, rhs: SemanticGraph.TensorInfo) bool {
            return lhs.layout.offset == rhs.layout.offset and
                std.mem.eql(isize, lhs.layout.strides[0..lhs.shape.rank], rhs.layout.strides[0..rhs.shape.rank]);
        }

        fn propagate(raw: SemanticGraph, analysis: Analysis, pack_weights: bool) SemanticGraph {
            var graph: SemanticGraph = .init();

            for (0..raw.tensor_ct) |tensor_id| {
                const inserted = graph.insertTensor(raw.tensors[tensor_id].?);
                if (inserted != tensor_id) Memory.fail("optimization changed tensor order");
            }
            for (0..raw.sources.len) |source_index| {
                if (raw.sources[source_index]) |source| graph.insertSource(source_index, source);
            }

            // Resolve layouts along dependencies. Tensor and node identifiers
            // remain stable identities and do not define evaluation order.
            for (analysis.dependencies.topological_order[0..raw.node_ct]) |node_id| {
                const node = raw.nodes[node_id].?;
                const input_ids = raw.input_refs[node.input_start..][0..node.input_count];
                var result = graph.tensors[node.result].?;

                switch (node.op) {
                    .view => |view| blk: {
                        const InputInfos = Memory.Array(SemanticGraph.TensorInfo, if (capacity) |c| c.max_input_refs else null);
                        var inputs: InputInfos = Memory.array(SemanticGraph.TensorInfo, Memory.bound(capacity, "max_input_refs"), node.input_count, undefined);
                        for (0..node.input_count) |input_index| {
                            inputs[input_index] = graph.tensors[input_ids[input_index].?].?;
                        }
                        const inferred = layout_ops.infer(view, inputs[0..node.input_count], result.shape, Memory.rank(capacity));
                        result.shape = inferred.shape;
                        result.layout = inferred.layout;
                        result.storage_tensor = inferred.storage_tensor;
                        break :blk;
                    },
                    .compute => |compute| blk: {
                        result.layout = computeLayout(compute, &graph, input_ids, result.shape, analysis, pack_weights);
                        break :blk;
                    },
                }
                graph.tensors[node.result] = result;
            }

            // Preserve semantic node identities after all dependency-ordered
            // metadata has been resolved.
            for (0..raw.node_ct) |node_id| {
                const node = raw.nodes[node_id].?;
                const input_ids = raw.input_refs[node.input_start..][0..node.input_count];
                for (0..node.input_count) |input_index| graph.insertRef(input_ids[input_index].?);
                graph.insertNode(.{
                    .op = node.op,
                    .input_start = graph.input_ref_ct - node.input_count,
                    .input_count = node.input_count,
                    .result = node.result,
                });
            }

            for (0..raw.output_ct) |output_index| graph.insertOutput(raw.outputs[output_index].?);
            return graph;
        }

        fn computeLayout(
            op: Semantic.Op.Compute,
            graph: *SemanticGraph,
            input_ids: []const ?Tensor.Id,
            shape: Tensor.Shape(Memory.rank(capacity)),
            analysis: Analysis,
            pack_weights: bool,
        ) Tensor.Layout(Memory.rank(capacity)) {
            return switch (op) {
                .matmul => matmul.selectOutputLayout(capacity, graph, input_ids[0].?, input_ids[1].?, shape, analysis, pack_weights),
                .where => preserveBatchLayout(graph, input_ids[1].?, shape),
                .contiguous, .pad, .shift, .slice_loop, .sum, .mean, .min, .max, .concat => .contiguous(shape),
                else => preserveBatchLayout(graph, input_ids[0].?, shape),
            };
        }

        fn preserveBatchLayout(
            graph: *const SemanticGraph,
            input_id: Tensor.Id,
            output_shape: Tensor.Shape(Memory.rank(capacity)),
        ) Tensor.Layout(Memory.rank(capacity)) {
            const input = graph.tensors[input_id].?;
            if (output_shape.rank == 2 and
                input.shape.rank == 2 and
                input.storage_tensor == input_id and
                input.shape.at(0) == output_shape.at(0) and
                input.shape.at(1) == output_shape.at(1) and
                isBatchLayout(input))
            {
                return .firstAxisContiguous(output_shape);
            }
            return .contiguous(output_shape);
        }

        fn isBatchLayout(info: Tensor.Info(Memory.rank(capacity))) bool {
            if (comptime capacity != null and capacity.?.max_rank < 2) return false;
            return info.shape.rank == 2 and
                info.layout.offset == 0 and
                info.layout.strides[0] == 1 and
                info.layout.strides[1] == @as(isize, @intCast(info.shape.at(0)));
        }
    };
}
