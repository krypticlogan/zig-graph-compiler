const Memory = @import("../memory.zig");
const ProgramBuilder = @import("../program_builder.zig").Builder;
const Execution = @import("../../execution/execution.zig");
const Program = @import("../../execution/program.zig").Program;
const Graph = @import("../../core/graph.zig");
const Semantic = @import("../../operations/semantic.zig");
const Analysis = @import("../analysis/root.zig");
const Diagnostics = @import("../diagnostics.zig");
const ContractionPlanner = @import("contraction.zig");
const Map = @import("map.zig");
const Reduction = @import("reduction.zig");

/// Lower one selected fusion and remap combination into an executable program.
pub fn Lowering(comptime capacity: ?Graph.Capacity) type {
    return struct {
        const SemanticGraph = Graph.Graph(capacity, Semantic.Op);
        const FusionRegions = Analysis.FusionSelection(Memory.bound(capacity, "max_nodes"));
        const RemapRegions = Analysis.RemapSelection(Memory.bound(capacity, "max_nodes"));
        const MapPlanner = Map.Planner(capacity);
        const ReductionPlanner = Reduction.Planner(capacity);

        pub fn lower(
            source_graph: SemanticGraph,
            facts: *const Analysis.Facts(capacity),
            fusion_regions: FusionRegions,
            remap_regions: RemapRegions,
            contraction_strategies: Memory.Array(?ContractionPlanner.Plan.Strategy, if (capacity) |c| c.max_nodes else null),
            comptime diagnostics: Diagnostics.Options,
        ) Program(capacity, Execution.Op) {
            return blk: {
                const Trace = Diagnostics.Trace(diagnostics);
                var program: ProgramBuilder(capacity, Execution.Op) = Memory.init(ProgramBuilder(capacity, Execution.Op));
                Trace.begin(.lowering_sink_selection);
                const sinks = MapPlanner.selectSinks(source_graph, facts, fusion_regions, remap_regions);
                Trace.end(.lowering_sink_selection, .{});

                Trace.begin(.lowering_invocations);
                for (facts.dependencies.topological_order[0..source_graph.node_ct]) |node_id| {
                    if (remap_regions.node_region[node_id]) |region_id| {
                        const group = remap_regions.groups[region_id].?;
                        if (node_id != group.root_node) continue;
                        const Planned = MapPlanner.planRemap(source_graph, facts, group, fusion_regions, sinks);
                        insertInvocation(
                            &program,
                            .{ .compute = .{ .kernel = .{ .map = Planned.kernel_plan } } },
                            Planned.input_ids,
                            Planned.output_ids,
                        );
                        continue;
                    }
                    if (fusion_regions.node_region[node_id]) |region| {
                        switch (region) {
                            .reduction => |region_id| {
                                const group = fusion_regions.reduction_storage[region_id].?;
                                if (node_id != group.emit_node) continue;
                                const Planned = ReductionPlanner.plan(source_graph, group);
                                insertInvocation(
                                    &program,
                                    .{ .compute = .{ .kernel = .{ .reduction = Planned.kernel_plan } } },
                                    Planned.input_ids,
                                    Planned.output_ids,
                                );
                            },
                            .map => |map_id| {
                                const group = fusion_regions.map_storage[map_id].?;
                                if (node_id != group.root_node) continue;
                                if (sinks[group.root_node]) continue;
                                const Planned = MapPlanner.planMap(source_graph, group);
                                insertInvocation(
                                    &program,
                                    .{ .compute = .{ .kernel = .{ .map = Planned.kernel_plan } } },
                                    Planned.input_ids,
                                    Planned.output_ids,
                                );
                            },
                        }
                        continue;
                    }

                    const node = source_graph.nodes[node_id].?;
                    if (node.op == .view and
                        MapPlanner.sunkMapGroupForTensor(source_graph, node.result, fusion_regions, sinks) != null)
                    {
                        continue;
                    }
                    const executable: Execution.Op = switch (node.op) {
                        .view => |view| .{ .view = view },
                        .compute => |compute| .{ .compute = planCompute(compute, &source_graph, node, contraction_strategies[node_id]) },
                    };
                    var inputs: Memory.Array(usize, if (capacity) |c| c.max_input_refs else null) = Memory.array(usize, if (capacity) |c| c.max_input_refs else null, Memory.sizes().max_input_refs, undefined);
                    for (0..node.input_count) |input_index| {
                        inputs[input_index] = source_graph.input_refs[node.input_start + input_index].?;
                    }
                    insertInvocation(&program, executable, inputs[0..node.input_count], &.{node.result});
                }
                Trace.end(.lowering_invocations, .{ .nodes = program.nodes.len });

                Trace.begin(.lowering_finish);
                const finished = program.finish(source_graph);
                Trace.end(.lowering_finish, .{ .nodes = finished.node_ct, .program_bytes = @sizeOf(@TypeOf(finished)) });
                break :blk finished;
            };
        }

        fn insertInvocation(
            program: *ProgramBuilder(capacity, Execution.Op),
            op: Execution.Op,
            inputs: []const usize,
            outputs: []const usize,
        ) void {
            program.append(op, inputs, outputs);
        }

        fn planCompute(
            compute: Semantic.Op.Compute,
            graph: anytype,
            node: anytype,
            strategy: ?ContractionPlanner.Plan.Strategy,
        ) Execution.ExecutableCompute {
            return switch (compute) {
                .matmul => blk: {
                    const lhs_id = graph.input_refs[node.input_start].?;
                    const rhs_id = graph.input_refs[node.input_start + 1].?;
                    const Planned = ContractionPlanner.planned(capacity, graph, lhs_id, rhs_id, node.result, strategy);
                    break :blk .{ .kernel = .{ .contraction = Planned.kernel_plan } };
                },
                else => .{ .direct = compute },
            };
        }
    };
}
