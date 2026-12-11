const Memory = @import("../memory.zig");
const std = @import("std");
const Structural = @import("../../ir/structural.zig");
const Graph = @import("../../core/graph.zig");
const Semantic = @import("../../operations/semantic.zig");
const ShiftCoordinates = @import("../../operations/coordinates.zig");
const Analysis = @import("../analysis/root.zig");
const RegionAccess = @import("../optimization/regions/access.zig");
const ExpressionBuilder = @import("expression.zig");
const Region = @import("../optimization/regions/root.zig");
const Expression = @import("../optimization/fusion/expression.zig");
const ExpressionProgram = Expression.Program;

/// Concrete execution choice for a logical map-family region.
pub const Plan = @import("../../ir/kernel.zig").Map;

pub const Planned = struct {
    input_ids: []const usize,
    output_ids: []const usize,
    kernel_plan: Plan,
};

pub fn Planner(comptime capacity: ?Graph.Capacity) type {
    return struct {
        const FusionRegions = Analysis.FusionSelection(Memory.bound(capacity, "max_nodes"));
        const RemapRegions = Analysis.RemapSelection(Memory.bound(capacity, "max_nodes"));
        const GraphFacts = *const Analysis.Facts(capacity);
        pub const SinkSelection = Memory.Array(bool, if (capacity) |c| c.max_nodes else null);

        pub fn selectSinks(graph: anytype, facts: GraphFacts, fusion_regions: FusionRegions, remap_regions: RemapRegions) SinkSelection {
            var selected: SinkSelection = Memory.array(bool, Memory.bound(capacity, "max_nodes"), graph.node_ct, false);
            for (fusion_regions.map_storage[0..fusion_regions.map_count]) |entry| {
                const group = entry.?;
                selected[group.root_node] = canSink(graph, facts, group, remap_regions);
            }
            return selected;
        }

        pub fn canSink(graph: anytype, facts: GraphFacts, group: anytype, remap_regions: RemapRegions) bool {
            const root_tensor = graph.nodes[group.root_node].?.result;
            const root = graph.tensors[root_tensor].?;
            if (root.storage_tensor != root_tensor or root.layout.offset != 0 or !isContiguous(root)) return false;

            // A single-use chain prevents recomputation of a shared producer.
            // Views may carry the value forward only when their logical access
            // is represented by the same coordinate facts used by remaps.
            var tensor_id = root_tensor;
            for (0..graph.tensor_ct) |_| {
                if (facts.is_output[tensor_id] or facts.use_counts[tensor_id] != 1) return false;
                const consumer_id = facts.dependencies.consumersOf(tensor_id)[0].node;
                if (group.nodes.isSet(consumer_id)) return false;
                const consumer = graph.nodes[consumer_id].?;
                if (consumer.op == .view) {
                    if (facts.coordinates.forNode(consumer_id) == null or
                        graph.tensors[consumer.result].?.storage_tensor != root_tensor) return false;
                    tensor_id = consumer.result;
                    continue;
                }

                const region_id = remap_regions.node_region[consumer_id] orelse return false;
                const sink_node = remap_regions.groups[region_id].?.root_node;
                if (facts.coordinates.forNode(consumer_id) == null and consumer.op.compute != .slice_loop) return false;
                if (facts.dependencies.topological_rank[group.root_node] >= facts.dependencies.topological_rank[consumer_id] or
                    facts.dependencies.topological_rank[consumer_id] > facts.dependencies.topological_rank[sink_node]) return false;
                const sink = graph.nodes[sink_node].?.result;
                const destination = graph.tensors[sink].?;
                // A moved store needs exclusive destination storage, no source
                // alias, and the region's established write order.
                return destination.storage_tensor == sink and
                    destination.storage_tensor != root_tensor and
                    destination.layout.offset == 0 and isContiguous(destination);
            }
            return false;
        }

        pub fn planMap(graph: anytype, group: anytype) Planned {
            const built = buildMap(graph, group);

            const input_ids = built.inputs[0..built.input_count];
            const output_ids = built.outputs[0..];
            const instructions = built.instructions[0..built.instruction_count];
            const stores = built.stores;
            const axis_order = built.axis_order[0..built.axis_count];
            const loads = mapLoads(input_ids.len, .logical);
            const domain_shape = graph.tensors[output_ids[0]].?.shape.dims[0..graph.tensors[output_ids[0]].?.shape.rank];

            const kernel_plan: Plan = .{
                .region = .{
                    .domain = .{ .shape = domain_shape },
                    .loads = loads,
                    .body = .{ .expression = .{ .instructions = instructions } },
                    .stores = &stores,
                },
                .strategy = .{ .traversal = .{
                    .axis_order = axis_order,
                    .traversal = built.traversal,
                    .vector_axis = built.vector_axis,
                    .vector_width = built.vector_width,
                } },
            };

            return .{
                .input_ids = Memory.copy(usize, input_ids[0..]),
                .output_ids = Memory.copy(usize, output_ids[0..]),
                .kernel_plan = Memory.clone(kernel_plan),
            };
        }

        pub fn planRemap(
            graph: anytype,
            facts: GraphFacts,
            group: anytype,
            fusion_regions: FusionRegions,
            sinks: SinkSelection,
        ) Planned {
            const root = graph.nodes[group.root_node].?;
            if (root.op.compute == .slice_loop and canUseLoopPlan(graph, root)) {
                return PlannedLoopRemap(graph, group, root, fusion_regions, sinks);
            }
            const segment_count = group.segment_count;
            const built = buildRemap(
                graph,
                facts,
                group,
                root.result,
                segment_count,
                fusion_regions,
                sinks,
            );
            if (inferLoopFromSegments(graph, root, built)) |loop| {
                return PlannedInferredLoopRemap(graph, root, built, loop);
            }

            const input_ids = built.inputs[0..built.input_count];
            const output_ids = [1]usize{root.result};
            const segments = built.segments;
            const instructions = built.instructions[0..built.instruction_count];
            const loads = mapLoads(
                input_ids.len,
                if (instructions.len == 0) .segmented else .composed,
            );
            const stores = [_]RegionAccess.Store{.{
                .output = 0,
                .access = .segmented,
                .value = .transfer,
            }};
            const domain_shape = graph.tensors[root.result].?.shape.dims[0..graph.tensors[root.result].?.shape.rank];

            const kernel_plan: Plan = .{
                .region = .{
                    .domain = .{ .shape = domain_shape },
                    .loads = loads,
                    .body = if (instructions.len == 0)
                        .transfer
                    else
                        .{ .expression_transfer = .{ .instructions = instructions } },
                    .stores = &stores,
                },
                .strategy = .{ .segmented = .{
                    .segments = segments,
                    .vector_width = (graph.tensors[root.result].?.dtype).vectorLength() orelse 1,
                } },
            };

            return .{
                .input_ids = Memory.copy(usize, input_ids[0..]),
                .output_ids = Memory.copy(usize, output_ids[0..]),
                .kernel_plan = Memory.clone(kernel_plan),
            };
        }

        const InferredLoop = struct {
            offsets: [][Plan.SegmentedPlan.max_rank]isize,
            boundaries: []Plan.LoopPlan.Boundary,
            source_tensor: usize,
        };

        fn PlannedInferredLoopRemap(
            graph: anytype,
            root: anytype,
            built: anytype,
            loop: anytype,
        ) Planned {
            const output = graph.tensors[root.result].?;
            const iteration_count = output.shape.at(output.shape.rank - 1);

            const has_expression = built.instruction_count != 0;
            const source_input = [_]usize{loop.source_tensor};
            const input_ids: []const usize = if (has_expression) built.inputs[0..built.input_count] else &source_input;
            const output_ids = [1]usize{root.result};
            const instructions = built.instructions[0..built.instruction_count];
            const offset_storage = loop.offsets;
            const iterations = makeInferredLoopIterations(iteration_count, output.shape.rank, offset_storage, loop.boundaries);
            const loads = mapLoads(input_ids.len, .loop);
            const stores = [_]RegionAccess.Store{.{
                .output = 0,
                .access = .loop,
                .value = .transfer,
            }};
            const domain_shape = output.shape.dims[0..output.shape.rank];

            const kernel_plan: Plan = .{
                .region = .{
                    .domain = .{ .shape = domain_shape },
                    .loads = loads,
                    .body = if (has_expression)
                        .{ .expression_transfer = .{ .instructions = instructions } }
                    else
                        .transfer,
                    .stores = &stores,
                },
                .strategy = .{ .loop = .{
                    .axis = @intCast(output.shape.rank - 1),
                    .iterations = iterations,
                    .value = if (has_expression) built.segments[0].expression_value.? else .{ .input = 0 },
                    .vector_width = inferredLoopVectorWidth(graph, output, built),
                } },
            };

            return .{
                .input_ids = Memory.copy(usize, input_ids[0..]),
                .output_ids = Memory.copy(usize, output_ids[0..]),
                .kernel_plan = Memory.clone(kernel_plan),
            };
        }

        fn makeInferredLoopIterations(
            iteration_count: usize,
            rank: usize,
            offsets: []const [Plan.SegmentedPlan.max_rank]isize,
            boundaries: []const Plan.LoopPlan.Boundary,
        ) []const Plan.LoopPlan.Iteration {
            const iterations = Memory.alloc(Plan.LoopPlan.Iteration, iteration_count);
            for (0..iteration_count) |index| {
                iterations[index] = .{
                    .offsets = offsets[index][0 .. rank - 1],
                    .boundary = boundaries[index],
                };
            }
            return iterations;
        }

        fn inferLoopFromSegments(
            graph: anytype,
            root: anytype,
            built: anytype,
        ) ?InferredLoop {
            if (root.op.compute != .concat) return null;
            const output = graph.tensors[root.result].?;
            if (output.shape.rank < 2 or root.op.compute.concat.axis != output.shape.rank - 1 or !isContiguous(output)) return null;
            const rank = output.shape.rank;
            const loop_axis = rank - 1;
            const iteration_count = output.shape.at(loop_axis);
            if (iteration_count == 0 or built.segment_count == 0) return null;

            const has_expression = built.instruction_count != 0;
            const value: ?Expression.Program.ValueRef = if (has_expression)
                built.segments[0].expression_value orelse return null
            else
                null;
            const source_tensor = graph.tensors[built.source_tensors[0]].?.storage_tensor;
            const source_info = graph.tensors[source_tensor].?;
            if (!std.mem.eql(usize, source_info.shape.slice(), output.shape.slice())) return null;
            const pull_offsets = Memory.alloc([Plan.SegmentedPlan.max_rank]isize, iteration_count);
            @memset(pull_offsets, @splat(0));
            const best_elements = Memory.alloc(usize, iteration_count);
            @memset(best_elements, 0);
            const pull_redirects = Memory.alloc(?usize, iteration_count);
            @memset(pull_redirects, null);
            var has_redirect = false;

            for (built.segments, built.source_tensors) |segment, segment_source| {
                if (segment.extents[loop_axis] != 1) return null;
                if (has_expression) {
                    if (segment.expression_value == null or !Structural.equal(segment.expression_value.?, value.?) or
                        segment.expression_rank != rank)
                    {
                        return null;
                    }
                } else if (segment.expression_value != null or graph.tensors[segment_source].?.storage_tensor != source_tensor) {
                    return null;
                }
                const destination = decodeContiguousOffset(segment.destination_offset, output.shape.slice()) orelse return null;
                const source_shape = if (has_expression) segment.expression_shape[0..rank] else source_info.shape.slice();
                if (!std.mem.eql(usize, source_shape, output.shape.slice())) return null;
                const source_offset = if (has_expression) segment.expression_offset else segment.source_offset;
                const source = decodeContiguousOffset(source_offset, source_shape) orelse return null;
                for (0..rank) |axis| {
                    const stride = contiguousStride(output.shape.slice(), axis);
                    const source_stride = if (has_expression) segment.expression_strides[axis] else segment.source_strides[axis];
                    if (segment.extents[axis] > 1 and
                        (segment.destination_strides[axis] != stride or source_stride != stride))
                    {
                        return null;
                    }
                }
                const destination_channel = destination[loop_axis];
                const source_channel = source[loop_axis];
                if (destination_channel >= iteration_count or source_channel >= iteration_count) return null;
                if (source_channel != destination_channel) {
                    has_redirect = true;
                    for (0..loop_axis) |axis| if (source[axis] != destination[axis]) return null;
                    if (pull_redirects[destination_channel]) |existing| {
                        if (existing != source_channel) return null;
                    } else {
                        pull_redirects[destination_channel] = source_channel;
                    }
                    continue;
                }
                const elements = segment.elementCount();
                if (elements > best_elements[destination_channel]) {
                    best_elements[destination_channel] = elements;
                    for (0..loop_axis) |axis| {
                        pull_offsets[destination_channel][axis] = @as(isize, @intCast(source[axis])) -
                            @as(isize, @intCast(destination[axis]));
                    }
                }
            }
            for (best_elements) |elements| if (elements == 0) return null;

            var inferred: InferredLoop = .{
                .offsets = Memory.alloc([Plan.SegmentedPlan.max_rank]isize, iteration_count),
                .boundaries = Memory.alloc(Plan.LoopPlan.Boundary, iteration_count),
                .source_tensor = source_tensor,
            };
            if (has_redirect) {
                const inverse = Memory.alloc(?usize, iteration_count);
                @memset(inverse, null);
                for (0..iteration_count) |channel| {
                    const redirect = pull_redirects[channel] orelse if (allZero(pull_offsets[channel][0..loop_axis])) channel else return null;
                    if (inverse[redirect] != null) return null;
                    inverse[redirect] = channel;
                }
                for (0..iteration_count) |channel| {
                    const target = inverse[channel] orelse return null;
                    for (0..loop_axis) |axis| {
                        if (pull_offsets[target][axis] == std.math.minInt(isize)) return null;
                        inferred.offsets[channel][axis] = -pull_offsets[channel][axis];
                        if (pull_offsets[channel][axis] != -pull_offsets[target][axis]) return null;
                    }
                    inferred.boundaries[channel] = .{ .redirect = target };
                }
            } else {
                for (0..iteration_count) |channel| {
                    for (0..loop_axis) |axis| inferred.offsets[channel][axis] = -pull_offsets[channel][axis];
                    inferred.boundaries[channel] = .wrap;
                }
            }

            for (built.segments) |segment| {
                const destination = decodeContiguousOffset(segment.destination_offset, output.shape.slice()).?;
                const source_offset = if (has_expression) segment.expression_offset else segment.source_offset;
                const source = decodeContiguousOffset(source_offset, output.shape.slice()).?;
                const channel = destination[loop_axis];
                if (has_redirect and source[loop_axis] != channel) continue;
                if (source[loop_axis] != channel) return null;
                for (0..loop_axis) |axis| {
                    const delta = @as(isize, @intCast(source[axis])) - @as(isize, @intCast(destination[axis]));
                    if (has_redirect) {
                        if (delta != pull_offsets[channel][axis]) return null;
                    } else if (@mod(delta - pull_offsets[channel][axis], @as(isize, @intCast(output.shape.at(axis)))) != 0) {
                        return null;
                    }
                }
            }
            return inferred;
        }

        fn inferredLoopVectorWidth(graph: anytype, output: anytype, built: anytype) usize {
            const suggested = (output.dtype).vectorLength() orelse 1;
            return if (output.shape.at(output.shape.rank - 1) >= suggested and
                loopInputsSupportVectorAxis(graph, output, built, output.shape.rank - 1))
                suggested
            else
                1;
        }

        fn decodeContiguousOffset(
            offset: usize,
            shape: []const usize,
        ) ?[Plan.SegmentedPlan.max_rank]usize {
            var elements: usize = 1;
            for (shape) |extent| elements *= extent;
            if (offset >= elements) return null;
            var coordinates: [Plan.SegmentedPlan.max_rank]usize = @splat(0);
            var remaining = offset;
            var axis = shape.len;
            while (axis > 0) {
                axis -= 1;
                coordinates[axis] = remaining % shape[axis];
                remaining /= shape[axis];
            }
            return coordinates;
        }

        fn contiguousStride(shape: []const usize, axis: usize) isize {
            var stride: usize = 1;
            for (shape[axis + 1 ..]) |extent| stride *= extent;
            return @intCast(stride);
        }

        fn allZero(values: []const isize) bool {
            for (values) |value| if (value != 0) return false;
            return true;
        }

        fn PlannedLoopRemap(
            graph: anytype,
            group: anytype,
            root: anytype,
            fusion_regions: FusionRegions,
            sinks: SinkSelection,
        ) Planned {
            _ = group;
            const attrs = root.op.compute.slice_loop;
            const built = buildLoopRemap(graph, root, fusion_regions, sinks);

            const input_ids = built.inputs[0..built.input_count];
            const output_ids = [1]usize{root.result};
            const instructions = built.instructions[0..built.instruction_count];
            const iterations = built.iterations;
            const loads = mapLoads(input_ids.len, .loop);
            const stores = [_]RegionAccess.Store{.{
                .output = 0,
                .access = .loop,
                .value = .transfer,
            }};
            const domain_shape = graph.tensors[root.result].?.shape.dims[0..graph.tensors[root.result].?.shape.rank];

            const kernel_plan: Plan = .{
                .region = .{
                    .domain = .{ .shape = domain_shape },
                    .loads = loads,
                    .body = if (instructions.len == 0)
                        .transfer
                    else
                        .{ .expression_transfer = .{ .instructions = instructions } },
                    .stores = &stores,
                },
                .strategy = .{ .loop = .{
                    .axis = @intCast(attrs.axis),
                    .iterations = iterations,
                    .value = built.value,
                    .vector_width = built.vector_width,
                } },
            };

            return .{
                .input_ids = Memory.copy(usize, input_ids[0..]),
                .output_ids = Memory.copy(usize, output_ids[0..]),
                .kernel_plan = Memory.clone(kernel_plan),
            };
        }

        fn LoopBuildResult() type {
            return struct {
                pub fn workspace(value: @This()) @This() {
                    var result = value;
                    result.inputs = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, undefined);
                    result.instructions = Memory.array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.values = Memory.array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
                    return result;
                }
                inputs: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(undefined) else &.{},
                input_count: usize = 0,
                instructions: Memory.Array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                instruction_count: usize = 0,
                values: Memory.Array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
                iterations: []Plan.LoopPlan.Iteration = undefined,
                value: Expression.Program.ValueRef = .{ .input = 0 },
                vector_width: usize = 1,
            };
        }

        fn buildLoopRemap(
            graph: anytype,
            root: anytype,
            fusion_regions: FusionRegions,
            sinks: SinkSelection,
        ) LoopBuildResult() {
            const attrs = root.op.compute.slice_loop;
            const input_id = graph.input_refs[root.input_start].?;
            var built = LoopBuildResult().workspace(.{ .iterations = Memory.alloc(Plan.LoopPlan.Iteration, attrs.iterations.len) });
            if (sunkMapGroupForTensor(graph, input_id, fusion_regions, sinks)) |map_group| {
                built.value = ExpressionBuilder.buildValue(graph, map_group.nodes, input_id, &built);
            } else {
                built.value = ExpressionBuilder.addInput(input_id, &built);
            }

            const redirect_mode = attrs.iterations[0].boundary == .redirect;
            for (attrs.iterations, 0..) |iteration, channel| {
                built.iterations[channel].offsets = iteration.offsets;
                built.iterations[channel].boundary = if (!redirect_mode)
                    .wrap
                else blk: {
                    var target: ?usize = null;
                    for (attrs.iterations, 0..) |candidate, destination_channel| {
                        if (candidate.boundary.redirect == channel) target = destination_channel;
                    }
                    break :blk .{ .redirect = target.? };
                };
            }

            const output = graph.tensors[root.result].?;
            const suggested = (output.dtype).vectorLength() orelse 1;
            built.vector_width = if (@as(usize, @intCast(attrs.axis)) == output.shape.rank - 1 and
                attrs.iterations.len >= suggested and
                loopInputsSupportVectorAxis(graph, output, &built, @intCast(attrs.axis)))
                suggested
            else
                1;
            return built;
        }

        fn canUseLoopPlan(graph: anytype, root: anytype) bool {
            const attrs = root.op.compute.slice_loop;
            const output = graph.tensors[root.result].?;
            if (attrs.axis != output.shape.rank - 1 or attrs.iterations.len == 0) return false;
            const redirect_mode = attrs.iterations[0].boundary == .redirect;
            const seen = Memory.alloc(bool, attrs.iterations.len);
            @memset(seen, false);
            for (attrs.iterations) |iteration| {
                if ((iteration.boundary == .redirect) != redirect_mode) return false;
                if (iteration.boundary == .redirect) {
                    const redirect = iteration.boundary.redirect;
                    if (redirect >= seen.len or seen[redirect]) return false;
                    seen[redirect] = true;
                } else if (iteration.boundary != .wrap) return false;
            }
            if (redirect_mode) {
                for (attrs.iterations) |iteration| {
                    const opposite = attrs.iterations[iteration.boundary.redirect];
                    for (iteration.offsets, opposite.offsets) |offset, opposite_offset| {
                        if (opposite_offset == std.math.minInt(isize)) return false;
                        if (offset != -opposite_offset) return false;
                    }
                }
            }
            return true;
        }

        fn loopInputsSupportVectorAxis(
            graph: anytype,
            domain: anytype,
            built: anytype,
            axis: usize,
        ) bool {
            for (built.inputs[0..built.input_count]) |input_id| {
                const input = graph.tensors[input_id].?;
                const leading_axes = domain.shape.rank - input.shape.rank;
                if (axis < leading_axes) continue;
                const input_axis = axis - leading_axes;
                if (input.shape.at(input_axis) == 1 and domain.shape.at(axis) != 1) continue;
                if (input.layout.strides[input_axis] != 1) return false;
            }
            return true;
        }

        fn mapLoads(count: usize, access: RegionAccess.Access) []const RegionAccess.Load {
            const loads = Memory.alloc(RegionAccess.Load, count);
            for (0..count) |index| loads[index] = .{ .input = index, .access = access };
            return loads;
        }

        fn RemapBuildResult() type {
            return struct {
                pub fn workspace(value: @This()) @This() {
                    var result = value;
                    result.inputs = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, undefined);
                    result.instructions = Memory.array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.values = Memory.array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
                    return result;
                }
                inputs: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(undefined) else &.{},
                input_count: usize = 0,
                segments: []Plan.SegmentedPlan.Segment = undefined,
                source_tensors: []usize = undefined,
                segment_count: usize = 0,
                instructions: Memory.Array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                instruction_count: usize = 0,
                values: Memory.Array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
            };
        }

        fn buildRemap(
            graph: anytype,
            facts: GraphFacts,
            group: anytype,
            root_tensor: usize,
            segment_count: usize,
            fusion_regions: FusionRegions,
            sinks: SinkSelection,
        ) RemapBuildResult() {
            var built = RemapBuildResult().workspace(.{ .segments = Memory.alloc(Plan.SegmentedPlan.Segment, segment_count), .source_tensors = Memory.alloc(usize, segment_count) });
            const output = graph.tensors[root_tensor].?;
            var destination_strides: [Plan.SegmentedPlan.max_rank]isize = @splat(0);
            for (0..output.shape.rank) |axis| destination_strides[axis] = output.layout.strides[axis];
            emitRemapTensor(
                graph,
                facts,
                group,
                root_tensor,
                output.layout.offset,
                destination_strides,
                &built,
            );
            if (built.segment_count != segment_count) Memory.fail("remap segment counting disagrees with lowering");
            for (0..built.segment_count) |segment_index| {
                const source_tensor = built.source_tensors[segment_index];
                if (sunkMapGroupForTensor(graph, source_tensor, fusion_regions, sinks)) |map_group| {
                    var segment = &built.segments[segment_index];
                    const producer_tensor = graph.nodes[map_group.root_node].?.result;
                    const producer = graph.tensors[producer_tensor].?;
                    segment.expression_value = ExpressionBuilder.buildValue(
                        graph,
                        map_group.nodes,
                        producer_tensor,
                        &built,
                    );
                    segment.expression_rank = @intCast(producer.shape.rank);
                    segment.expression_offset = segment.source_offset;
                    segment.expression_strides = segment.source_strides;
                    for (0..producer.shape.rank) |axis| {
                        segment.expression_shape[axis] = producer.shape.at(axis);
                    }
                } else {
                    built.segments[segment_index].input = addRemapInput(source_tensor, &built);
                }
            }
            return built;
        }

        pub fn sunkMapGroupForTensor(
            graph: anytype,
            tensor_id: usize,
            fusion_regions: FusionRegions,
            sinks: SinkSelection,
        ) ?*const Analysis.MapGroup(Memory.bound(capacity, "max_nodes")) {
            const storage_tensor = graph.tensors[tensor_id].?.storage_tensor;
            const producer_id = switch (graph.tensors[storage_tensor].?.origin) {
                .node => |node_id| node_id,
                .source, .literal => return null,
            };
            const map_id = switch (fusion_regions.node_region[producer_id] orelse return null) {
                .map => |id| id,
                .reduction => return null,
            };
            const group = fusion_regions.map_storage[map_id].?;
            if (group.root_node != producer_id or !sinks[producer_id]) return null;
            return group;
        }

        fn emitRemapTensor(
            graph: anytype,
            facts: GraphFacts,
            group: anytype,
            tensor_id: usize,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            built: anytype,
        ) void {
            const producer_id = switch (graph.tensors[tensor_id].?.origin) {
                .node => |id| id,
                .source, .literal => {
                    emitLeaf(graph, tensor_id, destination_offset, destination_strides, built);
                    return;
                },
            };
            if (!group.nodes.isSet(producer_id)) {
                emitLeaf(graph, tensor_id, destination_offset, destination_strides, built);
                return;
            }

            const node = graph.nodes[producer_id].?;
            switch (node.op.compute) {
                .concat => {
                    const mapping = facts.coordinates.forNode(producer_id).?;
                    for (mapping.cases) |case| {
                        const guard = case.guard.?;
                        const offset: usize = @intCast(
                            @as(isize, @intCast(destination_offset)) +
                                @as(isize, @intCast(guard.start)) * destination_strides[guard.axis],
                        );
                        emitRemapTensor(graph, facts, group, case.input, offset, destination_strides, built);
                    }
                },
                .shift => emitShift(
                    graph,
                    facts.coordinates.forNode(producer_id).?,
                    destination_offset,
                    destination_strides,
                    built,
                ),
                .slice_loop => |attrs| emitSliceLoop(
                    graph,
                    node,
                    attrs,
                    destination_offset,
                    destination_strides,
                    built,
                ),
                else => unreachable,
            }
        }

        fn emitLeaf(
            graph: anytype,
            tensor_id: usize,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            built: anytype,
        ) void {
            const input = graph.tensors[tensor_id].?;
            var segment: Plan.SegmentedPlan.Segment = .{
                .input = 0,
                .rank = @intCast(input.shape.rank),
                .source_offset = input.layout.offset,
                .destination_offset = destination_offset,
                .destination_strides = destination_strides,
            };
            for (0..input.shape.rank) |axis| {
                segment.extents[axis] = input.shape.at(axis);
                segment.source_strides[axis] = input.layout.strides[axis];
            }
            built.source_tensors[built.segment_count] = tensor_id;
            built.segments[built.segment_count] = segment;
            built.segment_count += 1;
        }

        fn emitShift(
            graph: anytype,
            mapping: *const Analysis.CoordinateMapping(Memory.rank(capacity)),
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            built: anytype,
        ) void {
            const input_id = mapping.cases[0].input;
            if (mapping.shape.len == 0) {
                emitLeaf(graph, input_id, destination_offset, destination_strides, built);
                return;
            }
            const extents: [Plan.SegmentedPlan.max_rank]usize = @splat(0);
            const source_starts: [Plan.SegmentedPlan.max_rank]usize = @splat(0);
            const source_steps: [Plan.SegmentedPlan.max_rank]isize = @splat(0);
            const destination_starts: [Plan.SegmentedPlan.max_rank]usize = @splat(0);
            emitShiftAxis(
                graph,
                mapping,
                input_id,
                destination_offset,
                destination_strides,
                0,
                false,
                extents,
                source_starts,
                source_steps,
                destination_starts,
                built,
            );
        }

        fn emitSliceLoop(
            graph: anytype,
            node: anytype,
            attrs: Semantic.Op.Compute.SliceLoopAttrs,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            built: anytype,
        ) void {
            const input_id = graph.input_refs[node.input_start].?;
            const output = graph.tensors[node.result].?;
            for (attrs.iterations, 0..) |iteration, iteration_index| {
                emitSliceLoopAxis(
                    graph,
                    input_id,
                    output,
                    attrs,
                    iteration,
                    iteration_index,
                    destination_offset,
                    destination_strides,
                    0,
                    0,
                    false,
                    @splat(0),
                    @splat(0),
                    @splat(0),
                    @splat(0),
                    built,
                );
            }
        }

        fn emitSliceLoopAxis(
            graph: anytype,
            input_id: usize,
            output: anytype,
            attrs: Semantic.Op.Compute.SliceLoopAttrs,
            iteration: Semantic.Op.Compute.SliceLoopAttrs.Iteration,
            iteration_index: usize,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            axis: usize,
            offset_axis: usize,
            outside: bool,
            extents: [Plan.SegmentedPlan.max_rank]usize,
            source_starts: [Plan.SegmentedPlan.max_rank]usize,
            source_steps: [Plan.SegmentedPlan.max_rank]isize,
            destination_starts: [Plan.SegmentedPlan.max_rank]usize,
            built: anytype,
        ) void {
            const loop_axis: usize = @intCast(attrs.axis);
            if (axis == loop_axis) {
                var next_extents = extents;
                var next_source_starts = source_starts;
                var next_source_steps = source_steps;
                var next_destination_starts = destination_starts;
                next_extents[axis] = 1;
                next_source_starts[axis] = iteration_index;
                next_source_steps[axis] = 1;
                next_destination_starts[axis] = iteration_index;
                emitSliceLoopNextAxis(
                    graph,
                    input_id,
                    output,
                    attrs,
                    iteration,
                    iteration_index,
                    destination_offset,
                    destination_strides,
                    axis,
                    offset_axis,
                    outside,
                    next_extents,
                    next_source_starts,
                    next_source_steps,
                    next_destination_starts,
                    built,
                );
                return;
            }

            const runs = ShiftCoordinates.runsSlice(
                output.shape.at(axis),
                iteration.offsets[offset_axis],
                sliceLoopBoundary(iteration.boundary),
            );
            for (0..runs.len) |run_index| {
                const run = runs[run_index];
                var next_extents = extents;
                var next_source_starts = source_starts;
                var next_source_steps = source_steps;
                var next_destination_starts = destination_starts;
                next_extents[axis] = run.length;
                next_destination_starts[axis] = run.output_start;
                if (run.source_start) |start| {
                    next_source_starts[axis] = start;
                    next_source_steps[axis] = run.source_step;
                }
                emitSliceLoopNextAxis(
                    graph,
                    input_id,
                    output,
                    attrs,
                    iteration,
                    iteration_index,
                    destination_offset,
                    destination_strides,
                    axis,
                    offset_axis + 1,
                    outside or run.source_start == null,
                    next_extents,
                    next_source_starts,
                    next_source_steps,
                    next_destination_starts,
                    built,
                );
            }
        }

        fn emitSliceLoopNextAxis(
            graph: anytype,
            input_id: usize,
            output: anytype,
            attrs: Semantic.Op.Compute.SliceLoopAttrs,
            iteration: Semantic.Op.Compute.SliceLoopAttrs.Iteration,
            iteration_index: usize,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            axis: usize,
            offset_axis: usize,
            outside: bool,
            extents: [Plan.SegmentedPlan.max_rank]usize,
            source_starts: [Plan.SegmentedPlan.max_rank]usize,
            source_steps: [Plan.SegmentedPlan.max_rank]isize,
            destination_starts: [Plan.SegmentedPlan.max_rank]usize,
            built: anytype,
        ) void {
            if (axis + 1 < output.shape.rank) {
                emitSliceLoopAxis(
                    graph,
                    input_id,
                    output,
                    attrs,
                    iteration,
                    iteration_index,
                    destination_offset,
                    destination_strides,
                    axis + 1,
                    offset_axis,
                    outside,
                    extents,
                    source_starts,
                    source_steps,
                    destination_starts,
                    built,
                );
            } else {
                emitSliceLoopSegment(
                    graph,
                    input_id,
                    output.shape.rank,
                    attrs,
                    iteration,
                    destination_offset,
                    destination_strides,
                    outside,
                    extents,
                    source_starts,
                    source_steps,
                    destination_starts,
                    built,
                );
            }
        }

        fn emitSliceLoopSegment(
            graph: anytype,
            input_id: usize,
            rank: usize,
            attrs: Semantic.Op.Compute.SliceLoopAttrs,
            iteration: Semantic.Op.Compute.SliceLoopAttrs.Iteration,
            destination_base: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            outside: bool,
            extents: [Plan.SegmentedPlan.max_rank]usize,
            source_starts: [Plan.SegmentedPlan.max_rank]usize,
            source_steps: [Plan.SegmentedPlan.max_rank]isize,
            destination_starts: [Plan.SegmentedPlan.max_rank]usize,
            built: anytype,
        ) void {
            const input = graph.tensors[input_id].?;
            const loop_axis: usize = @intCast(attrs.axis);
            const redirect = switch (iteration.boundary) {
                .redirect => |value| value,
                .wrap, .edge, .reflect => 0,
            };
            var segment: Plan.SegmentedPlan.Segment = .{
                .input = 0,
                .rank = @intCast(rank),
                .extents = extents,
                .source_offset = input.layout.offset,
                .destination_offset = destination_base,
                .destination_strides = destination_strides,
            };
            for (0..rank) |axis| {
                segment.destination_offset = @intCast(
                    @as(isize, @intCast(segment.destination_offset)) +
                        @as(isize, @intCast(destination_starts[axis])) * destination_strides[axis],
                );
                const source_start = if (outside)
                    (if (axis == loop_axis) redirect else destination_starts[axis])
                else
                    source_starts[axis];
                segment.source_offset = @intCast(
                    @as(isize, @intCast(segment.source_offset)) +
                        @as(isize, @intCast(source_start)) * input.layout.strides[axis],
                );
                segment.source_strides[axis] = input.layout.strides[axis] *
                    (if (outside) 1 else source_steps[axis]);
            }
            built.source_tensors[built.segment_count] = input_id;
            built.segments[built.segment_count] = segment;
            built.segment_count += 1;
        }

        fn sliceLoopBoundary(boundary: Semantic.Op.Compute.SliceLoopAttrs.Boundary) Semantic.Op.Compute.ShiftAttrs.Boundary {
            return switch (boundary) {
                .wrap => .wrap,
                .edge => .edge,
                .reflect => .reflect,
                .redirect => .constant,
            };
        }

        fn emitShiftAxis(
            graph: anytype,
            mapping: *const Analysis.CoordinateMapping(Memory.rank(capacity)),
            input_id: usize,
            destination_offset: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            axis: usize,
            outside: bool,
            extents: [Plan.SegmentedPlan.max_rank]usize,
            source_starts: [Plan.SegmentedPlan.max_rank]usize,
            source_steps: [Plan.SegmentedPlan.max_rank]isize,
            destination_starts: [Plan.SegmentedPlan.max_rank]usize,
            built: anytype,
        ) void {
            const shift = mapping.cases[0].coordinates[axis].shift;
            for (shift.runs) |run| {
                var next_extents = extents;
                var next_source_starts = source_starts;
                var next_source_steps = source_steps;
                var next_destination_starts = destination_starts;
                next_extents[axis] = run.length;
                next_destination_starts[axis] = run.output_start;
                if (run.source_start) |start| {
                    next_source_starts[axis] = start;
                    next_source_steps[axis] = run.source_step;
                }
                const next_outside = outside or run.source_start == null;
                if (axis + 1 < mapping.shape.len) {
                    emitShiftAxis(
                        graph,
                        mapping,
                        input_id,
                        destination_offset,
                        destination_strides,
                        axis + 1,
                        next_outside,
                        next_extents,
                        next_source_starts,
                        next_source_steps,
                        next_destination_starts,
                        built,
                    );
                } else {
                    emitShiftSegment(
                        graph,
                        mapping,
                        input_id,
                        mapping.shape.len,
                        destination_offset,
                        destination_strides,
                        next_outside,
                        next_extents,
                        next_source_starts,
                        next_source_steps,
                        next_destination_starts,
                        built,
                    );
                }
            }
        }

        fn emitShiftSegment(
            graph: anytype,
            mapping: *const Analysis.CoordinateMapping(Memory.rank(capacity)),
            input_id: usize,
            rank: usize,
            destination_base: usize,
            destination_strides: [Plan.SegmentedPlan.max_rank]isize,
            outside: bool,
            extents: [Plan.SegmentedPlan.max_rank]usize,
            source_starts: [Plan.SegmentedPlan.max_rank]usize,
            source_steps: [Plan.SegmentedPlan.max_rank]isize,
            destination_starts: [Plan.SegmentedPlan.max_rank]usize,
            built: anytype,
        ) void {
            const selected_input_id = if (outside)
                mapping.fallback.?
            else
                input_id;
            const input = graph.tensors[selected_input_id].?;
            var segment: Plan.SegmentedPlan.Segment = .{
                .input = 0,
                .rank = @intCast(rank),
                .extents = extents,
                .source_offset = input.layout.offset,
                .destination_offset = destination_base,
                .destination_strides = destination_strides,
            };
            for (0..rank) |axis| {
                segment.destination_offset = @intCast(
                    @as(isize, @intCast(segment.destination_offset)) +
                        @as(isize, @intCast(destination_starts[axis])) * destination_strides[axis],
                );
                if (!outside) {
                    segment.source_offset = @intCast(
                        @as(isize, @intCast(segment.source_offset)) +
                            @as(isize, @intCast(source_starts[axis])) * input.layout.strides[axis],
                    );
                    segment.source_strides[axis] = input.layout.strides[axis] * source_steps[axis];
                }
            }
            built.source_tensors[built.segment_count] = selected_input_id;
            built.segments[built.segment_count] = segment;
            built.segment_count += 1;
        }

        fn addRemapInput(tensor_id: usize, built: anytype) usize {
            for (built.inputs[0..built.input_count], 0..) |existing, index| {
                if (existing == tensor_id) return index;
            }
            const index = built.input_count;
            built.inputs[index] = tensor_id;
            built.input_count += 1;
            return index;
        }

        fn MapBuildResult() type {
            return struct {
                pub fn workspace(value: @This()) @This() {
                    var result = value;
                    result.inputs = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, undefined);
                    result.instructions = Memory.array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.values = Memory.array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
                    result.axis_order = Memory.array(u8, Memory.rank(capacity), Memory.sizes().max_rank, 0);
                    return result;
                }
                inputs: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(undefined) else &.{},
                input_count: usize = 0,
                outputs: [1]usize = undefined,
                instructions: Memory.Array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                instruction_count: usize = 0,
                stores: [1]RegionAccess.Store = undefined,
                values: Memory.Array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
                axis_order: Memory.Array(u8, Memory.rank(capacity)) = if ((Memory.rank(capacity)) != null) @splat(0) else &.{},
                axis_count: usize = 0,
                traversal: Plan.Traversal = .strided,
                vector_axis: ?u8 = null,
                vector_width: usize = 1,
            };
        }

        fn buildMap(graph: anytype, group: anytype) MapBuildResult() {
            var built: MapBuildResult() = Memory.init(MapBuildResult());
            const root = graph.nodes[group.root_node].?;
            const root_value = ExpressionBuilder.buildValue(graph, group.nodes, root.result, &built);
            built.outputs[0] = root.result;
            built.stores[0] = .{ .output = 0, .value = .{ .expression = root_value } };

            const output = graph.tensors[root.result].?;
            built.traversal = if (isContiguous(output)) .contiguous else .strided;
            var vector_dtype = output.dtype;
            for (built.inputs[0..built.input_count]) |input_id| {
                const dtype = graph.tensors[input_id].?.dtype;
                if (dtype.kind() != .boolean) {
                    vector_dtype = dtype;
                    break;
                }
            }
            const suggested = (vector_dtype).vectorLength() orelse 1;
            if (suggested > 1) {
                var axis = output.shape.rank;
                while (axis > 0) {
                    axis -= 1;
                    if (output.shape.at(axis) >= suggested and
                        output.layout.strides[axis] == 1 and
                        mapInputsSupportVectorAxis(graph, output, &built, axis))
                    {
                        built.vector_axis = @intCast(axis);
                        built.vector_width = suggested;
                        break;
                    }
                }
            }
            for (0..output.shape.rank) |axis| {
                if (built.vector_axis != null and axis == built.vector_axis.?) continue;
                built.axis_order[built.axis_count] = @intCast(axis);
                built.axis_count += 1;
            }
            if (built.vector_axis) |axis| {
                built.axis_order[built.axis_count] = axis;
                built.axis_count += 1;
            }
            return built;
        }

        fn mapInputsSupportVectorAxis(
            graph: anytype,
            domain: anytype,
            built: anytype,
            axis: usize,
        ) bool {
            for (built.inputs[0..built.input_count]) |input_id| {
                const input = graph.tensors[input_id].?;
                const leading_axes = domain.shape.rank - input.shape.rank;
                if (axis < leading_axes) continue;
                const input_axis = axis - leading_axes;
                if (input.shape.at(input_axis) == 1 and domain.shape.at(axis) != 1) continue;
                if (input.layout.strides[input_axis] != 1) return false;
            }
            return true;
        }

        fn isContiguous(info: anytype) bool {
            var expected: isize = 1;
            var axis = info.shape.rank;
            while (axis > 0) {
                axis -= 1;
                if (info.shape.at(axis) > 1 and info.layout.strides[axis] != expected) return false;
                expected *= @intCast(info.shape.at(axis));
            }
            return true;
        }
    };
}
