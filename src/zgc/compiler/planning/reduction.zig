const Memory = @import("../memory.zig");
const std = @import("std");
const Graph = @import("../../core/graph.zig");
const Expression = @import("../optimization/fusion/expression.zig");
const RegionAccess = @import("../optimization/regions/access.zig");
const Reduction = @import("../../operations/reduction.zig");
const ExpressionBuilder = @import("expression.zig");
const Region = @import("../optimization/regions/root.zig");

/// Concrete traversal selected for a logical reduction region.
pub const Plan = @import("../../ir/kernel.zig").Reduction;

pub const Planned = struct {
    input_ids: []const usize,
    output_ids: []const usize,
    kernel_plan: Plan,
};

pub fn Planner(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn plan(graph: anytype, group: anytype) Planned {
            const built = buildReduction(graph, group);

            const input_ids = built.inputs[0..built.input_count];
            const output_ids = built.outputs[0..built.output_count];
            const instructions = built.instructions[0..built.instruction_count];
            const accumulators = built.accumulators[0..built.accumulator_count];
            const stores = built.stores[0..built.store_count];
            const domain_shape = built.domain_shape[0..built.domain_rank];
            const outer_axes = built.outer_axes[0..built.outer_axis_count];
            const reduction_axes = built.reduction_axis_order[0..built.reduction_axis_count];
            const loads = mapLoads(input_ids.len, .logical);

            const kernel_plan: Plan = .{
                .region = .{
                    .domain = .{ .shape = domain_shape },
                    .loads = loads,
                    .expressions = .{ .instructions = instructions },
                    .reduction_axes = group.descriptor.axes,
                    .keep_dims = group.descriptor.keep_dims,
                    .accumulators = accumulators,
                    .stores = stores,
                },
                .traversal_plan = .{
                    .outer_axis_order = outer_axes,
                    .reduction_axis_order = reduction_axes,
                    .vector_axis = built.vector_axis,
                    .vector_width = built.vector_width,
                    .accumulator_lanes = 1,
                },
            };

            return .{
                .input_ids = Memory.copy(usize, input_ids[0..]),
                .output_ids = Memory.copy(usize, output_ids[0..]),
                .kernel_plan = Memory.clone(kernel_plan),
            };
        }

        fn ReductionBuildResult() type {
            return struct {
                pub fn workspace(value: @This()) @This() {
                    var result = value;
                    result.inputs = Memory.array(usize, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, undefined);
                    result.outputs = Memory.array(usize, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.instructions = Memory.array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.accumulators = Memory.array(Region.Reduction.Accumulator, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.stores = Memory.array(RegionAccess.Store, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, undefined);
                    result.values = Memory.array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null, Memory.sizes().max_tensors, null);
                    result.domain_shape = Memory.array(usize, Memory.rank(capacity), Memory.sizes().max_rank, 0);
                    result.outer_axes = Memory.array(u8, Memory.rank(capacity), Memory.sizes().max_rank, 0);
                    result.reduction_axis_order = Memory.array(u8, Memory.rank(capacity), Memory.sizes().max_rank, 0);
                    return result;
                }
                inputs: Memory.Array(usize, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(undefined) else &.{},
                input_count: usize = 0,
                outputs: Memory.Array(usize, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                output_count: usize = 0,
                instructions: Memory.Array(Expression.Program.Instruction, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                instruction_count: usize = 0,
                accumulators: Memory.Array(Region.Reduction.Accumulator, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                accumulator_count: usize = 0,
                stores: Memory.Array(RegionAccess.Store, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(undefined) else &.{},
                store_count: usize = 0,
                values: Memory.Array(?Expression.Program.ValueRef, if (capacity) |c| c.max_tensors else null) = if (capacity != null) @splat(null) else &.{},
                domain_shape: Memory.Array(usize, Memory.rank(capacity)) = if ((Memory.rank(capacity)) != null) @splat(0) else &.{},
                domain_rank: usize = 0,
                outer_axes: Memory.Array(u8, Memory.rank(capacity)) = if ((Memory.rank(capacity)) != null) @splat(0) else &.{},
                outer_axis_count: usize = 0,
                reduction_axis_order: Memory.Array(u8, Memory.rank(capacity)) = if ((Memory.rank(capacity)) != null) @splat(0) else &.{},
                reduction_axis_count: usize = 0,
                vector_axis: ?u8 = null,
                vector_width: usize = 1,
            };
        }

        fn buildReduction(graph: anytype, group: anytype) ReductionBuildResult() {
            var built: ReductionBuildResult() = Memory.init(ReductionBuildResult());
            const domain = graph.tensors[group.domain_tensor].?;
            built.domain_rank = domain.shape.rank;
            for (0..domain.shape.rank) |axis| {
                built.domain_shape[axis] = domain.shape.at(axis);
                if (group.descriptor.axes & (@as(u64, 1) << @intCast(axis)) != 0) {
                    built.reduction_axis_order[built.reduction_axis_count] = @intCast(axis);
                    built.reduction_axis_count += 1;
                } else {
                    built.outer_axes[built.outer_axis_count] = @intCast(axis);
                    built.outer_axis_count += 1;
                }
            }

            for (group.reduction_nodes[0..group.reduction_count]) |maybe_node_id| {
                const node_id = maybe_node_id.?;
                const node = graph.nodes[node_id].?;
                const descriptor = Reduction.fromCompute(node.op.compute).?;
                const input_id = graph.input_refs[node.input_start].?;
                const accumulator_index = built.accumulator_count;
                built.accumulators[accumulator_index] = .{
                    .combine = switch (descriptor.kind) {
                        .sum, .mean => .sum,
                        .minimum => .minimum,
                        .maximum => .maximum,
                    },
                    .update = ExpressionBuilder.buildValue(graph, group.nodes, input_id, &built),
                    .finalize = if (descriptor.kind == .mean) .mean else .identity,
                };
                built.accumulator_count += 1;
                built.outputs[built.output_count] = node.result;
                built.output_count += 1;
                built.stores[built.store_count] = .{
                    .output = built.store_count,
                    .value = .{ .accumulator = accumulator_index },
                };
                built.store_count += 1;
            }
            chooseReductionVectorization(graph, domain, &built);
            return built;
        }

        fn chooseReductionVectorization(graph: anytype, domain: anytype, built: anytype) void {
            const vector_width = (domain.dtype).vectorLength() orelse 1;
            if (vector_width == 1) return;

            var axis = domain.shape.rank;
            while (axis > 0) {
                axis -= 1;
                if (groupAxisIsReduced(built, axis) and
                    domain.shape.at(axis) >= vector_width and
                    reductionInputsSupportVectorAxis(graph, domain, built, axis))
                {
                    built.vector_axis = @intCast(axis);
                    built.vector_width = vector_width;
                    return;
                }
            }
        }

        fn groupAxisIsReduced(built: anytype, axis: usize) bool {
            for (built.reduction_axis_order[0..built.reduction_axis_count]) |reduction_axis| {
                if (reduction_axis == axis) return true;
            }
            return false;
        }

        fn reductionInputsSupportVectorAxis(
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
    };
}
