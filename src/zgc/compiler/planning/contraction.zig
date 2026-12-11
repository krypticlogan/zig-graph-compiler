const Memory = @import("../memory.zig");
const std = @import("std");
const Region = @import("../optimization/regions/root.zig");
const RegionAccess = @import("../optimization/regions/access.zig");
const Graph = @import("../../core/graph.zig");
const Tensor = @import("../../core/tensor.zig");

/// Concrete kernel strategy selected for a logical contraction region.
pub const Plan = @import("../../ir/kernel.zig").Contraction;

pub fn plan(
    comptime capacity: ?Graph.Capacity,
    lhs: Tensor.Info(Memory.rank(capacity)),
    rhs: Tensor.Info(Memory.rank(capacity)),
    output: Tensor.Info(Memory.rank(capacity)),
    region: Region.Contraction,
) Plan {
    return .{
        .region = region,
        .strategy = selectStrategy(capacity, lhs, rhs, output),
    };
}

/// Build the concrete contraction plan and its executable tensor bindings.
pub fn planned(
    comptime capacity: ?Graph.Capacity,
    graph: anytype,
    lhs_id: usize,
    rhs_id: usize,
    output_id: usize,
    requested_strategy: ?Plan.Strategy,
) struct { kernel_plan: Plan } {
    const output = graph.tensors[output_id].?;
    const domain_shape = output.shape.dims[0..output.shape.rank];
    const loads = [_]RegionAccess.Load{
        .{ .input = 0 },
        .{ .input = 1 },
    };
    const stores = [_]RegionAccess.Store{.{
        .output = 0,
        .value = .contraction,
    }};
    const selected = blk: {
        var choice = plan(
            capacity,
            graph.tensors[lhs_id].?,
            graph.tensors[rhs_id].?,
            output,
            .{
                .domain = .{ .shape = domain_shape },
                .loads = &loads,
                .stores = &stores,
            },
        );
        if (requested_strategy) |strategy| {
            if (!supportsStrategy(graph.tensors[lhs_id].?, graph.tensors[rhs_id].?, output, strategy)) {
                Memory.fail("requested matmul strategy is incompatible with its layouts");
            }
            choice.strategy = strategy;
        }
        break :blk choice;
    };
    return .{ .kernel_plan = Memory.clone(selected) };
}

pub fn selectOutputLayout(
    comptime capacity: ?Graph.Capacity,
    graph: anytype,
    lhs_id: Tensor.Id,
    rhs_id: Tensor.Id,
    shape: Tensor.Shape(Memory.rank(capacity)),
    analysis: anytype,
    pack_weights: bool,
) Tensor.Layout(Memory.rank(capacity)) {
    if (comptime capacity != null and capacity.?.max_rank < 2) return .contiguous(shape);
    if (pack_weights) packWeights(graph, rhs_id, analysis);

    const vector_len = std.simd.suggestVectorLength(f32) orelse return .contiguous(shape);
    if (shape.rank != 2 or shape.at(0) < vector_len) return .contiguous(shape);

    var lhs = &graph.tensors[lhs_id].?;
    if (isBatchLayout(capacity, lhs.*)) return .firstAxisContiguous(shape);
    if (analysis.use_counts[lhs_id] != 1) return .contiguous(shape);

    const can_relayout = switch (lhs.origin) {
        .source => |source_id| graph.sources[source_id].?.kind == .input,
        .node => lhs.storage_tensor == lhs_id,
        .literal => false,
    };
    if (!can_relayout) return .contiguous(shape);

    lhs.layout = .firstAxisContiguous(lhs.shape);
    return .firstAxisContiguous(shape);
}

pub fn validate(
    plan_value: Plan,
    lhs: anytype,
    rhs: anytype,
    output: anytype,
) void {
    if (!supportsStrategy(lhs, rhs, output, plan_value.strategy)) {
        Memory.fail("optimized matmul strategy is incompatible with its layouts");
    }
}

pub fn supportsStrategy(lhs: anytype, rhs: anytype, output: anytype, strategy: Plan.Strategy) bool {
    if (comptime @typeInfo(@TypeOf(lhs.layout.strides)) == .array and @typeInfo(@TypeOf(lhs.layout.strides)).array.len < 2) return strategy == .scalar;
    return switch (strategy) {
        .output_columns => rhs.layout.strides[1] == 1 and output.layout.strides[1] == 1,
        .contracted_axis => lhs.layout.strides[1] == 1 and rhs.layout.strides[0] == 1,
        .output_rows => lhs.layout.strides[0] == 1 and output.layout.strides[0] == 1,
        .scalar => true,
    };
}

pub fn selectStrategy(
    comptime capacity: ?Graph.Capacity,
    lhs: Tensor.Info(Memory.rank(capacity)),
    rhs: Tensor.Info(Memory.rank(capacity)),
    output: Tensor.Info(Memory.rank(capacity)),
) Plan.Strategy {
    if (comptime capacity != null and capacity.?.max_rank < 2) return .scalar;
    if (rhs.layout.strides[1] == 1 and output.layout.strides[1] == 1) return .output_columns;
    if (lhs.layout.strides[1] == 1 and rhs.layout.strides[0] == 1) return .contracted_axis;
    if (lhs.layout.strides[0] == 1 and output.layout.strides[0] == 1) return .output_rows;
    return .scalar;
}

fn packWeights(
    graph: anytype,
    rhs_id: Tensor.Id,
    analysis: anytype,
) void {
    if (analysis.use_counts[rhs_id] != 1) return;
    var rhs = &graph.tensors[rhs_id].?;
    if (rhs.shape.rank != 2 or rhs.storage_tensor != rhs_id) return;
    const source_id = switch (rhs.origin) {
        .source => |id| id,
        .node, .literal => return,
    };
    switch (graph.sources[source_id].?.kind) {
        .parameter, .constant => rhs.layout = .firstAxisContiguous(rhs.shape),
        .input, .state => {},
    }
}

fn isBatchLayout(
    comptime capacity: ?Graph.Capacity,
    info: Tensor.Info(Memory.rank(capacity)),
) bool {
    if (comptime capacity != null and capacity.?.max_rank < 2) return false;
    return info.shape.rank == 2 and
        info.layout.offset == 0 and
        info.layout.strides[0] == 1 and
        info.layout.strides[1] == @as(isize, @intCast(info.shape.at(0)));
}
