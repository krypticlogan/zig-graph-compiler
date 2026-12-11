const Memory = @import("../memory.zig");
const std = @import("std");
const Graph = @import("../../core/graph.zig");
const Semantic = @import("../../operations/semantic.zig");
const Contraction = @import("../planning/contraction.zig");

pub const Policy = struct {
    node: usize,
    strategy: Contraction.Plan.Strategy,
};

pub fn estimateWork(lhs: anytype, rhs: anytype, strategy: Contraction.Plan.Strategy) u128 {
    const m = lhs.shape.at(0);
    const k = lhs.shape.at(1);
    const n = rhs.shape.at(1);
    const width = lhs.dtype.vectorLength() orelse 1;
    const column_broadcasts = if (width > 1) n / width else 0;
    const row_broadcasts = if (width > 1) m / width else 0;
    return switch (strategy) {
        // Each full vector step also broadcasts a scalar from the other input.
        .output_columns => @as(u128, m) * k *
            (vectorSteps(n, width) * 2 + column_broadcasts),
        // This kernel reduces a vector accumulator once per output. Keep the
        // lane-width charge for the cross-lane reduction and scalar tail.
        .contracted_axis => @as(u128, m) * n * (vectorSteps(k, width) * 2 + width),
        .output_rows => @as(u128, n) * k *
            (vectorSteps(m, width) * 2 + row_broadcasts),
        .scalar => @as(u128, m) * k * n * 2,
    };
}

fn vectorSteps(elements: usize, width: usize) u128 {
    if (width <= 1) return elements;
    return elements / width + elements % width;
}

pub fn Candidates(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn workspace(value: @This()) @This() {
            var result = value;
            result.values = Memory.array(?Policy, if (capacity) |c| c.max_nodes * 4 else null, Memory.sizes().max_nodes * 4, null);
            return result;
        }
        values: Memory.Array(?Policy, if (capacity) |c| c.max_nodes * 4 else null) = if (capacity != null) @splat(null) else &.{},
        count: usize = 0,

        fn add(self: *@This(), policy: Policy) void {
            self.values[self.count] = policy;
            self.count += 1;
        }
    };
}

/// Advertise contraction traversals independently of the chosen graph layout.
/// Search checks each policy against the composed physical layout before it
/// asks lowering to build the executable.
pub fn Analysis(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn analyze(graph: Graph.Graph(capacity, Semantic.Op)) Candidates(capacity) {
            var candidates: Candidates(capacity) = Memory.init(Candidates(capacity));
            for (0..graph.node_ct) |node_id| {
                const node = graph.nodes[node_id].?;
                if (node.op != .compute or node.op.compute != .matmul) continue;
                inline for (.{ .output_columns, .contracted_axis, .output_rows, .scalar }) |strategy| {
                    candidates.add(.{ .node = node_id, .strategy = strategy });
                }
            }
            return candidates;
        }
    };
}
