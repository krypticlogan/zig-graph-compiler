//! Data-only kernel specialization contracts shared by optimizer and backend.
const Region = @import("regions.zig");
const ExpressionProgram = @import("expression.zig").Program;

pub const Map = struct {
    region: Region.Map,
    strategy: Strategy,

    pub const Strategy = union(enum) {
        traversal: TraversalPlan,
        segmented: SegmentedPlan,
        loop: LoopPlan,
    };

    pub const TraversalPlan = struct {
        axis_order: []const u8,
        traversal: Traversal,
        vector_axis: ?u8,
        vector_width: usize,
        unroll: usize = 1,
    };

    pub const Traversal = enum { contiguous, strided };

    /// A fixed loop over one tensor axis. The kernel traverses the remaining
    /// domain once, evaluates the producer at each source position, and sends
    /// every iteration directly to its final destination.
    pub const LoopPlan = struct {
        axis: u8,
        iterations: []const Iteration,
        value: ExpressionProgram.ValueRef,
        vector_width: usize = 1,

        pub const Iteration = struct {
            offsets: []const isize,
            boundary: Boundary,
        };

        pub const Boundary = union(enum) {
            wrap,
            redirect: usize,
        };
    };

    /// Physical transfer program selected for a map region whose body is a
    /// pure data movement. Geometry is fixed during lowering.
    pub const SegmentedPlan = struct {
        segments: []const Segment,
        vector_width: usize = 1,

        pub const max_rank = 64;

        pub const Segment = struct {
            input: usize,
            rank: u8,
            extents: [max_rank]usize = @splat(0),
            source_offset: usize,
            source_strides: [max_rank]isize = @splat(0),
            destination_offset: usize,
            destination_strides: [max_rank]isize = @splat(0),
            expression_value: ?ExpressionProgram.ValueRef = null,
            expression_rank: u8 = 0,
            expression_shape: [max_rank]usize = @splat(0),
            expression_offset: usize = 0,
            expression_strides: [max_rank]isize = @splat(0),

            pub fn elementCount(segment: Segment) usize {
                var count: usize = 1;
                for (segment.extents[0..segment.rank]) |extent| count *= extent;
                return count;
            }
        };
    };
};

pub const Reduction = struct {
    region: Region.Reduction,
    traversal_plan: TraversalPlan,

    pub const TraversalPlan = struct {
        outer_axis_order: []const u8,
        reduction_axis_order: []const u8,
        vector_axis: ?u8,
        vector_width: usize,
        accumulator_lanes: usize,
        unroll: usize = 1,
    };
};

pub const Contraction = struct {
    region: Region.Contraction,
    strategy: Strategy,

    pub const Strategy = enum {
        output_columns,
        contracted_axis,
        output_rows,
        scalar,
    };
};
