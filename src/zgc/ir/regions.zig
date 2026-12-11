const Expression = @import("expression.zig").Program;
const ReductionOperation = @import("../operations/reduction.zig");
const Domain = @import("domain.zig").Domain;
const Access = @import("access.zig");

/// Logical computation assigned to one kernel invocation. Regions describe
/// what is computed together without choosing a physical execution strategy.
pub const Region = union(enum) {
    map: Map,
    reduction: Reduction,
    contraction: Contraction,
};

pub const Map = struct {
    domain: Domain,
    loads: []const Access.Load,
    body: Body,
    stores: []const Access.Store,

    pub const Body = union(enum) {
        expression: Expression,
        transfer,
        expression_transfer: Expression,
    };
};

pub const Reduction = struct {
    domain: Domain,
    loads: []const Access.Load,
    expressions: Expression,
    reduction_axes: u64,
    keep_dims: bool,
    accumulators: []const Accumulator,
    stores: []const Access.Store,

    pub const Accumulator = struct {
        combine: Combine,
        update: Expression.ValueRef,
        finalize: Finalize,
        selection: Selection = .none,
    };

    pub const Selection = union(enum) {
        none,
        masked: struct { condition: Expression.ValueRef, include_when_true: bool },
    };

    pub const Combine = ReductionOperation.Combine;
    pub const Finalize = ReductionOperation.Finalize;
};

pub const Contraction = struct {
    domain: Domain,
    loads: []const Access.Load,
    epilogue: ?Expression = null,
    stores: []const Access.Store,
};
