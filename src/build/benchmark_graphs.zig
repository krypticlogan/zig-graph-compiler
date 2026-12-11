//! Benchmark frontends construct semantic ZGIR in the build runner.
const std = @import("std");
const Builder = @import("../root.zig").Builder;
const Value = Builder.Value;
const dimensions = @import("benchmark_dimensions.zig");

pub fn define(name: []const u8, builder: *Builder) void {
    if (std.mem.eql(u8, name, "contraction")) return Contraction.define(builder);
    if (std.mem.eql(u8, name, "reduction")) return Reduction.define(builder);
    if (std.mem.eql(u8, name, "fusion")) return Fusion.define(builder);
    if (std.mem.eql(u8, name, "dense")) return Dense.define(builder);
    if (std.mem.eql(u8, name, "lbm")) return Lbm.define(builder);
    if (std.mem.eql(u8, name, "conway")) return Conway.define(builder);
    @panic("unknown benchmark workload");
}

pub const Contraction = struct {
    pub const m = dimensions.Contraction.m;
    pub const k = dimensions.Contraction.k;
    pub const n = dimensions.Contraction.n;

    const Sources = enum(usize) { input, weights };

    pub fn define(builder: *Builder) void {
        const builder_sources = builder.sources(Sources);
        const input = builder_sources.input(.input, .f32, &.{ m, k });
        const weights = builder_sources.parameter(.weights, .f32, &.{ k, n });
        builder.output(builder.matmul(input, weights));
        builder.configureSources(Sources, &.{
            .{ .source = .input, .binding = .bound },
        });
    }
};

pub const Reduction = struct {
    pub const rows = dimensions.Reduction.rows;
    pub const columns = dimensions.Reduction.columns;
    const element_count = rows * columns;

    const Sources = enum(usize) { input };

    pub fn define(builder: *Builder) void {
        const builder_sources = builder.sources(Sources);
        const input = builder_sources.input(.input, .f32, &.{ rows, columns });
        builder.output(builder.sum(input, .{ .axes = &.{1} }));
        builder.output(builder.mean(input, .{ .axes = &.{1} }));
        builder.output(builder.min(input, .{ .axes = &.{1} }));
        builder.output(builder.max(input, .{ .axes = &.{1} }));
        builder.configureSources(Sources, &.{
            .{ .source = .input, .binding = .bound },
        });
    }
};

pub const Fusion = struct {
    pub const rows = dimensions.Fusion.rows;
    pub const columns = dimensions.Fusion.columns;
    const element_count = rows * columns;

    const Sources = enum(usize) { lhs, rhs, bias };

    pub fn define(builder: *Builder) void {
        const builder_sources = builder.sources(Sources);
        const lhs = builder_sources.input(.lhs, .f32, &.{ rows, columns });
        const rhs = builder_sources.input(.rhs, .f32, &.{ rows, columns });
        const bias = builder_sources.input(.bias, .f32, &.{columns});
        const expression = builder.add(builder.mul(lhs, rhs), bias);
        builder.output(builder.sum(expression, .{ .axes = &.{1} }));
        builder.configureSources(Sources, &.{
            .{ .source = .lhs, .binding = .bound },
            .{ .source = .rhs, .binding = .bound },
            .{ .source = .bias, .binding = .bound },
        });
    }
};

pub const Dense = struct {
    pub const batch_size = dimensions.Dense.batch_size;
    pub const input_width = dimensions.Dense.input_width;
    pub const hidden_width = dimensions.Dense.hidden_width;
    pub const output_width = dimensions.Dense.output_width;
    const parameter_total = input_width * hidden_width + hidden_width +
        hidden_width * output_width + output_width;

    const Sources = enum(usize) { input, w1, b1, w2, b2 };

    pub fn define(builder: *Builder) void {
        const builder_sources = builder.sources(Sources);
        const input = builder_sources.input(.input, .f32, &.{ batch_size, input_width });
        const w1 = builder_sources.parameter(.w1, .f32, &.{ input_width, hidden_width });
        const b1 = builder_sources.parameter(.b1, .f32, &.{hidden_width});
        const w2 = builder_sources.parameter(.w2, .f32, &.{ hidden_width, output_width });
        const b2 = builder_sources.parameter(.b2, .f32, &.{output_width});
        const hidden = builder.relu(builder.add(builder.matmul(input, w1), b1));
        builder.output(builder.softmax(builder.add(builder.matmul(hidden, w2), b2), 1));
        builder.configureSources(Sources, &.{
            .{ .source = .input, .binding = .bound },
        });
    }
};

pub const Lbm = struct {
    pub const H = dimensions.Lbm.H;
    pub const W = dimensions.Lbm.W;

    // D2Q9 channel order:
    //
    // 6 2 5
    // 3 0 1
    // 7 4 8
    //
    // This graph is the direct solver's workload: one BGK fluid collision and
    // solid-wall streaming step. It intentionally contains no force field,
    // passive scalar, or inspection-only outputs.
    const Sources = enum(usize) {
        f,
        omega,
        cx,
        cy,
        weights,
    };

    fn channel(b: *Builder, tensor: Value, comptime index: usize) Value {
        return b.slice(tensor, .{ .axis = 2, .start = index, .end = index + 1 });
    }

    /// Push one population through the domain and bounce it into its opposite
    /// channel at solid outer walls. Slice and concatenation express each static
    /// interior and boundary region directly in the graph.
    fn streamSolid(
        b: *Builder,
        moving: Value,
        opposite: Value,
        comptime dx: i8,
        comptime dy: i8,
    ) Value {
        if (dx == 0 and dy == 0) return moving;

        if (dy == 0) {
            if (dx > 0) {
                const wall = b.slice(opposite, .{ .axis = 1, .start = 0, .end = 1 });
                const interior = b.slice(moving, .{ .axis = 1, .start = 0, .end = W - 1 });
                return b.concat(&.{ wall, interior }, 1);
            }
            const interior = b.slice(moving, .{ .axis = 1, .start = 1, .end = W });
            const wall = b.slice(opposite, .{ .axis = 1, .start = W - 1, .end = W });
            return b.concat(&.{ interior, wall }, 1);
        }

        if (dx == 0) {
            if (dy > 0) {
                const wall = b.slice(opposite, .{ .axis = 0, .start = 0, .end = 1 });
                const interior = b.slice(moving, .{ .axis = 0, .start = 0, .end = H - 1 });
                return b.concat(&.{ wall, interior }, 0);
            }
            const interior = b.slice(moving, .{ .axis = 0, .start = 1, .end = H });
            const wall = b.slice(opposite, .{ .axis = 0, .start = H - 1, .end = H });
            return b.concat(&.{ interior, wall }, 0);
        }

        const moving_rows = if (dy > 0)
            b.slice(moving, .{ .axis = 0, .start = 0, .end = H - 1 })
        else
            b.slice(moving, .{ .axis = 0, .start = 1, .end = H });
        const opposite_rows = if (dy > 0)
            b.slice(opposite, .{ .axis = 0, .start = 1, .end = H })
        else
            b.slice(opposite, .{ .axis = 0, .start = 0, .end = H - 1 });

        const body = if (dx > 0) blk: {
            const wall = b.slice(opposite_rows, .{ .axis = 1, .start = 0, .end = 1 });
            const interior = b.slice(moving_rows, .{ .axis = 1, .start = 0, .end = W - 1 });
            break :blk b.concat(&.{ wall, interior }, 1);
        } else blk: {
            const interior = b.slice(moving_rows, .{ .axis = 1, .start = 1, .end = W });
            const wall = b.slice(opposite_rows, .{ .axis = 1, .start = W - 1, .end = W });
            break :blk b.concat(&.{ interior, wall }, 1);
        };

        if (dy > 0) {
            const wall = b.slice(opposite, .{ .axis = 0, .start = 0, .end = 1 });
            return b.concat(&.{ wall, body }, 0);
        }
        const wall = b.slice(opposite, .{ .axis = 0, .start = H - 1, .end = H });
        return b.concat(&.{ body, wall }, 0);
    }

    pub fn define(b: *Builder) void {
        const sources = b.sources(Sources);
        const f = sources.input(.f, .f32, &.{ H, W, 9 });
        const omega = sources.input(.omega, .f32, &.{1});
        const cx = sources.constant(.cx, .f32, &.{9});
        const cy = sources.constant(.cy, .f32, &.{9});
        const weights = sources.constant(.weights, .f32, &.{9});

        const one = b.scalar(.f32, 1.0);
        const three = b.scalar(.f32, 3.0);
        const four_point_five = b.scalar(.f32, 4.5);
        const one_point_five = b.scalar(.f32, 1.5);

        const rho = b.sum(f, .{ .axes = &.{2}, .keep_dims = true });
        const momentum_x = b.sum(b.mul(f, cx), .{ .axes = &.{2}, .keep_dims = true });
        const momentum_y = b.sum(b.mul(f, cy), .{ .axes = &.{2}, .keep_dims = true });
        const ux = b.div(momentum_x, rho);
        const uy = b.div(momentum_y, rho);
        const velocity_sq = b.add(b.mul(ux, ux), b.mul(uy, uy));

        const eu = b.add(b.mul(ux, cx), b.mul(uy, cy));
        const equilibrium_poly = b.sub(
            b.add(
                b.add(one, b.mul(three, eu)),
                b.mul(four_point_five, b.mul(eu, eu)),
            ),
            b.mul(one_point_five, velocity_sq),
        );
        const equilibrium = b.mul(b.mul(rho, weights), equilibrium_poly);
        const post_collision = b.add(f, b.mul(omega, b.sub(equilibrium, f)));

        const f0 = channel(b, post_collision, 0);
        const f1 = channel(b, post_collision, 1);
        const f2 = channel(b, post_collision, 2);
        const f3 = channel(b, post_collision, 3);
        const f4 = channel(b, post_collision, 4);
        const f5 = channel(b, post_collision, 5);
        const f6 = channel(b, post_collision, 6);
        const f7 = channel(b, post_collision, 7);
        const f8 = channel(b, post_collision, 8);

        const next_f = b.concat(&.{
            f0,
            streamSolid(b, f1, f3, 1, 0),
            streamSolid(b, f2, f4, 0, 1),
            streamSolid(b, f3, f1, -1, 0),
            streamSolid(b, f4, f2, 0, -1),
            streamSolid(b, f5, f7, 1, 1),
            streamSolid(b, f6, f8, -1, 1),
            streamSolid(b, f7, f5, -1, -1),
            streamSolid(b, f8, f6, 1, -1),
        }, 2);

        b.output(next_f);
    }
};

pub const Conway = struct {
    pub const width = dimensions.Conway.width;
    pub const height = dimensions.Conway.height;
    const cell_count = width * height;

    const Sources = enum(usize) { world };

    pub fn define(builder: *Builder) void {
        const builder_sources = builder.sources(Sources);
        const world = builder_sources.input(.world, .bool, &.{ height, width });
        const dead = builder.scalar(.bool, false);
        const padded = builder.pad(world, dead, .{
            .before = &.{ 1, 1 },
            .after = &.{ 1, 1 },
        });
        const neighborhoods = builder.windows(padded, .{ .sizes = &.{ 3, 3 } });
        const one = builder.scalar(.i8, 1);
        const zero = builder.scalar(.i8, 0);
        const neighborhood_values = builder.where(neighborhoods, one, zero);
        const neighborhood_total = builder.sum(neighborhood_values, .{ .axes = &.{ -2, -1 } });
        const center_value = builder.where(world, one, zero);
        const neighbor_count = builder.sub(neighborhood_total, center_value);
        const two = builder.scalar(.i8, 2);
        const three = builder.scalar(.i8, 3);
        builder.output(builder.logicalOr(
            builder.equal(neighbor_count, three),
            builder.logicalAnd(world, builder.equal(neighbor_count, two)),
        ));
        builder.configureSources(Sources, &.{
            .{ .source = .world, .binding = .bound },
        });
    }
};
