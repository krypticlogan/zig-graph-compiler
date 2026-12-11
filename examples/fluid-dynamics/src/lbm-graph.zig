pub fn Graph(comptime zgc: type) type {
    return struct {
        const std = @import("std");

        pub const H = 180;
        pub const W = 320;

        // Fluid D2Q9:
        //
        // 6 2 5
        // 3 0 1
        // 7 4 8
        //
        // x grows rightward.
        // y grows downward.
        //
        // Source IDs are also used by the shared-library ABI.
        const Sources = enum(usize) {
            f = 0,
            force_x = 3,
            force_y,
            omega,
            cx,
            cy,
            fluid_weights,
        };

        const Definition = zgc.Builder;

        const Value = zgc.Builder.Value;

        fn equilibriumPolynomial(
            eu: zgc.Expression,
            velocity_sq: zgc.Expression,
            one: zgc.Expression,
            three: zgc.Expression,
            four_point_five: zgc.Expression,
            one_point_five: zgc.Expression,
        ) zgc.Expression {
            const linear = three.mul(eu);
            const eu_sq = eu.mul(eu);
            const quadratic = four_point_five.mul(eu_sq);
            const speed_correction = one_point_five.mul(velocity_sq);
            return one.add(linear).add(quadratic).sub(speed_correction);
        }

        fn bgkCollision(
            populations: zgc.Expression,
            equilibrium: zgc.Expression,
            omega: zgc.Expression,
        ) zgc.Expression {
            return populations.add(omega.mul(equilibrium.sub(populations)));
        }

        fn channel(
            b: *Definition,
            x: Value,
            comptime index: usize,
        ) Value {
            return b.slice(x, .{
                .axis = 2,
                .start = index,
                .end = index + 1,
            });
        }

        /// Streams one population by an integer lattice offset while applying
        /// bounce-back at the outer domain boundary.
        ///
        /// `moving` is the post-collision population travelling in (dx,dy).
        /// `opposite` is the post-collision population travelling in (-dx,-dy).
        fn streamSolid(
            b: *Definition,
            moving: Value,
            opposite: Value,
            comptime dx: i8,
            comptime dy: i8,
        ) Value {
            if (dx == 0 and dy == 0) return moving;

            // Horizontal movement.
            if (dy == 0) {
                if (dx > 0) {
                    const wall = b.slice(opposite, .{
                        .axis = 1,
                        .start = 0,
                        .end = 1,
                    });
                    const interior = b.slice(moving, .{
                        .axis = 1,
                        .start = 0,
                        .end = W - 1,
                    });
                    return b.concat(&.{ wall, interior }, 1);
                }

                const interior = b.slice(moving, .{
                    .axis = 1,
                    .start = 1,
                    .end = W,
                });
                const wall = b.slice(opposite, .{
                    .axis = 1,
                    .start = W - 1,
                    .end = W,
                });
                return b.concat(&.{ interior, wall }, 1);
            }

            // Vertical movement.
            if (dx == 0) {
                if (dy > 0) {
                    const wall = b.slice(opposite, .{
                        .axis = 0,
                        .start = 0,
                        .end = 1,
                    });
                    const interior = b.slice(moving, .{
                        .axis = 0,
                        .start = 0,
                        .end = H - 1,
                    });
                    return b.concat(&.{ wall, interior }, 0);
                }

                const interior = b.slice(moving, .{
                    .axis = 0,
                    .start = 1,
                    .end = H,
                });
                const wall = b.slice(opposite, .{
                    .axis = 0,
                    .start = H - 1,
                    .end = H,
                });
                return b.concat(&.{ interior, wall }, 0);
            }

            // Diagonal movement. Only the fluid D2Q9 lattice uses this branch.
            const moving_rows = if (dy > 0)
                b.slice(moving, .{ .axis = 0, .start = 0, .end = H - 1 })
            else
                b.slice(moving, .{ .axis = 0, .start = 1, .end = H });

            const opposite_rows = if (dy > 0)
                b.slice(opposite, .{ .axis = 0, .start = 1, .end = H })
            else
                b.slice(opposite, .{ .axis = 0, .start = 0, .end = H - 1 });

            const body = if (dx > 0) blk: {
                const wall = b.slice(opposite_rows, .{
                    .axis = 1,
                    .start = 0,
                    .end = 1,
                });
                const interior = b.slice(moving_rows, .{
                    .axis = 1,
                    .start = 0,
                    .end = W - 1,
                });
                break :blk b.concat(&.{ wall, interior }, 1);
            } else blk: {
                const interior = b.slice(moving_rows, .{
                    .axis = 1,
                    .start = 1,
                    .end = W,
                });
                const wall = b.slice(opposite_rows, .{
                    .axis = 1,
                    .start = W - 1,
                    .end = W,
                });
                break :blk b.concat(&.{ interior, wall }, 1);
            };

            if (dy > 0) {
                const wall = b.slice(opposite, .{
                    .axis = 0,
                    .start = 0,
                    .end = 1,
                });
                return b.concat(&.{ wall, body }, 0);
            }

            const wall = b.slice(opposite, .{
                .axis = 0,
                .start = H - 1,
                .end = H,
            });
            return b.concat(&.{ body, wall }, 0);
        }

        pub fn define(b: *Definition) void {
            const sources = b.sources(Sources);
            // ---------------------------------------------------------------------
            // Sources
            // ---------------------------------------------------------------------
            const f = b.expr(sources.input(.f, .f32, &.{ H, W, 9 }));

            const force_x = b.expr(sources.input(.force_x, .f32, &.{ H, W, 1 }));
            const force_y = b.expr(sources.input(.force_y, .f32, &.{ H, W, 1 }));

            // Fluid relaxation:
            //
            //   nu = cs^2 * (1 / omega - 1/2)
            //
            // for cs^2 = 1/3 in standard D2Q9 lattice units.
            const omega = b.expr(sources.input(.omega, .f32, &.{1}));

            // Fluid directions:
            //
            // cx = [ 0, 1, 0,-1, 0, 1,-1,-1, 1 ]
            // cy = [ 0, 0, 1, 0,-1, 1, 1,-1,-1 ]
            const cx = b.expr(sources.constant(.cx, .f32, &.{9}));
            const cy = b.expr(sources.constant(.cy, .f32, &.{9}));

            // Standard D2Q9 weights:
            // [4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36]
            const fluid_weights = b.expr(sources.constant(.fluid_weights, .f32, &.{9}));

            // ---------------------------------------------------------------------
            // Scalars
            // ---------------------------------------------------------------------

            const one = b.expr(b.scalar(.f32, 1.0));
            const three = b.expr(b.scalar(.f32, 3.0));
            const four_point_five = b.expr(b.scalar(.f32, 4.5));
            const one_point_five = b.expr(b.scalar(.f32, 1.5));

            // =====================================================================
            // FLUID: MACROSCOPIC DENSITY
            // =====================================================================

            // rho = sum_i f_i
            const rho = f.sum(.{
                .axes = &.{2},
                .keep_dims = true,
            });

            // =====================================================================
            // FLUID: MACROSCOPIC VELOCITY
            // =====================================================================

            const momentum_x = f.mul(cx).sum(.{
                .axes = &.{2},
                .keep_dims = true,
            });

            const momentum_y = f.mul(cy).sum(.{
                .axes = &.{2},
                .keep_dims = true,
            });

            const ux = momentum_x.div(rho);
            const uy = momentum_y.div(rho);

            // Apply caller-controlled momentum injection to the equilibrium velocity.
            const collision_ux = ux.add(force_x.div(rho));
            const collision_uy = uy.add(force_y.div(rho));

            const ux_sq = collision_ux.mul(collision_ux);
            const uy_sq = collision_uy.mul(collision_uy);
            const velocity_sq = ux_sq.add(uy_sq);

            // =====================================================================
            // FLUID: D2Q9 EQUILIBRIUM
            // =====================================================================

            const fluid_eu_x = collision_ux.mul(cx);
            const fluid_eu_y = collision_uy.mul(cy);
            const fluid_eu = fluid_eu_x.add(fluid_eu_y);

            // f_eq_i =
            //   w_i rho [1 + 3 e_i.u + 4.5(e_i.u)^2 - 1.5|u|^2]
            const fluid_equilibrium_poly = fluid_eu.apply(equilibriumPolynomial, .{
                velocity_sq,
                one,
                three,
                four_point_five,
                one_point_five,
            });

            const f_eq = rho.mul(fluid_weights).mul(fluid_equilibrium_poly);

            // =====================================================================
            // FLUID: BGK COLLISION
            // =====================================================================

            // f* = f + omega(f_eq - f)
            const post_collision = f.apply(bgkCollision, .{ f_eq, omega });

            // =====================================================================
            // FLUID: STREAMING + DOMAIN-WALL BOUNCE-BACK
            // =====================================================================

            const f0 = channel(b, post_collision.value, 0);
            const f1 = channel(b, post_collision.value, 1);
            const f2 = channel(b, post_collision.value, 2);
            const f3 = channel(b, post_collision.value, 3);
            const f4 = channel(b, post_collision.value, 4);
            const f5 = channel(b, post_collision.value, 5);
            const f6 = channel(b, post_collision.value, 6);
            const f7 = channel(b, post_collision.value, 7);
            const f8 = channel(b, post_collision.value, 8);

            const s0 = f0;
            const s1 = streamSolid(b, f1, f3, 1, 0);
            const s2 = streamSolid(b, f2, f4, 0, 1);
            const s3 = streamSolid(b, f3, f1, -1, 0);
            const s4 = streamSolid(b, f4, f2, 0, -1);
            const s5 = streamSolid(b, f5, f7, 1, 1);
            const s6 = streamSolid(b, f6, f8, -1, 1);
            const s7 = streamSolid(b, f7, f5, -1, -1);
            const s8 = streamSolid(b, f8, f6, 1, -1);

            const next_f = b.concat(
                &.{ s0, s1, s2, s3, s4, s5, s6, s7, s8 },
                2,
            );
            // =====================================================================
            // OUTPUTS
            // =====================================================================

            // Recurrent state.
            b.output(next_f);
            // Inspection / rendering.
            b.output(rho.value);
            b.output(ux.value);
            b.output(uy.value);
        }
    };
}
