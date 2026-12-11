//! Chainable graph expressions for definition construction.
const std = @import("std");
const definition = @import("options.zig");
pub fn Expression(comptime BuilderType: type, comptime Value: type) type {
    return struct {
        const Expr = @This();

        b: *BuilderType,
        value: Value,

        /// Apply a custom expression function to the current expression.
        pub fn apply(self: Expr, comptime operation: anytype, args: anytype) Expr {
            assertExprFn(operation);
            const field_types = @typeInfo(@TypeOf(args)).@"struct".field_types;
            comptime var argument_types: [field_types.len + 1]type = undefined;
            argument_types[0] = Expr;
            inline for (field_types, 1..) |field_type, index| argument_types[index] = field_type;

            var call_args: @Tuple(&argument_types) = undefined;
            call_args[0] = self;
            inline for (0..field_types.len) |index| call_args[index + 1] = args[index];
            return @call(.auto, operation, call_args);
        }

        pub fn relu(self: Expr) Expr {
            return self.wrap(self.b.relu(self.value));
        }

        pub fn exp(self: Expr) Expr {
            return self.wrap(self.b.exp(self.value));
        }

        pub fn neg(self: Expr) Expr {
            return self.wrap(self.b.neg(self.value));
        }

        pub fn abs(self: Expr) Expr {
            return self.wrap(self.b.abs(self.value));
        }

        pub fn sqrt(self: Expr) Expr {
            return self.wrap(self.b.sqrt(self.value));
        }

        pub fn log(self: Expr) Expr {
            return self.wrap(self.b.log(self.value));
        }

        pub fn reciprocal(self: Expr) Expr {
            return self.wrap(self.b.reciprocal(self.value));
        }

        pub fn add(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.add(self.value, rhs.value));
        }

        pub fn sub(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.sub(self.value, rhs.value));
        }

        pub fn mul(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.mul(self.value, rhs.value));
        }

        pub fn div(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.div(self.value, rhs.value));
        }

        pub fn minimum(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.minimum(self.value, rhs.value));
        }

        pub fn maximum(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.maximum(self.value, rhs.value));
        }

        pub fn clamp(self: Expr, lower: Expr, upper: Expr) Expr {
            return self.wrap(self.b.clamp(self.value, lower.value, upper.value));
        }

        pub fn equal(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.equal(self.value, rhs.value));
        }

        pub fn notEqual(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.notEqual(self.value, rhs.value));
        }

        pub fn lessThan(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.lessThan(self.value, rhs.value));
        }

        pub fn lessEqual(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.lessEqual(self.value, rhs.value));
        }

        pub fn greaterThan(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.greaterThan(self.value, rhs.value));
        }

        pub fn greaterEqual(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.greaterEqual(self.value, rhs.value));
        }

        pub fn logicalNot(self: Expr) Expr {
            return self.wrap(self.b.logicalNot(self.value));
        }

        pub fn logicalAnd(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.logicalAnd(self.value, rhs.value));
        }

        pub fn logicalOr(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.logicalOr(self.value, rhs.value));
        }

        /// Select between two values using this boolean expression as the condition.
        pub fn where(self: Expr, when_true: Expr, when_false: Expr) Expr {
            return self.wrap(self.b.where(self.value, when_true.value, when_false.value));
        }

        pub fn copy(self: Expr) Expr {
            return self.wrap(self.b.copy(self.value));
        }

        pub fn contiguous(self: Expr) Expr {
            return self.wrap(self.b.contiguous(self.value));
        }

        pub fn pad(self: Expr, fill: Expr, options: definition.PadOptions) Expr {
            return self.wrap(self.b.pad(self.value, fill.value, options));
        }

        pub fn shift(
            self: Expr,
            offsets: []const isize,
            boundary: BuilderType.ShiftBoundary,
        ) Expr {
            return self.wrap(self.b.shift(self.value, offsets, boundary));
        }

        pub fn sliceLoop(self: Expr, options: BuilderType.SliceLoopOptions) Expr {
            return self.wrap(self.b.sliceLoop(self.value, options));
        }

        pub fn matmul(self: Expr, rhs: Expr) Expr {
            return self.wrap(self.b.matmul(self.value, rhs.value));
        }

        pub fn sum(self: Expr, options: definition.ReductionOptions) Expr {
            return self.wrap(self.b.sum(self.value, options));
        }

        pub fn mean(self: Expr, options: definition.ReductionOptions) Expr {
            return self.wrap(self.b.mean(self.value, options));
        }

        pub fn min(self: Expr, options: definition.ReductionOptions) Expr {
            return self.wrap(self.b.min(self.value, options));
        }

        pub fn max(self: Expr, options: definition.ReductionOptions) Expr {
            return self.wrap(self.b.max(self.value, options));
        }

        /// Concatenate this expression followed by `rhs` along `axis`.
        pub fn concat(self: Expr, rhs: Expr, axis: i8) Expr {
            return self.wrap(self.b.concat(&.{ self.value, rhs.value }, axis));
        }

        pub fn softmax(self: Expr, axis: i8) Expr {
            return self.wrap(self.b.softmax(self.value, axis));
        }

        pub fn transpose(self: Expr, axis_a: i8, axis_b: i8) Expr {
            return self.wrap(self.b.transpose(self.value, axis_a, axis_b));
        }

        pub fn reshape(self: Expr, extents: []const usize) Expr {
            return self.wrap(self.b.reshape(self.value, extents));
        }

        pub fn broadcastTo(self: Expr, extents: []const usize) Expr {
            return self.wrap(self.b.broadcastTo(self.value, extents));
        }

        pub fn flatten(self: Expr, options: definition.FlattenOptions) Expr {
            return self.wrap(self.b.flatten(self.value, options));
        }

        pub fn squeeze(self: Expr, axis: i8) Expr {
            return self.wrap(self.b.squeeze(self.value, axis));
        }

        pub fn unsqueeze(self: Expr, axis: i8) Expr {
            return self.wrap(self.b.unsqueeze(self.value, axis));
        }

        pub fn permute(self: Expr, axes: []const i8) Expr {
            return self.wrap(self.b.permute(self.value, axes));
        }

        pub fn slice(self: Expr, options: definition.SliceOptions) Expr {
            return self.wrap(self.b.slice(self.value, options));
        }

        pub fn windows(self: Expr, options: definition.WindowOptions) Expr {
            return self.wrap(self.b.windows(self.value, options));
        }

        fn wrap(self: Expr, value: Value) Expr {
            return self.b.expr(value);
        }

        fn assertExprFn(comptime operation: anytype) void {
            const info = switch (@typeInfo(@TypeOf(operation))) {
                .@"fn" => |info| info,
                else => @compileError("expression operation must be a function"),
            };
            if (info.param_types.len == 0 or info.param_types[0] != Expr) {
                @compileError("expression operation must accept Expr as its first parameter");
            }
            if (info.return_type != Expr) {
                @compileError("expression operation must return Expr");
            }
        }
    };
}
