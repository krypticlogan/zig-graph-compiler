//! Logical records shared by every semantic ZGIR frontend.
const Tensor = @import("../core/tensor.zig");
const Op = @import("../operations/semantic.zig").Op;

pub const Node = struct {
    op: Op,
    input_start: usize,
    input_count: usize,
    result: Tensor.Id,
};

/// Tensor shape description for graph construction. The shape is immutable.
pub const Shape = struct {
    rank: usize,
    dims: []const usize,

    pub fn init(comptime dims: []const usize) Shape {
        for (dims) |extent| {
            if (extent == 0) @compileError("tensor dimensions must be greater than zero");
        }
        const owned_dims = dims[0..dims.len].*;
        return .{ .rank = dims.len, .dims = &owned_dims };
    }

    pub fn slice(self: Shape) []const usize {
        return self.dims;
    }

    pub fn at(self: Shape, axis: usize) usize {
        return self.dims[axis];
    }

    pub fn elementCount(self: Shape) usize {
        var count: usize = 1;
        for (self.dims) |extent| count *= extent;
        return count;
    }
};

pub const TensorInfo = struct {
    dtype: @import("../storage/dtype.zig").Dtype,
    shape: Shape,
    origin: Tensor.Origin,
};
