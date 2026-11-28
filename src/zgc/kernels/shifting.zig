const Op = @import("../operations/semantic.zig").Op;
const coordinates = @import("../operations/coordinates.zig");

/// Materialize a translated tensor. Geometry and boundary choice are
/// validated before this kernel is instantiated.
pub fn shift(
    inputs: anytype,
    output: anytype,
    comptime attrs: Op.Compute.ShiftAttrs,
) void {
    const input = inputs[0];
    const rank = @TypeOf(input).rank;
    for (0..output.len()) |linear_index| {
        var remaining = linear_index;
        var source_indices: [rank]usize = undefined;
        var output_indices: [rank]usize = undefined;
        var outside = false;

        comptime var axis = rank;
        inline while (axis > 0) {
            axis -= 1;
            const coordinate = remaining % output.shape[axis];
            remaining /= output.shape[axis];
            output_indices[axis] = coordinate;
            if (coordinates.shifted(coordinate, input.shape[axis], attrs.offsets[axis], attrs.boundary)) |source| {
                source_indices[axis] = source;
            } else {
                outside = true;
            }
        }

        const value = if (comptime attrs.boundary == .constant)
            if (outside) inputs[1].get(.{}) else input.get(source_indices)
        else
            input.get(source_indices);
        output.set(output_indices, value);
    }
}
