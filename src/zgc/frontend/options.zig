/// Axes omitted with `null` reduce the entire tensor. Reduced dimensions are
/// removed unless `keep_dims` retains them as singleton dimensions.
pub const ReductionOptions = struct {
    /// Axes to reduce. `null` reduces every axis.
    axes: ?[]const i8 = null,
    /// Preserve reduced axes as extent-one dimensions.
    keep_dims: bool = false,
};

pub const FlattenOptions = struct {
    /// First axis in the inclusive flattened range.
    start_axis: i8 = 0,
    /// Last axis in the inclusive flattened range.
    end_axis: i8 = -1,
};

pub const SliceOptions = struct {
    /// Axis containing the selected range.
    axis: i8,
    /// Inclusive range start.
    start: usize = 0,
    /// Exclusive range end. `null` selects through the axis extent.
    end: ?usize = null,
    /// Positive distance between selected elements.
    step: usize = 1,
};

pub const PadOptions = struct {
    /// Padding width before each input axis.
    before: []const usize,
    /// Padding width after each input axis.
    after: []const usize,
};

pub const WindowOptions = struct {
    /// Window extent over each selected trailing axis.
    sizes: []const usize,
    /// Step between adjacent window origins. Defaults to one per axis.
    strides: ?[]const usize = null,
    /// Spacing between elements within each window. Defaults to one per axis.
    dilations: ?[]const usize = null,
};
