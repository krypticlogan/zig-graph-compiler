//! Public frontend ZGC API.

pub const version = @import("version.zig").current;
pub const version_string = @import("version.zig").string;

pub const build = struct {
    pub const Expr = @import("zgc/ir/semantic_builder.zig").Builder.Expr;
    pub const Builder = @import("zgc/ir/semantic_builder.zig").Builder;
    pub const Expression = @import("zgc/ir/semantic_builder.zig").Builder.Expr;
    pub const Value = @import("zgc/ir/semantic_builder.zig").Builder.Value;
    pub const Shape = @import("zgc/ir/semantic_builder.zig").Builder.Shape;
};

/// Optimizer-independent executable contract and Zig specialization backend.
pub const executable_zgir = @import("zgc/ir/executable.zig");
pub const semantic_zgir = @import("zgc/ir/semantic.zig");
pub const materialize = @import("zgc/core/executable.zig").materialize;
pub const compiler = @import("zgc/compiler/root.zig");

pub const op_options = struct {
    pub const ReductionOptions = @import("zgc/frontend/options.zig").ReductionOptions;
    pub const FlattenOptions = @import("zgc/frontend/options.zig").FlattenOptions;
    pub const SliceOptions = @import("zgc/frontend/options.zig").SliceOptions;
    pub const PadOptions = @import("zgc/frontend/options.zig").PadOptions;
    pub const WindowOptions = @import("zgc/frontend/options.zig").WindowOptions;
};

pub const Tensor = @import("zgc/core/tensor.zig");

pub const memory = struct {
    pub const Dtype = @import("zgc/storage/dtype.zig").Dtype;
    pub const ScalarValue = @import("zgc/storage/dtype.zig").ScalarValue;
    pub const Source = struct {
        const storage = @import("zgc/storage/source.zig");
        pub const Binding = storage.Binding;
        pub const Embedded = storage.Embedded;
        pub const owned = storage.owned;
        pub const bound = storage.bound;
        pub const embed = storage.embed;
        pub const embedPacked = storage.embedPacked;
    };
    pub const Output = struct {
        pub const Binding = @import("zgc/storage/output.zig").Binding;
    };
};

/// Runtime ABI for generated executable artifacts.
pub const artifact = struct {
    pub const ABI = @import("artifact/abi.zig");
};

pub const OptimizationTarget = @import("zgc/compiler/search.zig").OptimizationTarget;
pub const Builder = build.Builder;
pub const Expression = build.Expression;
pub const Expr = build.Expr;
pub const Value = build.Value;
pub const Shape = build.Shape;
pub const ext = struct {
    pub const nn = @import("extensions/nn.zig");
    pub const img = @import("extensions/img.zig");
};
