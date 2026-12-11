//! Private static reference API for compiler and execution parity tests.
const current = @import("../../root.zig");
const definition = @import("../frontend/definition.zig");
pub const DefinitionBuilder = definition.DefinitionBuilder;
pub const Expr = @import("../frontend/expressive.zig").Expression(DefinitionBuilder, definition.Value);
pub const Value = definition.Value;
pub const Builder = current.Builder;
pub const Expression = current.Expression;
pub const Tensor = current.Tensor;
pub const artifact = current.artifact;
pub const compiler = current.compiler;
pub const executable_zgir = current.executable_zgir;
pub const semantic_zgir = @import("../frontend/reference_zgir.zig");
pub const materialize = current.materialize;
pub const memory = struct {
    pub const Dtype = current.memory.Dtype;
    pub const ScalarValue = current.memory.ScalarValue;
    pub const Source = @import("../storage/source.zig");
    pub const Output = @import("../storage/output.zig");
};
pub const op_options = current.op_options;
pub const ext = current.ext;
pub const compile = struct {
    pub const executableFromZgir = @import("../frontend/instantiation.zig").executableFromZgir;
    pub const executableFromZgirWithOptions = @import("../frontend/instantiation.zig").executableFromZgirWithOptions;
};
