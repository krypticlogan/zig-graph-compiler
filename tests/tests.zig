test {
    _ = @import("network.zig");
    _ = @import("definition.zig");
    _ = @import("model.zig");
    _ = @import("inspect.zig");
    _ = @import("lifetime_analysis.zig");
    _ = @import("memory_reuse.zig");
    _ = @import("compiler_traversal.zig");
    _ = @import("coordinate_mapping.zig");
    _ = @import("program_construction.zig");
    _ = @import("fusion.zig");
    _ = @import("executable_search.zig");
    _ = @import("semantic_optimization.zig");
    _ = @import("tensor_view.zig");
    _ = @import("tensor_ops/tests.zig");
    _ = @import("validation.zig");
    _ = @import("dtypes.zig");
    _ = @import("artifact_abi.zig");
    _ = @import("serialized_frontend.zig");
    _ = @import("numerical_validation.zig");
    _ = @import("bound_outputs.zig");
    _ = @import("executable_zgir.zig");
    _ = @import("native_optimizer.zig");
    _ = @import("dynamic_optimizer.zig");
    _ = @import("runtime_builder.zig");
    _ = @import("build_frontends.zig");
}
