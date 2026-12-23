//! Private entry point for repository tests and compiler benchmarks.
//! Keep the public API and internals in one module so Zig types share identity.
pub const api = @import("zgc/testing/reference_api.zig");
pub const public_api = @import("root.zig");
// Example graphs import this module as zgc in the shared test binary.
pub const Builder = public_api.Builder;
pub const Expression = public_api.Expression;
pub const memory = public_api.memory;
pub const ext = public_api.ext;
pub const analysis = @import("zgc/compiler/analysis/root.zig");
pub const planning = @import("zgc/compiler/planning/root.zig");
pub const search = @import("zgc/compiler/search.zig");
pub const finalization = @import("zgc/compiler/finalization.zig");
pub const traversal = @import("zgc/compiler/traversal.zig");
pub const scheduling = @import("zgc/compiler/scheduling.zig");
pub const ready_queue = @import("zgc/compiler/ready_queue.zig");
pub const Validation = @import("zgc/validation.zig");
pub const Op = @import("zgc/operations/semantic.zig").Op;
pub const Graph = @import("zgc/core/graph.zig");
pub const Inspect = @import("zgc_inspect_impl");

pub const node_set = @import("zgc/compiler/node_set.zig");

pub const program_builder = @import("zgc/compiler/program_builder.zig");
pub const Program = @import("zgc/execution/program.zig").Program;
pub const compiler_memory = @import("zgc/compiler/memory.zig");
pub const construction = @import("zgc/compiler/construction.zig");
pub const semantic_optimization = @import("zgc/compiler/semantic_optimization.zig");
