//! Static reference materialization with analysis facts for parity tests.
const Graph = @import("../core/graph.zig");

pub fn Executable(
    comptime SourceKey: type,
    comptime capacities: Graph.Capacity,
    comptime raw: anytype,
    comptime semantic_optimization: anytype,
    comptime SemanticValidated: type,
    comptime semantic_analysis: anytype,
    comptime executable_search: anytype,
    comptime selection: @import("search.zig").SelectionOptions,
    comptime Validated: type,
    comptime lifetimes: anytype,
    comptime SourcePlan: type,
    comptime OutputPlan: type,
    comptime MemoryPlan: type,
    comptime source_name_table: []const [:0]const u8,
) type {
    const graph = Validated.graph;
    const Inspection = struct {
        pub const raw_capacity = @import("finalization.zig").count(raw);
        pub const semantic_capacity = @import("finalization.zig").count(SemanticValidated.graph);
        pub const raw_graph = raw;
        pub const semantic_graph = SemanticValidated.graph;
        pub const semantic_optimization_result = semantic_optimization;
        pub const semantic_provenance = semantic_optimization.provenance;
        pub const semantic_analysis_result = semantic_analysis;
        pub const reference_executable_candidate = executable_search.reference;
        pub const executable_candidate_frontier = executable_search.frontier;
        pub const executable_candidate_count = executable_search.generated_count;
        pub const search_executable_limit_reached = executable_search.executable_limit_reached;
        pub const search_composition_attempts = executable_search.composition_attempts;
        pub const search_composition_limit_reached = executable_search.composition_limit_reached;
        pub const representation_candidate_count = executable_search.representation_candidate_count;
        pub const fusion_candidate_count = executable_search.fusion_candidate_count;
        pub const layout_candidate_count = executable_search.layout_candidate_count;
        pub const remap_candidate_count = executable_search.remap_candidate_count;
        pub const contraction_candidate_count = executable_search.contraction_candidate_count;
        pub const generated_contraction_strategies = executable_search.generated_contraction_strategies;
        pub const selection_options = selection;
        pub const selected_executable_candidate_index = executable_search.selectedIndex(selection);
        pub const selected_executable_candidate = candidate: {
            const selected = executable_search.selected(selection);
            break :candidate @import("search.zig").PlanCandidate(capacities){
                .executable = graph,
                .lifetimes = selected.lifetimes,
                .storage = selected.storage,
                .outputs = selected.outputs,
                .origin = selected.origin,
                .fusion_regime = selected.fusion_regime,
                .layout_regime = selected.layout_regime,
                .remap_regime = selected.remap_regime,
                .schedule = selected.schedule,
                .cost = selected.cost,
            };
        };
    };
    const Selected = struct {
        pub const program = graph;
        pub const source_plan = SourcePlan;
        pub const output_plan = OutputPlan;
        pub const memory_plan = MemoryPlan;
        pub const lifetime_analysis = lifetimes;
        pub const source_names = source_name_table;
    };
    const Base = @import("../core/executable.zig").materialize(
        SourceKey,
        @import("../ir/executable.zig").capture(Selected),
    );
    return struct {
        pub const SourceKeyType = Base.SourceKeyType;
        pub const SourceError = Base.SourceError;
        pub const OutputError = Base.OutputError;
        pub const program = Base.program;
        pub const executable_zgir = Base.executable_zgir;
        pub const structural_fingerprint = Base.structural_fingerprint;
        pub const memory_plan = Base.memory_plan;
        pub const internal_capacity = Base.internal_capacity;
        pub const lifetime_analysis = Base.lifetime_analysis;
        pub const source_plan = Base.source_plan;
        pub const output_plan = Base.output_plan;
        pub const source_names = Base.source_names;
        pub const Runtime = Base.Runtime;
        pub const raw_capacity = Inspection.raw_capacity;
        pub const semantic_capacity = Inspection.semantic_capacity;
        pub const raw_graph = Inspection.raw_graph;
        pub const semantic_graph = Inspection.semantic_graph;
        pub const semantic_optimization_result = Inspection.semantic_optimization_result;
        pub const semantic_provenance = Inspection.semantic_provenance;
        pub const semantic_analysis_result = Inspection.semantic_analysis_result;
        pub const reference_executable_candidate = Inspection.reference_executable_candidate;
        pub const executable_candidate_frontier = Inspection.executable_candidate_frontier;
        pub const executable_candidate_count = Inspection.executable_candidate_count;
        pub const search_executable_limit_reached = Inspection.search_executable_limit_reached;
        pub const search_composition_attempts = Inspection.search_composition_attempts;
        pub const search_composition_limit_reached = Inspection.search_composition_limit_reached;
        pub const representation_candidate_count = Inspection.representation_candidate_count;
        pub const fusion_candidate_count = Inspection.fusion_candidate_count;
        pub const layout_candidate_count = Inspection.layout_candidate_count;
        pub const remap_candidate_count = Inspection.remap_candidate_count;
        pub const contraction_candidate_count = Inspection.contraction_candidate_count;
        pub const generated_contraction_strategies = Inspection.generated_contraction_strategies;
        pub const selection_options = Inspection.selection_options;
        pub const selected_executable_candidate_index = Inspection.selected_executable_candidate_index;
        pub const selected_executable_candidate = Inspection.selected_executable_candidate;
    };
}
