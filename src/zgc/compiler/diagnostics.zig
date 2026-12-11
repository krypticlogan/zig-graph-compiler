//! Opt-in comptime diagnostics. Compile logs intentionally prevent artifact
//! emission. A stop checkpoint flushes diagnostics before a later expensive stage.
pub const Stage = enum {
    definition,
    counting,
    construction,
    raw_validation,
    semantic_optimization,
    semantic_finalization,
    semantic_canonicalization,
    canonical_use_counts,
    canonical_outputs,
    canonical_concat_analysis,
    canonical_tensor_order,
    canonical_rewrite,
    semantic_dead_elimination,
    semantic_provenance,
    semantic_validation,
    semantic_analysis,
    fusion_analysis,
    layout_analysis,
    remap_analysis,
    contraction_analysis,
    source_planning,
    executable_search,
    search_composition,
    search_reference,
    reference_scheduling,
    reference_construction,
    reference_cost,
    search_layout,
    search_validation,
    search_lowering,
    lowering_sink_selection,
    lowering_invocations,
    lowering_finish,
    planned_validation,
    planned_outputs,
    representation_cost,
    search_scheduling,
    planned_lifetimes,
    planned_storage,
    search_representation,
    candidate_validation,
    candidate_lifetimes,
    candidate_outputs,
    candidate_storage,
    candidate_cost,
    selection,
    selected_compaction,
    selected_lifetimes,
    selected_output_plan,
    executable_generation,

    fn detailed(stage: Stage) bool {
        return switch (stage) {
            .semantic_canonicalization,
            .canonical_use_counts,
            .canonical_outputs,
            .canonical_concat_analysis,
            .canonical_tensor_order,
            .canonical_rewrite,
            .semantic_dead_elimination,
            .semantic_provenance,
            .search_composition,
            .search_reference,
            .reference_scheduling,
            .reference_construction,
            .reference_cost,
            .search_layout,
            .search_validation,
            .search_lowering,
            .lowering_sink_selection,
            .lowering_invocations,
            .lowering_finish,
            .planned_validation,
            .planned_outputs,
            .representation_cost,
            .search_scheduling,
            .planned_lifetimes,
            .planned_storage,
            .search_representation,
            .candidate_validation,
            .candidate_lifetimes,
            .candidate_outputs,
            .candidate_storage,
            .candidate_cost,
            => true,
            else => false,
        };
    }
};

pub const Options = struct {
    log: bool = false,
    /// Include optimizer substeps, search representations, and candidate costs.
    detailed: bool = false,
    /// Intentionally fail immediately after this stage, before later work.
    stop_after: ?Stage = null,
    /// One-based occurrence for repeated stage checkpoints.
    stop_after_occurrence: usize = 1,
};

pub fn Trace(comptime options: Options) type {
    return struct {
        fn enabled(comptime stage: Stage) bool {
            return options.stop_after == stage or
                ((options.log or options.stop_after != null) and (!stage.detailed() or options.detailed));
        }

        pub fn begin(comptime stage: Stage) void {
            if (comptime enabled(stage)) @compileLog("zgc.compile", @tagName(stage), "begin");
        }

        pub fn end(comptime stage: Stage, summary: anytype) void {
            if (comptime enabled(stage)) @compileLog("zgc.compile", @tagName(stage), "done", summary);
            if (comptime options.stop_after == stage) @compileError("ZGC diagnostic stop after " ++ @tagName(stage));
        }

        pub fn endAt(comptime stage: Stage, occurrence: usize, summary: anytype) void {
            if (comptime enabled(stage)) @compileLog("zgc.compile", @tagName(stage), "done", summary);
            if (comptime options.stop_after == stage) if (options.stop_after_occurrence == occurrence)
                @compileError("ZGC diagnostic stop after " ++ @tagName(stage));
        }
    };
}
