//! Runtime compiler: semantic ZGIR to one selected executable ZGIR program.
const Memory = @import("memory.zig");
const std = @import("std");
const Construction = @import("construction.zig");
const SemanticOptimization = @import("semantic_optimization.zig");
const Analysis = @import("analysis/root.zig");
const Search = @import("search.zig");
const Validation = @import("validation.zig");
const IR = @import("../ir/executable.zig");
const Source = @import("../storage/source.zig");
const Output = @import("../storage/output.zig");
pub const Interrupt = Search.Interrupt;
pub const SearchOptions = Search.Options;

pub const Options = struct {
    search: Search.Options = .{},
    selection: Search.SelectionOptions = .{},
    outputs: Output.Binding = .owned,
};

pub const Result = struct {
    program: IR.Program,
    semantic_nodes: usize,
    candidates_evaluated: usize,
    composition_attempts: usize,
    selected_cost: Search.PlanCost,
    termination: enum { exhausted, executable_limit, composition_limit, interrupted },

    pub fn deinit(result: *@This(), allocator: std.mem.Allocator) void {
        freeProgram(allocator, result.program);
        result.* = undefined;
    }
};

fn freeProgram(allocator: std.mem.Allocator, program: IR.Program) void {
    inline for (@typeInfo(IR.Program).@"struct".field_names) |name| {
        Memory.destroy(allocator, @field(program, name));
    }
}

pub fn run(allocator: std.mem.Allocator, document: @import("../ir/semantic.zig").Document, options: Options) !Result {
    try document.validate();
    if (options.search.max_executables == 0) return error.InvalidSearchLimit;
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const scope = Memory.Scope.enter(scratch.allocator());
    defer scope.leave();
    Memory.setSizes(document.graph.sizes());
    const graph = Construction.fromSemantic(document);
    const SourcePlan = Source.Bindings{ .source_bindings = document.source_bindings };
    Validation.Validation(null).check(graph);
    const optimized = SemanticOptimization.SemanticOptimization(null).optimize(graph, .{});
    Memory.setSizes(optimized.graph.sizes());
    Validation.Validation(null).check(optimized.graph);
    const facts = Analysis.SemanticAnalysis(null).analyze(.{ .graph = optimized.graph });
    const fusions = Analysis.FusionAnalysis(null).analyze(optimized.graph, facts);
    const layouts = Analysis.LayoutAnalysis(null).analyze(optimized.graph, facts);
    const remaps = Analysis.RemapAnalysis(null).analyze(optimized.graph, facts);
    const contractions = Analysis.ContractionAnalysis(null).analyze(optimized.graph);
    const searched = Search.ExecutableSearch(null).search(SourcePlan, .{ .graph = optimized.graph }, facts, fusions, layouts, remaps, contractions, options.outputs, .{}, options.search);
    if (options.selection.frontier_index) |index| {
        if (index >= searched.frontier.count) return error.InvalidFrontierIndex;
    }
    const selected = searched.selected(options.selection);
    const output_scope = Memory.Scope.enter(allocator);
    defer output_scope.leave();
    const program = exportSelected(selected, document.source_bindings, document.source_names);
    errdefer freeProgram(allocator, program);
    try program.validate();
    return .{ .program = program, .semantic_nodes = optimized.graph.node_ct, .candidates_evaluated = searched.generated_count, .composition_attempts = searched.composition_attempts, .selected_cost = selected.cost, .termination = if (searched.interrupted) .interrupted else if (searched.executable_limit_reached) .executable_limit else if (searched.composition_limit_reached) .composition_limit else .exhausted };
}

fn exportSelected(candidate: anytype, source_bindings: []const Source.Binding, names: []const [:0]const u8) IR.Program {
    const program = &candidate.executable;
    const tensors = Memory.alloc(IR.TensorInfo, program.tensor_ct);
    for (tensors, 0..) |*tensor, id| {
        const info = program.tensors[id].?;
        tensor.* = .{
            .dtype = info.dtype,
            .shape = Memory.copy(usize, info.shape.slice()),
            .strides = Memory.copy(isize, info.layout.strides[0..info.shape.rank]),
            .offset = info.layout.offset,
            .storage_tensor = info.storage_tensor,
            .origin = info.origin,
        };
    }
    const invocations = Memory.alloc(IR.Invocation, program.node_ct);
    for (invocations, 0..) |*invocation, id| {
        const node = program.nodes[id].?;
        invocation.* = .{
            .op = Memory.clone(node.op),
            .input_start = node.input_start,
            .input_count = node.input_count,
            .output_start = node.output_start,
            .output_count = node.output_count,
        };
    }
    var source_count = program.sources.len;
    while (source_count != 0 and program.sources[source_count - 1] == null) source_count -= 1;
    const owned_names = Memory.alloc([:0]const u8, names.len);
    for (names, owned_names) |name, *owned| owned.* = Memory.allocator().dupeSentinel(u8, name, 0) catch @panic("compiler allocation failed");
    return .{
        .invocations = invocations,
        .tensors = tensors,
        .input_refs = references(program.input_refs[0..program.input_ref_ct]),
        .output_refs = references(program.output_refs[0..program.output_ref_ct]),
        .outputs = references(program.outputs[0..program.output_ct]),
        .sources = Memory.copy(?@import("../core/tensor.zig").Source, program.sources[0..source_count]),
        .materialized = Memory.copy(bool, program.materialized[0..program.tensor_ct]),
        .source_names = owned_names,
        .source_bindings = Memory.clone(source_bindings[0..source_count]),
        .lifetimes = Memory.copy(IR.Lifetime, candidate.lifetimes),
        .storage = .{
            .tensor_regions = Memory.copy(?@import("../storage/storage.zig").StorageRegion, candidate.storage.tensor_regions),
            .byte_count = candidate.storage.byte_count,
            .alignment = candidate.storage.alignment,
        },
        .output = .{
            .binding = candidate.outputs.binding,
            .root_output_indices = Memory.copy(?usize, candidate.outputs.root_output_indices),
        },
    };
}

fn references(values: []const ?usize) []const usize {
    const result = Memory.alloc(usize, values.len);
    for (result, values) |*destination, source| destination.* = source.?;
    return result;
}
