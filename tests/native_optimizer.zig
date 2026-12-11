const std = @import("std");
const internal = @import("zgc_internal");
const zgc = internal.api;

const semantic = zgc.semantic_zgir.fromText(
    \\zgir 1
    \\%0 = input(name="input", dtype=f32, shape=[2,2], binding=bound)
    \\%1 = parameter(name="weights", dtype=f32, shape=[2,2], binding=owned)
    \\%2 = matmul(%0, %1)
    \\%3 = relu(%2)
    \\%4 = neg(%3)
    \\%5 = sum(%4, axes=[1], keep_dims=false)
    \\outputs = [%5]
);
const Definition = @TypeOf(semantic.definition);
const capacity = internal.construction.count(Definition, semantic.definition);
const raw = internal.construction.GraphConstruction(Definition, capacity).build(semantic.definition);

test "semantic optimization and physical analyses execute on native graph values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const scope = internal.compiler_memory.Scope.enter(arena.allocator());
    defer scope.leave();
    var graph = raw;
    std.mem.doNotOptimizeAway(&graph);
    const optimized = internal.semantic_optimization.SemanticOptimization(capacity).optimize(graph, .{});
    const facts = internal.analysis.SemanticAnalysis(capacity).analyze(.{ .graph = optimized.graph });
    const fusion = internal.analysis.FusionAnalysis(capacity).analyze(optimized.graph, facts);
    const layout = internal.analysis.LayoutAnalysis(capacity).analyze(optimized.graph, facts);
    const remap = internal.analysis.RemapAnalysis(capacity).analyze(optimized.graph, facts);
    const contraction = internal.analysis.ContractionAnalysis(capacity).analyze(optimized.graph);
    try std.testing.expect(fusion.count >= 1);
    try std.testing.expect(layout.count >= 1);
    try std.testing.expect(remap.count >= 1);
    try std.testing.expectEqual(@as(usize, 4), contraction.count);
    const SourcePlan = zgc.memory.Source.Plan(Definition.Source, capacity, raw, &semantic.source_configuration);
    const result = internal.search.ExecutableSearch(capacity).search(
        SourcePlan,
        .{ .graph = optimized.graph },
        facts,
        fusion,
        layout,
        remap,
        contraction,
        .owned,
        .{},
        .{ .max_executables = 16, .max_composition_attempts = 32 },
    );
    const selected = result.selected(.{});
    try std.testing.expect(result.generated_count > 1);
    try std.testing.expect(selected.executable.node_ct > 0);
}

fn expectSameProgram(comptime frontend: type, comptime outputs: zgc.memory.Output.Binding) !void {
    return expectSameProgramWithSearch(frontend, outputs, .{ .max_executables = 24, .max_composition_attempts = 64 });
}

fn expectSameProgramWithSearch(comptime frontend: type, comptime outputs: zgc.memory.Output.Binding, comptime search: internal.search.Options) !void {
    @setEvalBranchQuota(10_000_000);
    const configuration = frontend.source_configuration[0..];
    const Reference = frontend.definition.executableWith(.{ .sources = configuration, .outputs = outputs, .search = search });
    const expected = comptime zgc.executable_zgir.capture(Reference);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const document = zgc.semantic_zgir.fromDefinition(frontend.definition, configuration);
    var result = try zgc.compiler.run(std.testing.allocator, document, .{ .search = search, .outputs = outputs });
    defer result.deinit(std.testing.allocator);
    try std.testing.expectEqualDeep(expected, result.program);
    try std.testing.expectEqualDeep(Reference.selected_executable_candidate.cost, result.selected_cost);
    try std.testing.expectEqual(Reference.executable_candidate_count, result.candidates_evaluated);
}

test "dense runtime search matches the static reference with the complete search budget" {
    try expectSameProgramWithSearch(zgc.semantic_zgir.fromText(
        \\zgir 1
        \\%0 = input(name="input", dtype=f32, shape=[32,128], binding=bound)
        \\%1 = parameter(name="w1", dtype=f32, shape=[128,64], binding=owned)
        \\%2 = parameter(name="b1", dtype=f32, shape=[64], binding=owned)
        \\%3 = parameter(name="w2", dtype=f32, shape=[64,10], binding=owned)
        \\%4 = parameter(name="b2", dtype=f32, shape=[10], binding=owned)
        \\%5 = matmul(%0,%1)
        \\%6 = add(%5,%2)
        \\%7 = relu(%6)
        \\%8 = matmul(%7,%3)
        \\%9 = add(%8,%4)
        \\%10 = softmax(%9, axis=1)
        \\outputs = [%10]
    ), .owned, .{});
}

test "runtime search retains identical kernel, layout, schedule and storage decisions" {
    try expectSameProgram(semantic, .owned);
    try expectSameProgram(semantic, .bound);
    try expectSameProgram(zgc.semantic_zgir.fromText(
        \\zgir 1
        \\%0 = input(name="input", dtype=f32, shape=[8], binding=owned)
        \\%1 = neg(%0)
        \\%2 = relu(%1)
        \\%3 = shift(%2, offsets=[1], boundary=wrap)
        \\%4 = shift(%2, offsets=[-1], boundary=wrap)
        \\%5 = concat([%3, %4], axis=0)
        \\outputs = [%5]
    ), .owned);
}

test "interruption retains a valid selected program" {
    const Stop = struct {
        fn requested(_: *anyopaque) bool {
            return true;
        }
    };
    var context: u8 = 0;
    const interrupt: zgc.compiler.Interrupt = .{ .context = &context, .requested = Stop.requested };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const document = zgc.semantic_zgir.fromDefinition(semantic.definition, &semantic.source_configuration);
    var result = try zgc.compiler.run(std.testing.allocator, document, .{ .search = .{ .interrupt = &interrupt } });
    defer result.deinit(std.testing.allocator);
    try result.program.validate();
    try std.testing.expectEqual(@as(usize, 1), result.candidates_evaluated);
    try std.testing.expectEqual(.interrupted, result.termination);
}
