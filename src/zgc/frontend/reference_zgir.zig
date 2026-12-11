//! Static frontend adapter used only by compiler parity tests.
const std = @import("std");
const Source = @import("../storage/source.zig");
const Semantic = @import("../ir/semantic.zig");
pub const Document = Semantic.Document;
pub const parse = Semantic.parse;
pub const write = Semantic.write;
pub const fromText = @import("instantiation.zig").semanticFromZgir;

/// Borrow frontend-produced immutable constants without constructing a compiler graph.
pub fn fromDefinition(comptime definition: anytype, comptime configuration: anytype) Document {
    @setEvalBranchQuota(1_000_000 + definition.tensor_count * 1_000);
    const Constants = struct {
        const Sources = Source.Plan(@TypeOf(definition).Source, @TypeOf(definition).bounds, definition, configuration);
        const source_count = count: {
            var result: usize = 0;
            for (definition.sources) |source| if (source != null) {
                result += 1;
            };
            break :count result;
        };
        const document: Document = .{
            .graph = .{ .nodes = &definition.nodes, .tensors = &definition.tensors, .input_refs = &definition.input_refs, .outputs = &definition.outputs, .sources = &definition.sources, .node_ct = definition.node_count, .tensor_ct = definition.tensor_count, .input_ref_ct = definition.input_ref_count, .output_ct = definition.output_count, .source_ct = source_count },
            .source_names = &definition.source_names,
            .source_bindings = &Sources.source_bindings,
        };
    };
    return Constants.document;
}

pub fn writeDefinition(writer: *std.Io.Writer, comptime definition: anytype, comptime configuration: anytype) !void {
    try write(writer, comptime fromDefinition(definition, configuration));
}
