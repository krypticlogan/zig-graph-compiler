//! Logical semantic ZGIR shared by every frontend and compiler analysis.
const std = @import("std");
const Tensor = @import("../core/tensor.zig");
const Memory = @import("../compiler/memory.zig");
const Source = @import("../storage/source.zig");
pub const Node = @import("semantic_definition.zig").Node;
pub const format_version: u32 = 1;

pub const Shape = @import("semantic_definition.zig").Shape;
pub const TensorInfo = @import("semantic_definition.zig").TensorInfo;

pub const Graph = struct {
    nodes: []const Node,
    tensors: []const TensorInfo,
    input_refs: []const Tensor.Id,
    outputs: []const Tensor.Id,
    sources: []const ?Tensor.Source,
    node_ct: usize,
    tensor_ct: usize,
    input_ref_ct: usize,
    output_ct: usize,
    source_ct: usize,

    pub fn sizes(self: Graph) @import("../core/graph.zig").Capacity {
        var rank: usize = 0;
        for (self.tensors[0..self.tensor_ct]) |info| rank = @max(rank, info.shape.rank);
        return .{ .max_nodes = self.node_ct, .max_tensors = self.tensor_ct, .max_input_refs = self.input_ref_ct, .max_outputs = self.output_ct, .max_sources = self.sources.len, .max_rank = rank };
    }
};

pub const Document = struct {
    version: u32 = format_version,
    graph: Graph,
    source_names: []const [:0]const u8,
    source_bindings: []const Source.Binding,

    pub fn validate(self: Document) !void {
        if (self.version != format_version) return error.UnsupportedSemanticZgirVersion;
        const graph = self.graph;
        if (graph.node_ct > graph.nodes.len or graph.tensor_ct > graph.tensors.len or
            graph.input_ref_ct > graph.input_refs.len or graph.output_ct > graph.outputs.len or
            graph.source_ct > graph.sources.len) return error.InvalidGraphSize;
        if (self.source_names.len < graph.sources.len or self.source_bindings.len < graph.sources.len)
            return error.InvalidSourceTable;
        var source_count: usize = 0;
        for (graph.sources, 0..) |entry, source_id| {
            const source = entry orelse continue;
            if (source.tensor >= graph.tensor_ct) return error.InvalidSource;
            const origin = graph.tensors[source.tensor].origin;
            if (origin != .source or origin.source != source_id) return error.InvalidSource;
            source_count += 1;
        }
        if (source_count != graph.source_ct) return error.InvalidSourceTable;
        for (graph.tensors[0..graph.tensor_ct], 0..) |info, id| {
            if (info.shape.rank != info.shape.dims.len) return error.InvalidTensorGeometry;
            for (info.shape.slice()) |extent| if (extent == 0) return error.InvalidTensorGeometry;
            switch (info.origin) {
                .node => |node_id| {
                    if (node_id >= graph.node_ct or graph.nodes[node_id].result != id) return error.InvalidProducer;
                },
                .source => |source_id| {
                    if (source_id >= graph.sources.len) return error.InvalidSource;
                    const source = graph.sources[source_id] orelse return error.InvalidSource;
                    if (source.tensor != id) return error.InvalidSource;
                },
                .literal => {},
            }
        }
        for (graph.nodes[0..graph.node_ct], 0..) |node, node_id| {
            if (node.result >= graph.tensor_ct or node.input_start > graph.input_ref_ct or
                node.input_count > graph.input_ref_ct - node.input_start) return error.InvalidNodeReferences;
            const origin = graph.tensors[node.result].origin;
            if (origin != .node or origin.node != node_id) return error.InvalidProducer;
        }
        for (graph.input_refs[0..graph.input_ref_ct]) |id| if (id >= graph.tensor_ct) return error.InvalidTensorReference;
        for (graph.outputs[0..graph.output_ct]) |id| if (id >= graph.tensor_ct) return error.InvalidTensorReference;
    }
};

/// Complete serialized frontend construction into the common logical document.
pub fn fromGraph(graph: anytype, names: []const [:0]const u8, bindings: []const Source.Binding) Document {
    return .{
        .graph = .{
            .nodes = graph.nodes[0..graph.node_ct],
            .tensors = graph.tensors[0..graph.tensor_ct],
            .input_refs = graph.input_refs[0..graph.input_ref_ct],
            .outputs = graph.outputs[0..graph.output_ct],
            .sources = graph.sources[0..graph.source_slots],
            .node_ct = graph.node_ct,
            .tensor_ct = graph.tensor_ct,
            .input_ref_ct = graph.input_ref_ct,
            .output_ct = graph.output_ct,
            .source_ct = graph.source_ct,
        },
        .source_names = names,
        .source_bindings = bindings,
    };
}

/// Parse semantic ZGIR into caller-owned arena storage.
pub fn parse(allocator: std.mem.Allocator, text: []const u8) !Document {
    var line: usize = undefined;
    return parseWithLine(allocator, text, &line);
}

/// Parse semantic ZGIR and report the one-based input line on failure.
pub fn parseWithLine(allocator: std.mem.Allocator, text: []const u8, line: *usize) !Document {
    line.* = 1;
    const scope = Memory.Scope.enter(allocator);
    defer scope.leave();
    Memory.setSizes(.{});
    const result = if (std.mem.startsWith(u8, std.mem.trimStart(u8, text, " \t\r\n"), "{")) json: {
        var scanner = std.json.Scanner.initCompleteInput(allocator, text);
        defer scanner.deinit();
        var diagnostic: std.json.Diagnostics = .{};
        scanner.enableDiagnostics(&diagnostic);
        const parsed = std.json.parseFromTokenSource(Document, allocator, &scanner, .{ .allocate = .alloc_always }) catch |err| {
            line.* = @intCast(diagnostic.getLine());
            return err;
        };
        break :json parsed.value;
    } else try @import("semantic_text.zig").parse(text, line);
    try result.validate();
    return result;
}

pub fn write(writer: *std.Io.Writer, document: Document) !void {
    try std.json.Stringify.value(document, .{}, writer);
    try writer.writeByte('\n');
}
