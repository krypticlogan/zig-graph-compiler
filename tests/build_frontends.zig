const std = @import("std");
const zgc = @import("zgc_internal").public_api;

test "example graph functions produce semantic ZGIR at runtime" {
    inline for (.{
        @import("life_graph").Graph(zgc),
        @import("lbm_graph").Graph(zgc),
        @import("free_surface_graph").Graph(zgc),
        @import("classifier_graph").Graph(zgc, @import("classifier_params")),
    }) |Model| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var builder = zgc.Builder.init(arena.allocator());
        Model.define(&builder);
        const document = builder.finish();
        try document.validate();
        try std.testing.expect(document.graph.output_ct > 0);
        var serialized: std.Io.Writer.Allocating = .init(arena.allocator());
        try zgc.semantic_zgir.write(&serialized.writer, document);
        const roundtrip = try zgc.semantic_zgir.parse(arena.allocator(), serialized.written());
        try std.testing.expectEqualDeep(document, roundtrip);
    }
}
