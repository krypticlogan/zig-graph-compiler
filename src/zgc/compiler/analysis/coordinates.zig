const Memory = @import("../memory.zig");
const Graph = @import("../../core/graph.zig");
const Tensor = @import("../../core/tensor.zig");
const Semantic = @import("../../operations/semantic.zig");
const shift_coordinates = @import("../../operations/coordinates.zig");

/// A logical pull access.
pub fn Mapping(comptime max_rank: ?usize) type {
    return struct {
        const Self = @This();

        shape: []const usize,
        cases: []const Case,
        fallback: ?Tensor.Id = null,

        pub const Axis = union(enum) {
            dimension: u8,
            constant: usize,
            affine: struct { dimension: u8, scale: usize = 1, offset: isize = 0 },
            shift: struct {
                dimension: u8,
                extent: usize,
                offset: isize,
                boundary: Semantic.Op.Compute.ShiftAttrs.Boundary,
                runs: []const shift_coordinates.Run = &.{},
            },

            fn resolve(axis: Axis, output: Memory.Array(usize, max_rank)) ?usize {
                return switch (axis) {
                    .dimension => |dimension| output[dimension],
                    .constant => |value| value,
                    .affine => |affine| blk: {
                        const value = @as(i128, @intCast(output[affine.dimension])) *
                            @as(i128, @intCast(affine.scale)) + affine.offset;
                        if (value < 0) break :blk null;
                        break :blk @intCast(value);
                    },
                    .shift => |shift| shift_coordinates.shifted(
                        output[shift.dimension],
                        shift.extent,
                        shift.offset,
                        shift.boundary,
                    ),
                };
            }
        };

        pub const Guard = struct { axis: u8, start: usize, end: usize };
        pub const Case = struct {
            input: Tensor.Id,
            guard: ?Guard = null,
            coordinates: []const Axis,
        };
        pub const Resolved = struct {
            pub fn workspace(value: @This()) @This() {
                var result = value;
                result.coordinates = Memory.array(usize, max_rank, Memory.sizes().max_rank, 0);
                return result;
            }
            tensor: Tensor.Id,
            coordinates: Memory.Array(usize, max_rank) = if ((max_rank) != null) @splat(0) else &.{},
            rank: usize,
        };

        /// Resolve a logical output coordinate without consulting layout.
        pub fn resolve(self: Self, output: Memory.Array(usize, max_rank)) ?Resolved {
            for (self.shape, 0..) |extent, axis| {
                if (output[axis] >= extent) return null;
            }
            for (self.cases) |case| {
                const matches = if (case.guard) |guard|
                    output[guard.axis] >= guard.start and output[guard.axis] < guard.end
                else
                    true;
                if (matches) {
                    var result = Resolved.workspace(.{ .tensor = case.input, .rank = case.coordinates.len });
                    for (case.coordinates, 0..) |coordinate, axis| {
                        result.coordinates[axis] = coordinate.resolve(output) orelse {
                            const fill = self.fallback orelse return null;
                            return .{ .tensor = fill, .rank = 0 };
                        };
                    }
                    return result;
                }
            }
            return null;
        }
    };
}

/// Logical mappings computed once for the validated semantic graph.
pub fn Facts(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn workspace(value: @This()) @This() {
            var result = value;
            result.maps = Memory.array(?*const Mapping(Memory.rank(capacity)), if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, null);
            result.node_mapping = Memory.array(?Id, if (capacity) |c| c.max_nodes else null, Memory.sizes().max_nodes, null);
            return result;
        }
        pub const Id = usize;

        maps: Memory.Array(?*const Mapping(Memory.rank(capacity)), if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(null) else &.{},
        node_mapping: Memory.Array(?Id, if (capacity) |c| c.max_nodes else null) = if (capacity != null) @splat(null) else &.{},
        count: usize = 0,

        pub fn forNode(self: @This(), node_id: usize) ?*const Mapping(Memory.rank(capacity)) {
            const id = self.node_mapping[node_id] orelse return null;
            return self.maps[id];
        }
    };
}

pub fn Analysis(comptime capacity: ?Graph.Capacity) type {
    return struct {
        const SemanticGraph = Graph.Graph(capacity, Semantic.Op);

        pub fn analyze(graph: SemanticGraph) Facts(capacity) {
            var facts: Facts(capacity) = Memory.init(Facts(capacity));
            for (0..graph.node_ct) |node_id| {
                if (Mapper(capacity).forNode(graph, node_id)) |mapping| {
                    const frozen = mapping;
                    facts.maps[facts.count] = Memory.freeze(frozen);
                    facts.node_mapping[node_id] = facts.count;
                    facts.count += 1;
                }
            }
            return facts;
        }
    };
}

/// Build a logical pull mapping only when a consumer needs one.
pub fn Mapper(comptime capacity: ?Graph.Capacity) type {
    return struct {
        const SemanticGraph = Graph.Graph(capacity, Semantic.Op);
        const Map = Mapping(Memory.rank(capacity));

        pub fn forNode(graph: SemanticGraph, node_id: usize) ?Map {
            const node = graph.nodes[node_id].?;
            return switch (node.op) {
                .view => |view| switch (view) {
                    .slice => |attrs| slice(graph, node, attrs),
                    else => null,
                },
                .compute => |compute| switch (compute) {
                    .shift => |attrs| shift(graph, node, attrs),
                    .concat => |attrs| concat(graph, node, attrs),
                    else => null,
                },
            };
        }

        /// Access from a pointwise iteration domain to one broadcast input.
        pub fn pointwiseInput(output: anytype, input: anytype, input_id: Tensor.Id) ?Map {
            if (input.rank > output.rank) return null;
            var coordinates: Memory.Array(Map.Axis, Memory.rank(capacity)) = Memory.array(Map.Axis, Memory.rank(capacity), Memory.sizes().max_rank, undefined);
            const leading = output.rank - input.rank;
            for (0..input.rank) |axis| {
                const output_axis = axis + leading;
                coordinates[axis] = if (input.at(axis) == output.at(output_axis))
                    .{ .dimension = @intCast(output_axis) }
                else if (input.at(axis) == 1)
                    .{ .constant = 0 }
                else
                    return null;
            }
            const axes = Memory.copy(Map.Axis, coordinates[0..input.rank]);
            const cases = [_]Map.Case{.{ .input = input_id, .coordinates = axes }};
            return .{ .shape = Memory.copy(usize, output.slice()), .cases = Memory.copy(Map.Case, &cases) };
        }

        fn slice(graph: SemanticGraph, node: SemanticGraph.Node, attrs: Semantic.Op.View.SliceAttrs) Map {
            const output = graph.tensors[node.result].?;
            const rank = output.shape.rank;
            const axis: usize = @intCast(attrs.axis);
            var coordinates: Memory.Array(Map.Axis, Memory.rank(capacity)) = Memory.array(Map.Axis, Memory.rank(capacity), Memory.sizes().max_rank, undefined);
            for (0..rank) |index| {
                coordinates[index] = if (index == axis)
                    .{ .affine = .{ .dimension = @intCast(index), .scale = attrs.step, .offset = @intCast(attrs.start) } }
                else
                    .{ .dimension = @intCast(index) };
            }
            const axes = Memory.copy(Map.Axis, coordinates[0..rank]);
            const cases = [_]Map.Case{.{ .input = graph.input_refs[node.input_start].?, .coordinates = axes }};
            return .{ .shape = Memory.copy(usize, output.shape.slice()), .cases = Memory.copy(Map.Case, &cases) };
        }

        fn shift(graph: SemanticGraph, node: SemanticGraph.Node, attrs: Semantic.Op.Compute.ShiftAttrs) Map {
            const input_id = graph.input_refs[node.input_start].?;
            const input = graph.tensors[input_id].?;
            const output = graph.tensors[node.result].?;
            const rank = output.shape.rank;
            var coordinates: Memory.Array(Map.Axis, Memory.rank(capacity)) = Memory.array(Map.Axis, Memory.rank(capacity), Memory.sizes().max_rank, undefined);
            for (0..rank) |axis| {
                const frozen_runs = if (@inComptime()) runs: {
                    const axis_runs = shift_coordinates.runs(input.shape.at(axis), attrs.offsets[axis], attrs.boundary);
                    break :runs Memory.copy(shift_coordinates.Run, axis_runs.values[0..axis_runs.count]);
                } else shift_coordinates.nativeRuns(input.shape.at(axis), attrs.offsets[axis], attrs.boundary);
                coordinates[axis] = .{ .shift = .{
                    .dimension = @intCast(axis),
                    .extent = input.shape.at(axis),
                    .offset = attrs.offsets[axis],
                    .boundary = attrs.boundary,
                    .runs = frozen_runs,
                } };
            }
            const axes = Memory.copy(Map.Axis, coordinates[0..rank]);
            const cases = [_]Map.Case{.{ .input = input_id, .coordinates = axes }};
            return .{
                .shape = Memory.copy(usize, output.shape.slice()),
                .cases = Memory.copy(Map.Case, &cases),
                .fallback = if (attrs.boundary == .constant) graph.input_refs[node.input_start + 1].? else null,
            };
        }

        fn concat(graph: SemanticGraph, node: SemanticGraph.Node, attrs: Semantic.Op.Compute.ConcatAttrs) Map {
            const output = graph.tensors[node.result].?;
            const rank = output.shape.rank;
            const axis: usize = @intCast(attrs.axis);
            var cases: Memory.Array(Map.Case, if (capacity) |c| c.max_input_refs else null) = Memory.array(Map.Case, if (capacity) |c| c.max_input_refs else null, Memory.sizes().max_input_refs, undefined);
            var start: usize = 0;
            for (0..node.input_count) |input_index| {
                const input_id = graph.input_refs[node.input_start + input_index].?;
                const input = graph.tensors[input_id].?;
                const end = start + input.shape.at(axis);
                var coordinates: Memory.Array(Map.Axis, Memory.rank(capacity)) = Memory.array(Map.Axis, Memory.rank(capacity), Memory.sizes().max_rank, undefined);
                for (0..rank) |index| {
                    coordinates[index] = if (index == axis)
                        .{ .affine = .{ .dimension = @intCast(index), .offset = -@as(isize, @intCast(start)) } }
                    else
                        .{ .dimension = @intCast(index) };
                }
                const axes = Memory.copy(Map.Axis, coordinates[0..rank]);
                cases[input_index] = .{
                    .input = input_id,
                    .guard = .{ .axis = @intCast(axis), .start = start, .end = end },
                    .coordinates = axes,
                };
                start = end;
            }
            const frozen_cases = Memory.copy(Map.Case, cases[0..node.input_count]);
            return .{ .shape = Memory.copy(usize, output.shape.slice()), .cases = frozen_cases };
        }
    };
}
