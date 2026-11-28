const Set = @import("node_set.zig").Set;
const std = @import("std");
const Diagnostics = @import("diagnostics.zig");
const Execution = @import("../execution/execution.zig");
const ProgramFactory = @import("../execution/program.zig").Program;
const Graph = @import("../core/graph.zig");
const Output = @import("../storage/output.zig");
const Storage = @import("../storage/storage.zig");
const Tensor = @import("../core/tensor.zig");
const Elementwise = @import("../operations/elementwise.zig");
const Analysis = @import("analysis/root.zig");
const Scheduling = @import("scheduling.zig");
const validation = @import("validation.zig");
const Planning = @import("planning/root.zig");
const Contraction = @import("planning/contraction.zig");

/// Limits search work, not graph construction, analysis, or final compilation.
pub const Options = struct {
    /// Includes reference executables and every completed schedule variant.
    max_executables: usize = 128,
    /// Counts attempted local branches, including conflicts and duplicates.
    /// The baseline and one greedy compatible anchor are seeded separately.
    max_composition_attempts: usize = 1024,
};

pub fn SearchResult(comptime capacity: Graph.Capacity) type {
    return struct {
        reference: PlanCandidate(capacity),
        frontier: CandidateSet(capacity),
        generated_count: usize,
        composition_attempts: usize,
        composition_limit_reached: bool,
        executable_limit_reached: bool,
        representation_candidate_count: usize,
        fusion_candidate_count: usize,
        layout_candidate_count: usize,
        remap_candidate_count: usize,
        contraction_candidate_count: usize,
        generated_contraction_strategies: [4]bool,

        pub fn selected(comptime result: *const @This(), comptime options: SelectionOptions) *const PlanCandidate(capacity) {
            return result.frontier.candidates[result.selectedIndex(options)].?;
        }

        pub fn selectedIndex(comptime result: *const @This(), comptime options: SelectionOptions) usize {
            if (options.frontier_index) |index| {
                if (index >= result.frontier.count) @compileError("frontier_index is outside the retained executable frontier");
                return index;
            }
            return result.frontier.bestIndex(options.target);
        }
    };
}

/// Half-open execution interval for one tensor's backing storage.
/// A null end marks storage that must remain reserved for the runtime lifetime.
pub const Lifetime = struct {
    begin_node: usize,
    end_node_exclusive: ?usize,

    pub fn isPersistent(lifetime: Lifetime) bool {
        return lifetime.end_node_exclusive == null;
    }
};

pub fn LifetimeSet(comptime tensor_count: usize) type {
    return struct {
        tensor_lifetimes: [tensor_count]Lifetime,
    };
}

/// Computes storage lifetimes for a validated, sequential executable program.
/// Aliasing tensors receive the consolidated lifetime of their storage root.
pub fn LifetimeAnalysis() type {
    return struct {
        pub fn analyze(comptime graph: anytype) LifetimeSet(graph.tensor_ct) {
            var storage_lifetimes: [graph.tensor_ct]?Lifetime = @splat(null);

            for (0..graph.tensor_ct) |tensor_id| {
                if (comptime @hasField(@TypeOf(graph), "materialized")) {
                    if (!graph.materialized[tensor_id]) continue;
                }
                const info = graph.tensors[tensor_id].?;
                if (info.storage_tensor != tensor_id) continue;

                storage_lifetimes[tensor_id] = switch (info.origin) {
                    .source => .{
                        .begin_node = 0,
                        .end_node_exclusive = null,
                    },
                    .node => |node_id| .{
                        .begin_node = node_id,
                        .end_node_exclusive = node_id + 1,
                    },
                    .literal => .{
                        .begin_node = 0,
                        .end_node_exclusive = null,
                    },
                };
            }

            for (0..graph.node_ct) |node_id| {
                const node = graph.nodes[node_id].?;
                for (0..node.input_count) |input_index| {
                    const tensor_id = graph.input_refs[node.input_start + input_index].?;
                    const storage_tensor = graph.tensors[tensor_id].?.storage_tensor;
                    if (storage_lifetimes[storage_tensor].?.end_node_exclusive) |end_node| {
                        storage_lifetimes[storage_tensor].?.end_node_exclusive = @max(
                            end_node,
                            node_id + 1,
                        );
                    }
                }
            }

            for (0..graph.output_ct) |output_index| {
                const tensor_id = graph.outputs[output_index].?;
                const storage_tensor = graph.tensors[tensor_id].?.storage_tensor;
                storage_lifetimes[storage_tensor].?.end_node_exclusive = null;
            }

            var result: LifetimeSet(graph.tensor_ct) = undefined;
            for (0..graph.tensor_ct) |tensor_id| {
                if (comptime @hasField(@TypeOf(graph), "materialized")) {
                    if (!graph.materialized[tensor_id]) {
                        result.tensor_lifetimes[tensor_id] = .{
                            .begin_node = 0,
                            .end_node_exclusive = 0,
                        };
                        continue;
                    }
                }
                const storage_tensor = graph.tensors[tensor_id].?.storage_tensor;
                result.tensor_lifetimes[tensor_id] = storage_lifetimes[storage_tensor].?;
            }
            return result;
        }
    };
}

pub const ConversionCost = struct {
    bytes_read: usize = 0,
    bytes_written: usize = 0,
    estimated_work: u128 = 0,
};

pub const MemoryTraffic = struct {
    bytes_read: u128 = 0,
    bytes_written: u128 = 0,
};

pub const PlanCost = struct {
    estimated_runtime_work: u128,
    arithmetic_work: u128 = 0,
    access_work: u128 = 0,
    register_pressure_work: u128 = 0,
    transfer_work: u128 = 0,
    memory_traffic: MemoryTraffic = .{},
    peak_memory_bytes: usize,
    persistent_memory_bytes: usize,
    scratch_memory_bytes: usize,
    code_size_units: usize,
    conversion: ConversionCost = .{},

    pub fn dominates(lhs: PlanCost, rhs: PlanCost) bool {
        const no_worse = lhs.estimated_runtime_work <= rhs.estimated_runtime_work and
            lhs.memory_traffic.bytes_read <= rhs.memory_traffic.bytes_read and
            lhs.memory_traffic.bytes_written <= rhs.memory_traffic.bytes_written and
            lhs.peak_memory_bytes <= rhs.peak_memory_bytes and
            lhs.persistent_memory_bytes <= rhs.persistent_memory_bytes and
            lhs.scratch_memory_bytes <= rhs.scratch_memory_bytes and
            lhs.code_size_units <= rhs.code_size_units and
            lhs.conversion.estimated_work <= rhs.conversion.estimated_work and
            lhs.conversion.bytes_read <= rhs.conversion.bytes_read and
            lhs.conversion.bytes_written <= rhs.conversion.bytes_written;
        const strictly_better = lhs.estimated_runtime_work < rhs.estimated_runtime_work or
            lhs.memory_traffic.bytes_read < rhs.memory_traffic.bytes_read or
            lhs.memory_traffic.bytes_written < rhs.memory_traffic.bytes_written or
            lhs.peak_memory_bytes < rhs.peak_memory_bytes or
            lhs.persistent_memory_bytes < rhs.persistent_memory_bytes or
            lhs.scratch_memory_bytes < rhs.scratch_memory_bytes or
            lhs.code_size_units < rhs.code_size_units or
            lhs.conversion.estimated_work < rhs.conversion.estimated_work or
            lhs.conversion.bytes_read < rhs.conversion.bytes_read or
            lhs.conversion.bytes_written < rhs.conversion.bytes_written;
        return no_worse and strictly_better;
    }

    pub fn preferredTo(lhs: PlanCost, rhs: PlanCost) bool {
        if (lhs.estimated_runtime_work != rhs.estimated_runtime_work) return lhs.estimated_runtime_work < rhs.estimated_runtime_work;
        const lhs_traffic = lhs.memory_traffic.bytes_read + lhs.memory_traffic.bytes_written;
        const rhs_traffic = rhs.memory_traffic.bytes_read + rhs.memory_traffic.bytes_written;
        if (lhs_traffic != rhs_traffic) return lhs_traffic < rhs_traffic;
        if (lhs.memory_traffic.bytes_written != rhs.memory_traffic.bytes_written) return lhs.memory_traffic.bytes_written < rhs.memory_traffic.bytes_written;
        if (lhs.peak_memory_bytes != rhs.peak_memory_bytes) return lhs.peak_memory_bytes < rhs.peak_memory_bytes;
        if (lhs.persistent_memory_bytes != rhs.persistent_memory_bytes) return lhs.persistent_memory_bytes < rhs.persistent_memory_bytes;
        if (lhs.scratch_memory_bytes != rhs.scratch_memory_bytes) return lhs.scratch_memory_bytes < rhs.scratch_memory_bytes;
        if (lhs.conversion.estimated_work != rhs.conversion.estimated_work) return lhs.conversion.estimated_work < rhs.conversion.estimated_work;
        if (lhs.code_size_units != rhs.code_size_units) return lhs.code_size_units < rhs.code_size_units;
        if (lhs.conversion.bytes_read != rhs.conversion.bytes_read) return lhs.conversion.bytes_read < rhs.conversion.bytes_read;
        return lhs.conversion.bytes_written < rhs.conversion.bytes_written;
    }
};

pub const Origin = enum { reference, planned };
pub const max_candidates = 16;
pub const OptimizationTarget = enum {
    /// Balance runtime work, memory traffic, and code size.
    balanced,
    /// Minimize peak memory usage, including scratch and persistent allocations.
    memory,
    /// Minimize estimated runtime work, including arithmetic, access, and transfer.
    fast,
    /// Minimize code size, including instruction bytes and conversion overhead.
    small,
};
pub const SelectionOptions = struct {
    target: OptimizationTarget = .balanced,
    /// Index into the retained frontier; overrides the optimization target.
    frontier_index: ?usize = null,
};

pub fn PlanCandidate(comptime capacity: Graph.Capacity) type {
    return struct {
        executable: ProgramFactory(capacity, Execution.Op),
        lifetimes: []const Lifetime = &.{},
        storage: Storage.Snapshot = .{ .tensor_regions = &.{}, .byte_count = 0, .alignment = 1 },
        outputs: Output.Snapshot = .{ .binding = .owned, .root_output_indices = &.{} },
        origin: Origin,
        fusion_regime: ?Analysis.FusionRegime = null,
        layout_regime: ?Analysis.LayoutRegime = null,
        remap_regime: ?Analysis.RemapRegime = null,
        schedule: Scheduling.Kind,
        cost: PlanCost,
    };
}

pub fn CandidateSet(comptime capacity: Graph.Capacity) type {
    return struct {
        const Self = @This();
        pub const Candidate = PlanCandidate(capacity);

        candidates: [max_candidates]?*const Candidate = @splat(null),
        count: usize = 0,

        /// Retain distinct executables, including dominated ones that users
        /// may force for measurement. Once full, preserve each target's best
        /// candidate and evict the weakest remaining balanced candidate.
        pub fn insert(set: *Self, proposed: Candidate) void {
            const retained = proposed;
            const candidate = &retained;
            for (set.candidates[0..set.count], 0..) |existing, index| {
                if (sameExecutable(&existing.?.executable, &candidate.executable)) {
                    if (candidate.cost.preferredTo(existing.?.cost) or
                        (costsEqual(candidate.cost, existing.?.cost) and tieBreak(candidate, existing.?)))
                    {
                        set.candidates[index] = candidate;
                    }
                    return;
                }
            }

            set.insertDistinct(proposed);
        }

        /// The completion cache has already proved this physical program is
        /// absent from every earlier candidate, including evicted entries.
        pub fn insertDistinct(set: *Self, proposed: Candidate) void {
            const retained = proposed;
            const candidate = &retained;

            if (set.count == max_candidates) {
                var pool: [max_candidates + 1]?*const Candidate = undefined;
                @memcpy(pool[0..max_candidates], &set.candidates);
                pool[max_candidates] = candidate;
                var protected: [max_candidates + 1]bool = @splat(false);
                inline for (std.meta.tags(OptimizationTarget)) |target| {
                    protected[bestOf(&pool, target)] = true;
                }
                const bounds = minima(&pool);
                var worst_index: ?usize = null;
                for (pool, 0..) |maybe_entry, candidate_index| {
                    if (protected[candidate_index]) continue;
                    if (worst_index == null or better(pool[worst_index.?].?, maybe_entry.?, .balanced, bounds)) {
                        worst_index = candidate_index;
                    }
                }
                if (worst_index.? != max_candidates) set.candidates[worst_index.?] = candidate;
                return;
            }
            set.candidates[set.count] = candidate;
            set.count += 1;
        }

        pub fn bestIndex(comptime set: Self, comptime target: OptimizationTarget) usize {
            if (set.count == 0) @compileError("executable search produced no candidates");
            return bestOf(set.candidates[0..set.count], target);
        }

        fn bestOf(comptime entries: []const ?*const Candidate, comptime target: OptimizationTarget) usize {
            const bounds = minima(entries);
            var best_index: usize = 0;
            for (1..entries.len) |index| {
                if (better(entries[index].?, entries[best_index].?, target, bounds)) best_index = index;
            }
            return best_index;
        }

        const Minima = struct { work: u128, peak: usize, code: usize };

        fn minima(comptime entries: []const ?*const Candidate) Minima {
            var result: Minima = .{
                .work = entries[0].?.cost.estimated_runtime_work,
                .peak = entries[0].?.cost.peak_memory_bytes,
                .code = entries[0].?.cost.code_size_units,
            };
            for (entries[1..]) |entry| {
                result.work = @min(result.work, entry.?.cost.estimated_runtime_work);
                result.peak = @min(result.peak, entry.?.cost.peak_memory_bytes);
                result.code = @min(result.code, entry.?.cost.code_size_units);
            }
            return result;
        }

        fn balancedScore(cost: PlanCost, bounds: Minima) f64 {
            return 3 * ratio(cost.estimated_runtime_work, bounds.work) +
                ratio(cost.peak_memory_bytes, bounds.peak) +
                ratio(cost.code_size_units, bounds.code);
        }

        fn ratio(value: anytype, baseline: @TypeOf(value)) f64 {
            return @as(f64, @floatFromInt(value)) /
                @as(f64, @floatFromInt(@max(baseline, 1)));
        }

        fn better(candidate: *const Candidate, current: *const Candidate, target: OptimizationTarget, bounds: Minima) bool {
            switch (target) {
                .balanced => {
                    const candidate_score = balancedScore(candidate.cost, bounds);
                    const current_score = balancedScore(current.cost, bounds);
                    if (candidate_score != current_score) return candidate_score < current_score;
                },
                .memory => {
                    if (candidate.cost.peak_memory_bytes != current.cost.peak_memory_bytes)
                        return candidate.cost.peak_memory_bytes < current.cost.peak_memory_bytes;
                    if (candidate.cost.scratch_memory_bytes != current.cost.scratch_memory_bytes)
                        return candidate.cost.scratch_memory_bytes < current.cost.scratch_memory_bytes;
                },
                .fast => {},
                .small => {
                    if (candidate.cost.code_size_units != current.cost.code_size_units)
                        return candidate.cost.code_size_units < current.cost.code_size_units;
                },
            }
            if (candidate.cost.preferredTo(current.cost)) return true;
            return costsEqual(candidate.cost, current.cost) and tieBreak(candidate, current);
        }

        fn costsEqual(lhs: PlanCost, rhs: PlanCost) bool {
            return !lhs.preferredTo(rhs) and !rhs.preferredTo(lhs);
        }

        pub fn sameExecutable(lhs: *const ProgramFactory(capacity, Execution.Op), rhs: *const ProgramFactory(capacity, Execution.Op)) bool {
            if (lhs.node_ct != rhs.node_ct or lhs.tensor_ct != rhs.tensor_ct or
                lhs.input_ref_ct != rhs.input_ref_ct or lhs.output_ref_ct != rhs.output_ref_ct or
                lhs.output_ct != rhs.output_ct or lhs.source_ct != rhs.source_ct) return false;
            for (lhs.nodes[0..lhs.node_ct], rhs.nodes[0..rhs.node_ct]) |left, right| {
                if (!equalStructure(left, right)) return false;
            }
            for (lhs.tensors[0..lhs.tensor_ct], rhs.tensors[0..rhs.tensor_ct]) |left, right| {
                if (!equalStructure(left, right)) return false;
            }
            for (lhs.sources[0..lhs.source_ct], rhs.sources[0..rhs.source_ct]) |left, right| {
                if (!equalStructure(left, right)) return false;
            }
            if (!std.mem.eql(?usize, lhs.input_refs[0..lhs.input_ref_ct], rhs.input_refs[0..rhs.input_ref_ct]) or
                !std.mem.eql(?usize, lhs.output_refs[0..lhs.output_ref_ct], rhs.output_refs[0..rhs.output_ref_ct]) or
                !std.mem.eql(?usize, lhs.outputs[0..lhs.output_ct], rhs.outputs[0..rhs.output_ct])) return false;
            return std.mem.eql(bool, lhs.materialized[0..lhs.tensor_ct], rhs.materialized[0..rhs.tensor_ct]);
        }

        fn equalStructure(lhs: anytype, rhs: @TypeOf(lhs)) bool {
            const T = @TypeOf(lhs);
            switch (@typeInfo(T)) {
                .@"struct" => |info| {
                    if (info.layout == .@"packed") return lhs == rhs;
                    inline for (info.field_names) |name| {
                        if (!equalStructure(@field(lhs, name), @field(rhs, name))) return false;
                    }
                    return true;
                },
                .@"union" => |info| {
                    const Tag = info.tag_type orelse return std.meta.eql(lhs, rhs);
                    const lhs_tag: Tag = lhs;
                    const rhs_tag: Tag = rhs;
                    if (lhs_tag != rhs_tag) return false;
                    return switch (lhs) {
                        inline else => |value, tag| equalStructure(value, @field(rhs, @tagName(tag))),
                    };
                },
                .array => {
                    for (lhs, rhs) |left, right| {
                        if (!equalStructure(left, right)) return false;
                    }
                    return true;
                },
                .pointer => |info| {
                    if (info.size != .slice) return lhs == rhs;
                    if (lhs.len != rhs.len) return false;
                    if (lhs.ptr == rhs.ptr) return true;
                    for (lhs, rhs) |left, right| {
                        if (!equalStructure(left, right)) return false;
                    }
                    return true;
                },
                .optional => {
                    const left = lhs orelse return rhs == null;
                    const right = rhs orelse return false;
                    return equalStructure(left, right);
                },
                else => return std.meta.eql(lhs, rhs),
            }
        }

        fn tieBreak(candidate: *const Candidate, current: *const Candidate) bool {
            if (@backingInt(candidate.schedule) != @backingInt(current.schedule)) {
                return @backingInt(candidate.schedule) < @backingInt(current.schedule);
            }
            if (layoutOrder(candidate.layout_regime) != layoutOrder(current.layout_regime)) {
                return layoutOrder(candidate.layout_regime) < layoutOrder(current.layout_regime);
            }
            if (fusionOrder(candidate.fusion_regime) != fusionOrder(current.fusion_regime)) {
                return fusionOrder(candidate.fusion_regime) < fusionOrder(current.fusion_regime);
            }
            if (remapOrder(candidate.remap_regime) != remapOrder(current.remap_regime)) {
                return remapOrder(candidate.remap_regime) < remapOrder(current.remap_regime);
            }
            return @backingInt(candidate.origin) < @backingInt(current.origin);
        }

        fn layoutOrder(value: ?Analysis.LayoutRegime) usize {
            return if (value) |present| switch (present) {
                .propagated => 1,
                .unpacked => 2,
                .mixed => 3,
                .canonical => 4,
            } else 0;
        }

        fn fusionOrder(value: ?Analysis.FusionRegime) usize {
            return if (value) |present| switch (present) {
                .discovered => 1,
                .independent => 2,
                .unfused => 3,
            } else 0;
        }

        fn remapOrder(value: ?Analysis.RemapRegime) usize {
            return if (value) |present| switch (present) {
                .composed => 1,
                .direct => 2,
            } else 0;
        }
    };
}

/// Build a bounded set of distinct executable programs and perform exact
/// lifetime and storage planning for each.
pub fn ExecutableSearch(comptime capacity: Graph.Capacity) type {
    return struct {
        const Program = ProgramFactory(capacity, Execution.Op);
        const SemanticFacts = Analysis.Facts(capacity);
        const FusionCandidates = Analysis.FusionCandidates(capacity.max_nodes);
        const LayoutCandidates = Analysis.LayoutCandidates(capacity);
        const RemapCandidates = Analysis.RemapCandidates(capacity.max_nodes);
        const CandidateType = PlanCandidate(capacity);
        const Result = SearchResult(capacity);
        const max_representation_candidates = 24;

        /// Geometry and execution work are unchanged by node scheduling.
        const InvariantCost = struct {
            arithmetic_work: u128 = 0,
            access_work: u128 = 0,
            register_pressure_work: u128 = 0,
            memory_traffic: MemoryTraffic = .{},
            code_size_units: usize = 0,
        };

        /// Only identical physical programs can share validation, lifetimes,
        /// storage, and cost. Search provenance remains specific to each attempt.
        fn completedMatch(comptime completed: []const ?*const CandidateType, comptime executable: *const Program) ?*const CandidateType {
            for (completed) |entry| {
                const candidate = entry.?;
                if (CandidateSet(capacity).sameExecutable(&candidate.executable, executable)) return candidate;
            }
            return null;
        }

        /// A schedule's node order completely determines reordering of the
        /// same base program, regardless of the policy that produced it.
        fn earlierSchedule(comptime schedules: anytype, comptime index: usize) ?usize {
            const current = schedules[index];
            for (0..index) |earlier| {
                const prior = schedules[earlier];
                if (current.node_count == prior.node_count and
                    std.mem.eql(usize, current.node_ids[0..current.node_count], prior.node_ids[0..prior.node_count]))
                {
                    return earlier;
                }
            }
            return null;
        }

        fn withProvenance(
            comptime completed: *const CandidateType,
            comptime origin: Origin,
            comptime fusion_regime: ?Analysis.FusionRegime,
            comptime layout_regime: ?Analysis.LayoutRegime,
            comptime remap_regime: ?Analysis.RemapRegime,
            comptime schedule: Scheduling.Kind,
        ) CandidateType {
            var candidate = completed.*;
            candidate.origin = origin;
            candidate.fusion_regime = fusion_regime;
            candidate.layout_regime = layout_regime;
            candidate.remap_regime = remap_regime;
            candidate.schedule = schedule;
            return candidate;
        }

        const Choice = union(enum) {
            layout: struct { source: *const Analysis.LayoutSelection(capacity), region: usize, destination: usize },
            reduction: struct { source: *const Analysis.FusionSelection(capacity.max_nodes), region: usize, destination: usize },
            map: struct { source: *const Analysis.FusionSelection(capacity.max_nodes), region: usize, destination: usize },
            remap: struct { source: *const Analysis.RemapSelection(capacity.max_nodes), region: usize, destination: usize },
            contraction: struct { node: usize, strategy: Contraction.Plan.Strategy },
        };

        const ChoiceNode = struct { value: Choice, previous: ?*const @This() };

        const Materialized = struct {
            fusion_regions: Analysis.FusionSelection(capacity.max_nodes) = .{},
            layout_regions: Analysis.LayoutSelection(capacity) = .{},
            remap_regions: Analysis.RemapSelection(capacity.max_nodes) = .{},
            contraction_strategies: [capacity.max_nodes]?Contraction.Plan.Strategy = @splat(null),
        };

        const Representation = struct {
            choices: ?*const ChoiceNode = null,
            fusion_region_count: usize = 0,
            fusion_map_count: usize = 0,
            layout_region_count: usize = 0,
            remap_region_count: usize = 0,
            claimed_nodes: Set(capacity.max_nodes) = .{},
            claimed_tensors: Set(capacity.max_tensors) = .{},
            claimed_contractions: Set(capacity.max_nodes) = .{},
            contraction_strategy_mask: u16 = 0,
            discovered_reduction: bool = false,
            fusion_hash: u64 = 0,
            layout_hash: u64 = 0,
            remap_hash: u64 = 0,
            contraction_hash: u64 = 0,
            selected_nodes: usize = 0,
            selected_tensors: usize = 0,
            selected_regions: usize = 0,
            selected_policies: usize = 0,
            local_cost: Analysis.LocalCost.Estimate = .{},

            fn fusionRegime(representation: *const @This()) Analysis.FusionRegime {
                if (representation.fusion_map_count != 0 or representation.discovered_reduction) return .discovered;
                return if (representation.fusion_region_count == 0) .unfused else .independent;
            }

            fn remapRegime(representation: *const @This()) Analysis.RemapRegime {
                return if (representation.remap_region_count != 0) .composed else .direct;
            }

            fn layoutRegime(representation: *const @This(), comptime candidates: LayoutCandidates, comptime selection: Analysis.LayoutSelection(capacity)) Analysis.LayoutRegime {
                if (representation.layout_region_count == 0) return .canonical;
                for (1..candidates.count) |index| {
                    const candidate = candidates.values[index].?;
                    var equal = true;
                    for (selection.results, candidate.regions.results) |lhs, rhs| {
                        if (!std.meta.eql(lhs, rhs)) {
                            equal = false;
                            break;
                        }
                    }
                    if (equal) return candidate.regime;
                }
                return .mixed;
            }
        };

        fn appendChoice(candidate: *Representation, choice: Choice) void {
            const link: ChoiceNode = .{ .value = choice, .previous = candidate.choices };
            candidate.choices = &link;
        }

        fn hashWord(seed: u64, value: usize) u64 {
            return (seed ^ @as(u64, @intCast(value))) *% 1099511628211;
        }

        fn assignmentHash(kind: u64, destination: usize, id: usize) u64 {
            return hashWord(hashWord(hashWord(14695981039346656037, kind), destination), id);
        }

        fn layoutResultHash(id: usize, result: Analysis.LayoutResult(capacity.max_rank)) u64 {
            var hash = assignmentHash(3, id, result.layout.offset);
            for (result.layout.strides) |stride| {
                hash = hashWord(hash, @bitCast(stride));
            }
            return hash;
        }

        pub fn materialize(representation: *const Representation) Materialized {
            var result: Materialized = .{};
            var cursor = representation.choices;
            while (cursor) |link| : (cursor = link.previous) {
                switch (link.value) {
                    .layout => |choice| {
                        const group = choice.source.groups[choice.region].?;
                        result.layout_regions.groups[choice.destination] = group;
                        var members = group.tensors.iterator();
                        while (members.next()) |tensor_id| {
                            result.layout_regions.results[tensor_id] = choice.source.results[tensor_id];
                            result.layout_regions.tensor_region[tensor_id] = choice.destination;
                        }
                    },
                    .reduction => |choice| {
                        const group = choice.source.reduction_storage[choice.region].?;
                        result.fusion_regions.reduction_storage[choice.destination] = group;
                        var members = group.members.iterator();
                        while (members.next()) |node_id| result.fusion_regions.node_region[node_id] = .{ .reduction = choice.destination };
                    },
                    .map => |choice| {
                        const group = choice.source.map_storage[choice.region].?;
                        result.fusion_regions.map_storage[choice.destination] = group;
                        var members = group.nodes.iterator();
                        while (members.next()) |node_id| result.fusion_regions.node_region[node_id] = .{ .map = choice.destination };
                    },
                    .remap => |choice| {
                        const group = choice.source.groups[choice.region].?;
                        result.remap_regions.groups[choice.destination] = group;
                        var members = group.nodes.iterator();
                        while (members.next()) |node_id| result.remap_regions.node_region[node_id] = choice.destination;
                    },
                    .contraction => |choice| result.contraction_strategies[choice.node] = choice.strategy,
                }
            }
            result.fusion_regions.region_count = representation.fusion_region_count;
            result.fusion_regions.map_count = representation.fusion_map_count;
            result.layout_regions.region_count = representation.layout_region_count;
            result.remap_regions.region_count = representation.remap_region_count;
            return result;
        }

        const RepresentationSet = struct {
            values: [max_representation_candidates]?*const Representation = @splat(null),
            count: usize = 0,
            protected_count: usize = 1,
            attempts: usize = 0,
            attempt_limit: usize = 1024,

            fn tryBranch(set: *@This()) bool {
                if (set.attempts >= set.attempt_limit) return false;
                set.attempts += 1;
                return true;
            }

            fn init() @This() {
                var result: @This() = .{};
                const baseline: Representation = .{};
                result.values[0] = &baseline;
                result.count = 1;
                return result;
            }

            fn generationOrder(set: *const @This()) [max_representation_candidates]usize {
                var order: [max_representation_candidates]usize = @splat(0);
                const anchored = set.protected_count > 1;
                order[0] = if (anchored) 1 else 0;
                var count: usize = 1;
                for ((if (anchored) @as(usize, 2) else @as(usize, 1))..set.count) |index| {
                    var destination = count;
                    while (destination > 1 and locallyBetter(set.values[index].?, set.values[order[destination - 1]].?)) : (destination -= 1) {
                        order[destination] = order[destination - 1];
                    }
                    order[destination] = index;
                    count += 1;
                }
                if (anchored) order[count] = 0;
                return order;
            }

            fn insert(set: *@This(), comptime graph: anytype, proposed: *const Representation) void {
                var candidate = proposed.*;
                for (set.values[0..set.count]) |existing| {
                    if (sameRepresentation(existing.?, &candidate)) return;
                }
                // Reject duplicates before rebuilding layouts and estimating cost.
                _ = graph;
                candidate.local_cost = Analysis.LocalCost.finish(candidate.local_cost);
                const retained = candidate;
                if (set.count < max_representation_candidates) {
                    set.values[set.count] = &retained;
                    set.count += 1;
                    return;
                }

                // Keep the baseline and the broad anchor. Compare partial
                // states within a policy class first, so a scalar contraction
                // or an unfused layout is not displaced solely by coverage.
                const candidate_class = policyClass(&candidate);
                for (set.values[set.protected_count..set.count], set.protected_count..) |value, index| {
                    if (policyClass(value.?) != candidate_class or !sameBoundary(value.?, &candidate)) continue;
                    if (locallyBetter(&candidate, value.?)) set.values[index] = &retained;
                    return;
                }
                var worst_index: ?usize = null;
                for (set.protected_count..set.count) |index| {
                    if (policyClass(set.values[index].?) != candidate_class) continue;
                    if (worst_index == null or locallyBetter(set.values[worst_index.?].?, set.values[index].?)) {
                        worst_index = index;
                    }
                }
                if (worst_index == null) {
                    for (set.protected_count..set.count) |index| {
                        var peers: usize = 0;
                        for (set.values[set.protected_count..set.count]) |value| {
                            if (policyClass(value.?) == policyClass(set.values[index].?)) peers += 1;
                        }
                        if (peers < 2) continue;
                        if (worst_index == null or locallyBetter(set.values[worst_index.?].?, set.values[index].?)) {
                            worst_index = index;
                        }
                    }
                }
                if (worst_index) |index| {
                    if (policyClass(set.values[index].?) != candidate_class or locallyBetter(&candidate, set.values[index].?)) {
                        set.values[index] = &retained;
                    }
                }
            }
        };

        pub fn search(
            comptime SourcePlan: type,
            comptime SemanticValidated: type,
            comptime semantic_analysis: SemanticFacts,
            comptime fusion_candidates: FusionCandidates,
            comptime layout_candidates: LayoutCandidates,
            comptime remap_candidates: RemapCandidates,
            comptime contraction_candidates: Analysis.ContractionCandidates(capacity),
            comptime output_binding: Output.Binding,
            comptime diagnostics: Diagnostics.Options,
            comptime options: Options,
        ) Result {
            if (options.max_executables == 0) @compileError("search.max_executables must be at least one");
            const Trace = Diagnostics.Trace(diagnostics);
            const masked_fusion_required = comptime requiresMaskedFusion(SemanticValidated.graph, semantic_analysis);
            Trace.begin(.search_composition);
            const representations = if (options.max_executables == 1 and !masked_fusion_required)
                RepresentationSet.init()
            else
                composeRepresentationsWithOptions(SemanticValidated.graph, fusion_candidates, layout_candidates, remap_candidates, contraction_candidates, options);
            Trace.end(.search_composition, .{ .representations = representations.count, .attempts = representations.attempts, .limit_reached = representations.attempts >= options.max_composition_attempts, .state_bytes = @sizeOf(Representation), .set_bytes = @sizeOf(RepresentationSet) });
            var result: Result = undefined;
            result.frontier = .{};
            result.generated_count = 0;
            result.composition_attempts = representations.attempts;
            result.composition_limit_reached = representations.attempts >= options.max_composition_attempts;
            result.representation_candidate_count = representations.count;
            result.fusion_candidate_count = fusion_candidates.count;
            result.layout_candidate_count = layout_candidates.count;
            result.remap_candidate_count = remap_candidates.count;
            result.contraction_candidate_count = contraction_candidates.count;
            result.generated_contraction_strategies = @splat(false);
            var completed: [options.max_executables]?*const CandidateType = @splat(null);
            var completed_count: usize = 0;

            Trace.begin(.search_reference);
            if (!masked_fusion_required) {
                Trace.begin(.reference_scheduling);
                const reference_schedules = Scheduling.Scheduling(capacity).enumerateWithDependenciesLimited(
                    SemanticValidated.graph,
                    semantic_analysis.dependencies,
                    @min(3, @max(1, options.max_executables - 1)),
                );
                Trace.end(.reference_scheduling, .{ .schedules = reference_schedules.len });
                Trace.begin(.reference_construction);
                const reference_program = Scheduling.Reference(capacity).plan(SemanticValidated.graph, reference_schedules[0]);
                Trace.end(.reference_construction, .{ .nodes = reference_program.node_ct, .program_bytes = @sizeOf(@TypeOf(reference_program)) });
                Trace.begin(.candidate_validation);
                _ = validation.FinalValidation(capacity).validate(reference_program);
                Trace.end(.candidate_validation, .{ .origin = Origin.reference, .nodes = reference_program.node_ct });
                Trace.begin(.candidate_outputs);
                const ReferenceOutputs = Output.Plan(reference_program, output_binding);
                Trace.end(.candidate_outputs, .{ .origin = Origin.reference, .plan_type_bytes = @sizeOf(ReferenceOutputs) });
                const reference_persistent_bytes = persistentBytes(reference_program, SourcePlan, ReferenceOutputs);
                Trace.begin(.reference_cost);
                const reference_invariant = estimateInvariant(reference_program);
                Trace.end(.reference_cost, .{ .arithmetic = reference_invariant.arithmetic_work, .access = reference_invariant.access_work, .register_pressure = reference_invariant.register_pressure_work });
                var reference_candidates: [reference_schedules.len]?*const CandidateType = @splat(null);
                inline for (reference_schedules, 0..) |schedule, schedule_index| {
                    // Reserve a slot for the greedy optimized anchor when capped.
                    if (result.generated_count >= @max(1, options.max_executables - 1)) break;
                    const completed_before = completed_count;
                    const candidate = if (earlierSchedule(reference_schedules, schedule_index)) |earlier|
                        withProvenance(reference_candidates[earlier].?, .reference, null, null, null, schedule.kind)
                    else blk: {
                        const executable = if (schedule_index == 0) reference_program else built: {
                            Trace.begin(.reference_construction);
                            const value = Scheduling.Reference(capacity).plan(SemanticValidated.graph, schedule);
                            Trace.end(.reference_construction, .{ .nodes = value.node_ct, .program_bytes = @sizeOf(@TypeOf(value)) });
                            break :built value;
                        };
                        if (completedMatch(completed[0..completed_count], &executable)) |match| {
                            break :blk withProvenance(match, .reference, null, null, null, schedule.kind);
                        }
                        const fresh = complete(SourcePlan, ReferenceOutputs, executable, reference_invariant, reference_persistent_bytes, .reference, null, null, null, schedule.kind, diagnostics);
                        const retained = fresh;
                        completed[completed_count] = &retained;
                        completed_count += 1;
                        break :blk fresh;
                    };
                    const retained = candidate;
                    reference_candidates[schedule_index] = &retained;
                    if (schedule_index == 0) result.reference = candidate;
                    if (completed_count != completed_before)
                        result.frontier.insertDistinct(candidate)
                    else
                        result.frontier.insert(candidate);
                    result.generated_count += 1;
                }
            }

            Trace.end(.search_reference, .{ .generated = result.generated_count, .masked_fusion_required = masked_fusion_required, .frontier_bytes = @sizeOf(@TypeOf(result.frontier)) });

            const generation_order = representations.generationOrder();
            inline for (generation_order[0..representations.count]) |representation_index| {
                if (result.generated_count >= options.max_executables) break;
                // The compatible anchor goes first, then locally ranked alternatives.
                const representation = representations.values[representation_index].?;
                const selections = materialize(representation);
                if (masked_fusion_required and !respectsMaskedFusion(SemanticValidated.graph, semantic_analysis, selections.fusion_regions)) continue;
                const fusion_regime = representation.fusionRegime();
                const layout_regime = representation.layoutRegime(layout_candidates, selections.layout_regions);
                const remap_regime = representation.remapRegime();
                Trace.begin(.search_layout);
                const layout_graph = if (selections.layout_regions.region_count == 0)
                    SemanticValidated.graph
                else
                    Analysis.LayoutAnalysis(capacity).applySelection(SemanticValidated.graph, selections.layout_regions);
                Trace.end(.search_layout, .{ .representation = representation_index, .nodes = layout_graph.node_ct });
                Trace.begin(.search_validation);
                const LayoutValidated = if (selections.layout_regions.region_count == 0)
                    SemanticValidated
                else
                    validation.Validation(capacity).validate(layout_graph);
                Trace.end(.search_validation, .{ .representation = representation_index, .nodes = LayoutValidated.graph.node_ct });
                Trace.begin(.search_lowering);
                const base_executable = Planning.Lowering(capacity).lower(
                    LayoutValidated.graph,
                    &semantic_analysis,
                    selections.fusion_regions,
                    selections.remap_regions,
                    selections.contraction_strategies,
                );
                Trace.end(.search_lowering, .{ .representation = representation_index, .nodes = base_executable.node_ct });
                Trace.begin(.candidate_validation);
                _ = validation.FinalValidation(capacity).validate(base_executable);
                Trace.end(.candidate_validation, .{ .origin = Origin.planned, .representation = representation_index, .nodes = base_executable.node_ct });
                Trace.begin(.candidate_outputs);
                const RepresentationOutputs = Output.Plan(base_executable, output_binding);
                Trace.end(.candidate_outputs, .{ .origin = Origin.planned, .representation = representation_index, .plan_type_bytes = @sizeOf(RepresentationOutputs) });
                const representation_persistent_bytes = persistentBytes(base_executable, SourcePlan, RepresentationOutputs);
                Trace.begin(.representation_cost);
                const invariant_cost = estimateInvariant(base_executable);
                Trace.end(.representation_cost, .{ .representation = representation_index, .arithmetic = invariant_cost.arithmetic_work, .access = invariant_cost.access_work, .register_pressure = invariant_cost.register_pressure_work });
                for (base_executable.nodes[0..base_executable.node_ct]) |maybe_node| {
                    const node = maybe_node.?;
                    const compute = switch (node.op) {
                        .compute => |value| value,
                        .view => continue,
                    };
                    const kernel = switch (compute) {
                        .kernel => |value| value,
                        .direct => continue,
                    };
                    switch (kernel) {
                        .contraction => |plan| result.generated_contraction_strategies[@backingInt(plan.strategy)] = true,
                        else => {},
                    }
                }
                Trace.begin(.search_scheduling);
                const schedules = Scheduling.ExecutableScheduling(capacity).enumerateLimited(base_executable, @min(3, options.max_executables - result.generated_count));
                Trace.end(.search_scheduling, .{ .representation = representation_index, .schedules = schedules.len });
                var scheduled_candidates: [schedules.len]?*const CandidateType = @splat(null);
                inline for (schedules, 0..) |schedule, schedule_index| {
                    if (result.generated_count >= options.max_executables) break;
                    const completed_before = completed_count;
                    const candidate = if (earlierSchedule(schedules, schedule_index)) |earlier|
                        withProvenance(
                            scheduled_candidates[earlier].?,
                            .planned,
                            fusion_regime,
                            layout_regime,
                            remap_regime,
                            schedule.kind,
                        )
                    else blk: {
                        const executable = Scheduling.ExecutableScheduling(capacity).apply(base_executable, schedule);
                        if (completedMatch(completed[0..completed_count], &executable)) |match| {
                            break :blk withProvenance(
                                match,
                                .planned,
                                fusion_regime,
                                layout_regime,
                                remap_regime,
                                schedule.kind,
                            );
                        }
                        const fresh = complete(
                            SourcePlan,
                            RepresentationOutputs,
                            executable,
                            invariant_cost,
                            representation_persistent_bytes,
                            .planned,
                            fusion_regime,
                            layout_regime,
                            remap_regime,
                            schedule.kind,
                            diagnostics,
                        );
                        const retained = fresh;
                        completed[completed_count] = &retained;
                        completed_count += 1;
                        break :blk fresh;
                    };
                    const retained = candidate;
                    scheduled_candidates[schedule_index] = &retained;
                    if (result.generated_count == 0) result.reference = candidate;
                    if (completed_count != completed_before)
                        result.frontier.insertDistinct(candidate)
                    else
                        result.frontier.insert(candidate);
                    result.generated_count += 1;
                }
            }

            result.executable_limit_reached = result.generated_count >= options.max_executables;
            return result;
        }

        fn maskedWhereProducer(comptime graph: anytype, comptime analysis: SemanticFacts, comptime reduction_node_id: usize) ?usize {
            const reduction_node = graph.nodes[reduction_node_id].?;
            const reduction_compute = switch (reduction_node.op) {
                .compute => |compute| compute,
                .view => return null,
            };
            if (@import("../operations/reduction.zig").fromCompute(reduction_compute) == null) return null;
            const input_id = graph.input_refs[reduction_node.input_start].?;
            if (analysis.use_counts[input_id] != 1 or analysis.is_output[input_id]) return null;
            const producer_id = switch (graph.tensors[input_id].?.origin) {
                .node => |id| id,
                else => return null,
            };
            const producer = graph.nodes[producer_id].?;
            if (producer.op != .compute or producer.op.compute != .where) return null;
            for (1..3) |branch| {
                const branch_id = graph.input_refs[producer.input_start + branch].?;
                switch (graph.tensors[branch_id].?.origin) {
                    .literal => |literal| if (literal.bits == 0) return producer_id,
                    else => {},
                }
            }
            return null;
        }

        fn requiresMaskedFusion(comptime graph: anytype, comptime analysis: SemanticFacts) bool {
            for (0..graph.node_ct) |node_id| {
                if (maskedWhereProducer(graph, analysis, node_id) != null) return true;
            }
            return false;
        }

        fn respectsMaskedFusion(comptime graph: anytype, comptime analysis: SemanticFacts, comptime selection: Analysis.FusionSelection(capacity.max_nodes)) bool {
            for (0..graph.node_ct) |node_id| {
                const producer_id = maskedWhereProducer(graph, analysis, node_id) orelse continue;
                const reduction_region = selection.node_region[node_id] orelse return false;
                const where_region = selection.node_region[producer_id] orelse return false;
                if (!std.meta.eql(reduction_region, where_region)) return false;
            }
            return true;
        }

        pub fn composeRepresentations(
            comptime semantic_graph: Graph.Graph(capacity, @import("../operations/semantic.zig").Op),
            comptime fusion_candidates: FusionCandidates,
            comptime layout_candidates: LayoutCandidates,
            comptime remap_candidates: RemapCandidates,
            comptime contraction_candidates: Analysis.ContractionCandidates(capacity),
        ) RepresentationSet {
            return composeRepresentationsWithOptions(semantic_graph, fusion_candidates, layout_candidates, remap_candidates, contraction_candidates, .{});
        }

        pub fn composeRepresentationsWithOptions(
            comptime semantic_graph: Graph.Graph(capacity, @import("../operations/semantic.zig").Op),
            comptime fusion_candidates: FusionCandidates,
            comptime layout_candidates: LayoutCandidates,
            comptime remap_candidates: RemapCandidates,
            comptime contraction_candidates: Analysis.ContractionCandidates(capacity),
            comptime options: Options,
        ) RepresentationSet {
            var representations = RepresentationSet.init();
            representations.attempt_limit = options.max_composition_attempts;

            // Preserve one maximally compatible anchor before bounded local
            // branching. It represents the coherent set discovered by the
            // analyses and prevents a collection of small partial choices
            // from displacing a useful whole-program composition.
            var anchor: Representation = .{};
            for (1..layout_candidates.count) |candidate_index| {
                const selection = &layout_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    _ = claimLayoutRegion(&anchor, selection, region_id);
                }
            }
            for (1..fusion_candidates.count) |candidate_index| {
                const selection = &fusion_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    if (hasReductionRegion(selection, region_id)) {
                        _ = claimFusionRegion(&anchor, selection, .{ .reduction = region_id });
                    }
                }
                for (0..selection.map_count) |map_id| {
                    _ = claimFusionRegion(&anchor, selection, .{ .map = map_id });
                }
            }
            for (1..remap_candidates.count) |candidate_index| {
                const selection = &remap_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    _ = claimRemapRegion(&anchor, selection, region_id);
                }
            }
            if (anchor.selected_regions != 0) {
                representations.insert(semantic_graph, &anchor);
                representations.protected_count = representations.count;
            }

            for (1..layout_candidates.count) |candidate_index| {
                const selection = &layout_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    if (representations.attempts >= representations.attempt_limit) return representations;
                    branchLayout(&representations, semantic_graph, selection, region_id);
                    if (representations.attempts >= representations.attempt_limit) return representations;
                }
            }

            for (0..contraction_candidates.count) |candidate_index| {
                if (representations.attempts >= representations.attempt_limit) return representations;
                branchContraction(&representations, semantic_graph, contraction_candidates.values[candidate_index].?);
                if (representations.attempts >= representations.attempt_limit) return representations;
            }

            for (1..fusion_candidates.count) |candidate_index| {
                const selection = &fusion_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    if (!hasReductionRegion(selection, region_id)) continue;
                    if (representations.attempts >= representations.attempt_limit) return representations;
                    branchReduction(&representations, semantic_graph, selection, region_id);
                    if (representations.attempts >= representations.attempt_limit) return representations;
                }
                for (0..selection.map_count) |map_id| {
                    if (representations.attempts >= representations.attempt_limit) return representations;
                    branchMap(&representations, semantic_graph, selection, map_id);
                    if (representations.attempts >= representations.attempt_limit) return representations;
                }
            }

            for (1..remap_candidates.count) |candidate_index| {
                const selection = &remap_candidates.values[candidate_index].?.regions;
                for (0..selection.region_count) |region_id| {
                    if (representations.attempts >= representations.attempt_limit) return representations;
                    branchRemap(&representations, semantic_graph, selection, region_id);
                    if (representations.attempts >= representations.attempt_limit) return representations;
                }
            }
            return representations;
        }

        fn branchContraction(
            representations: *RepresentationSet,
            comptime semantic_graph: Graph.Graph(capacity, @import("../operations/semantic.zig").Op),
            policy: Analysis.ContractionPolicy,
        ) void {
            const existing = representations.*;
            for (existing.values[0..existing.count]) |value| {
                if (!representations.tryBranch()) return;
                const existing_candidate = value.?;
                if (existing_candidate.claimed_contractions.isSet(policy.node)) continue;
                const node = semantic_graph.nodes[policy.node].?;
                const lhs = selectedTensor(semantic_graph, existing_candidate, semantic_graph.input_refs[node.input_start].?);
                const rhs = selectedTensor(semantic_graph, existing_candidate, semantic_graph.input_refs[node.input_start + 1].?);
                const output = selectedTensor(semantic_graph, existing_candidate, node.result);
                if (!Contraction.supportsStrategy(lhs, rhs, output, policy.strategy)) continue;
                if (Contraction.selectStrategy(capacity, lhs, rhs, output) == policy.strategy) continue;
                var candidate = existing_candidate.*;
                appendChoice(&candidate, .{ .contraction = .{ .node = policy.node, .strategy = policy.strategy } });
                candidate.claimed_contractions.set(policy.node);
                candidate.contraction_strategy_mask |= @as(u16, 1) << @as(u4, @intCast(@as(usize, 4) + @backingInt(policy.strategy)));
                candidate.contraction_hash ^= assignmentHash(5, policy.node, @backingInt(policy.strategy));
                candidate.selected_policies += 1;
                const estimateWork = @import("analysis/contraction.zig").estimateWork;
                const default_strategy = Contraction.selectStrategy(capacity, lhs, rhs, output);
                candidate.local_cost.contraction_work_delta += @as(i128, @intCast(estimateWork(lhs, rhs, policy.strategy))) -
                    @as(i128, @intCast(estimateWork(lhs, rhs, default_strategy)));
                representations.insert(semantic_graph, &candidate);
            }
        }

        /// Resolve only the descriptor needed for admission; do not materialize a graph.
        fn selectedTensor(comptime graph: anytype, representation: *const Representation, tensor_id: usize) @TypeOf(graph.tensors[0].?) {
            var info = graph.tensors[tensor_id].?;
            var cursor = representation.choices;
            while (cursor) |link| : (cursor = link.previous) {
                switch (link.value) {
                    .layout => |choice| {
                        const group = choice.source.groups[choice.region].?;
                        if (group.tensors.isSet(tensor_id)) {
                            info.layout = choice.source.results[tensor_id].?.layout;
                            break;
                        }
                    },
                    else => {},
                }
            }
            return info;
        }

        fn branchLayout(
            representations: *RepresentationSet,
            comptime semantic_graph: anytype,
            source: *const Analysis.LayoutSelection(capacity),
            source_region: usize,
        ) void {
            const existing = representations.*;
            var index: usize = 0;
            while (index < existing.count) : (index += 1) {
                if (!representations.tryBranch()) return;
                const group = source.groups[source_region] orelse continue;
                if (existing.values[index].?.claimed_tensors.intersects(&group.tensors)) continue;
                var candidate = existing.values[index].?.*;
                if (!claimLayoutRegion(&candidate, source, source_region)) continue;
                representations.insert(semantic_graph, &candidate);
            }
        }

        fn branchReduction(
            representations: *RepresentationSet,
            comptime semantic_graph: anytype,
            source: *const Analysis.FusionSelection(capacity.max_nodes),
            source_region: usize,
        ) void {
            const existing = representations.*;
            var index: usize = 0;
            while (index < existing.count) : (index += 1) {
                if (!representations.tryBranch()) return;
                const mask = fusionMembers(source, .{ .reduction = source_region }) orelse continue;
                if (existing.values[index].?.claimed_nodes.intersects(&mask)) continue;
                var candidate = existing.values[index].?.*;
                if (!claimFusionRegion(&candidate, source, .{ .reduction = source_region })) continue;
                representations.insert(semantic_graph, &candidate);
            }
        }

        fn branchMap(
            representations: *RepresentationSet,
            comptime semantic_graph: anytype,
            source: *const Analysis.FusionSelection(capacity.max_nodes),
            source_region: usize,
        ) void {
            const existing = representations.*;
            var index: usize = 0;
            while (index < existing.count) : (index += 1) {
                if (!representations.tryBranch()) return;
                const mask = fusionMembers(source, .{ .map = source_region }) orelse continue;
                if (existing.values[index].?.claimed_nodes.intersects(&mask)) continue;
                var candidate = existing.values[index].?.*;
                if (!claimFusionRegion(&candidate, source, .{ .map = source_region })) continue;
                representations.insert(semantic_graph, &candidate);
            }
        }

        fn branchRemap(
            representations: *RepresentationSet,
            comptime semantic_graph: anytype,
            source: *const Analysis.RemapSelection(capacity.max_nodes),
            source_region: usize,
        ) void {
            const existing = representations.*;
            var index: usize = 0;
            while (index < existing.count) : (index += 1) {
                if (!representations.tryBranch()) return;
                const group = source.groups[source_region] orelse continue;
                if (existing.values[index].?.claimed_nodes.intersects(&group.nodes)) continue;
                var candidate = existing.values[index].?.*;
                if (!claimRemapRegion(&candidate, source, source_region)) continue;
                representations.insert(semantic_graph, &candidate);
            }
        }

        fn claimFusionRegion(
            candidate: *Representation,
            source: *const Analysis.FusionSelection(capacity.max_nodes),
            source_region: Analysis.FusionRegionRef,
        ) bool {
            const nodes = fusionMembers(source, source_region) orelse return false;
            var first = nodes.iterator();
            if (first.next() == null or candidate.claimed_nodes.intersects(&nodes)) return false;

            switch (source_region) {
                .reduction => |region_id| {
                    const group = source.reduction_storage[region_id] orelse return false;
                    if (!nodes.isSet(group.emit_node)) return false;
                    for (group.reduction_nodes[0..group.reduction_count]) |maybe_node_id| {
                        if (!nodes.isSet(maybe_node_id orelse return false)) return false;
                    }
                    if (!nodes.containsAll(&group.nodes)) return false;
                    const destination = candidate.fusion_region_count;
                    appendChoice(candidate, .{ .reduction = .{ .source = source, .region = region_id, .destination = destination } });
                    candidate.fusion_region_count += 1;
                    var folded = group.nodes.iterator();
                    if (group.reduction_count > 1 or folded.next() != null) candidate.discovered_reduction = true;
                },
                .map => |region_id| {
                    const group = source.map_storage[region_id] orelse return false;
                    if (!nodes.isSet(group.root_node)) return false;
                    if (!nodes.eql(&group.nodes)) return false;
                    const destination = candidate.fusion_map_count;
                    appendChoice(candidate, .{ .map = .{ .source = source, .region = region_id, .destination = destination } });
                    candidate.fusion_map_count += 1;
                },
            }
            var members = nodes.iterator();
            while (members.next()) |node_id| {
                candidate.claimed_nodes.set(node_id);
                candidate.selected_nodes += 1;
                candidate.fusion_hash ^= switch (source_region) {
                    .reduction => assignmentHash(1, candidate.fusion_region_count - 1, node_id),
                    .map => assignmentHash(2, candidate.fusion_map_count - 1, node_id),
                };
            }
            candidate.local_cost.traffic_saved_bytes += switch (source_region) {
                .map => |id| source.map_storage[id].?.traffic_saved_bytes,
                .reduction => |id| source.reduction_storage[id].?.traffic_saved_bytes,
            };
            candidate.selected_regions += 1;
            return true;
        }

        fn claimLayoutRegion(
            candidate: *Representation,
            source: *const Analysis.LayoutSelection(capacity),
            source_region: usize,
        ) bool {
            const group = source.groups[source_region] orelse return false;
            if (group.tensor_count == 0 or !group.tensors.isSet(group.anchor_tensor)) return false;
            const destination = candidate.layout_region_count;
            if (candidate.claimed_tensors.intersects(&group.tensors)) return false;
            var checks = group.tensors.iterator();
            while (checks.next()) |tensor_id| {
                const result = source.results[tensor_id] orelse return false;
                if (result.tensor != tensor_id) return false;
            }

            appendChoice(candidate, .{ .layout = .{ .source = source, .region = source_region, .destination = destination } });
            var members = group.tensors.iterator();
            while (members.next()) |tensor_id| {
                candidate.layout_hash ^= layoutResultHash(tensor_id, source.results[tensor_id].?);
                candidate.selected_tensors += 1;
            }
            candidate.claimed_tensors.include(&group.tensors);
            candidate.layout_region_count += 1;
            candidate.selected_regions += 1;
            return true;
        }

        fn claimRemapRegion(
            candidate: *Representation,
            source: *const Analysis.RemapSelection(capacity.max_nodes),
            source_region: usize,
        ) bool {
            const group = source.groups[source_region] orelse return false;
            const nodes = group.nodes;
            var first = nodes.iterator();
            if (first.next() == null or candidate.claimed_nodes.intersects(&nodes)) return false;
            if (!nodes.isSet(group.root_node)) return false;
            if (!nodes.eql(&group.nodes)) return false;
            const destination = candidate.remap_region_count;
            appendChoice(candidate, .{ .remap = .{ .source = source, .region = source_region, .destination = destination } });
            var members = nodes.iterator();
            while (members.next()) |node_id| {
                candidate.claimed_nodes.set(node_id);
                candidate.selected_nodes += 1;
                candidate.remap_hash ^= assignmentHash(4, destination, node_id);
            }
            candidate.local_cost.traffic_saved_bytes += group.traffic_saved_bytes;
            candidate.remap_region_count += 1;
            candidate.selected_regions += 1;
            return true;
        }

        fn fusionMembers(selection: *const Analysis.FusionSelection(capacity.max_nodes), region: Analysis.FusionRegionRef) ?Set(capacity.max_nodes) {
            return switch (region) {
                .map => |id| (selection.map_storage[id] orelse return null).nodes,
                .reduction => |id| (selection.reduction_storage[id] orelse return null).members,
            };
        }

        fn hasReductionRegion(selection: *const Analysis.FusionSelection(capacity.max_nodes), region_id: usize) bool {
            const group = selection.reduction_storage[region_id] orelse return false;
            var members = group.members.iterator();
            return members.next() != null;
        }

        fn sameChoices(lhs: ?*const ChoiceNode, rhs: ?*const ChoiceNode) bool {
            var left = lhs;
            var right = rhs;
            while (left != null and right != null) {
                if (left == right) return true;
                if (!std.meta.eql(left.?.value, right.?.value)) return false;
                left = left.?.previous;
                right = right.?.previous;
            }
            return left == null and right == null;
        }

        fn sameRepresentation(lhs: *const Representation, rhs: *const Representation) bool {
            if (lhs.selected_nodes != rhs.selected_nodes or
                lhs.selected_tensors != rhs.selected_tensors or
                lhs.selected_policies != rhs.selected_policies or
                lhs.fusion_region_count != rhs.fusion_region_count or
                lhs.fusion_map_count != rhs.fusion_map_count or
                lhs.remap_region_count != rhs.remap_region_count or
                lhs.fusion_hash != rhs.fusion_hash or
                lhs.layout_hash != rhs.layout_hash or
                lhs.remap_hash != rhs.remap_hash or
                lhs.contraction_hash != rhs.contraction_hash) return false;
            if (sameChoices(lhs.choices, rhs.choices)) return true;
            const left = materialize(lhs);
            const right = materialize(rhs);
            for (left.fusion_regions.node_region, right.fusion_regions.node_region) |a, b| {
                if (!std.meta.eql(a, b)) return false;
            }
            for (left.layout_regions.results, right.layout_regions.results) |a, b| {
                if (!std.meta.eql(a, b)) return false;
            }
            for (left.remap_regions.node_region, right.remap_regions.node_region) |a, b| {
                if (a != b) return false;
            }
            return std.mem.eql(?Contraction.Plan.Strategy, &left.contraction_strategies, &right.contraction_strategies);
        }

        fn policyClass(candidate: *const Representation) u16 {
            var result: u16 = 0;
            if (candidate.layout_region_count != 0) result |= 1;
            if (candidate.fusion_region_count != 0) result |= 2;
            if (candidate.fusion_map_count != 0) result |= 4;
            if (candidate.remap_region_count != 0) result |= 8;
            return result | candidate.contraction_strategy_mask;
        }

        fn sameBoundary(lhs: *const Representation, rhs: *const Representation) bool {
            if (!lhs.claimed_nodes.eql(&rhs.claimed_nodes)) return false;
            if (lhs.layout_hash != rhs.layout_hash or lhs.contraction_hash != rhs.contraction_hash) return false;
            if (lhs.choices == rhs.choices) return true;
            const left = materialize(lhs);
            const right = materialize(rhs);
            for (left.layout_regions.results, right.layout_regions.results) |a, b| {
                if (!std.meta.eql(a, b)) return false;
            }
            return std.mem.eql(?Contraction.Plan.Strategy, &left.contraction_strategies, &right.contraction_strategies);
        }

        fn locallyBetter(lhs: *const Representation, rhs: *const Representation) bool {
            if (lhs.local_cost.estimated_runtime_delta != rhs.local_cost.estimated_runtime_delta) {
                return lhs.local_cost.estimated_runtime_delta < rhs.local_cost.estimated_runtime_delta;
            }
            if (lhs.local_cost.traffic_saved_bytes != rhs.local_cost.traffic_saved_bytes) {
                return lhs.local_cost.traffic_saved_bytes > rhs.local_cost.traffic_saved_bytes;
            }
            if (lhs.local_cost.contraction_work_delta != rhs.local_cost.contraction_work_delta) {
                return lhs.local_cost.contraction_work_delta < rhs.local_cost.contraction_work_delta;
            }
            if (lhs.selected_nodes != rhs.selected_nodes) return lhs.selected_nodes > rhs.selected_nodes;
            if (lhs.selected_tensors != rhs.selected_tensors) return lhs.selected_tensors > rhs.selected_tensors;
            if (lhs.selected_policies != rhs.selected_policies) return lhs.selected_policies > rhs.selected_policies;
            return lhs.selected_regions < rhs.selected_regions;
        }

        fn complete(
            comptime SourcePlan: type,
            comptime OutputPlan: type,
            comptime executable: Program,
            comptime invariant: InvariantCost,
            comptime persistent_memory_bytes: usize,
            comptime origin: Origin,
            comptime fusion_regime: ?Analysis.FusionRegime,
            comptime layout_regime: ?Analysis.LayoutRegime,
            comptime remap_regime: ?Analysis.RemapRegime,
            comptime schedule: Scheduling.Kind,
            comptime diagnostics: Diagnostics.Options,
        ) CandidateType {
            const Trace = Diagnostics.Trace(diagnostics);
            Trace.begin(.candidate_lifetimes);
            const lifetimes = LifetimeAnalysis().analyze(executable);
            Trace.end(.candidate_lifetimes, .{ .tensors = lifetimes.tensor_lifetimes.len });
            Trace.begin(.candidate_storage);
            const MemoryPlan = Storage.MemoryPlan(capacity, executable, lifetimes, SourcePlan, OutputPlan);
            Trace.end(.candidate_storage, .{ .bytes = MemoryPlan.byte_count });
            Trace.begin(.candidate_cost);
            const transfer_work = memoryTransferWork(invariant.memory_traffic);

            Trace.end(.candidate_cost, .{ .origin = origin, .schedule = schedule, .arithmetic = invariant.arithmetic_work, .access = invariant.access_work, .register_pressure = invariant.register_pressure_work, .transfer = transfer_work });

            return .{
                .executable = executable,
                .lifetimes = &lifetimes.tensor_lifetimes,
                .storage = MemoryPlan.snapshot,
                .outputs = .{ .binding = OutputPlan.output_binding, .root_output_indices = &OutputPlan.root_output_indices },
                .origin = origin,
                .fusion_regime = fusion_regime,
                .layout_regime = layout_regime,
                .remap_regime = remap_regime,
                .schedule = schedule,
                .cost = .{
                    .estimated_runtime_work = invariant.arithmetic_work + invariant.access_work + invariant.register_pressure_work + transfer_work,
                    .arithmetic_work = invariant.arithmetic_work,
                    .access_work = invariant.access_work,
                    .register_pressure_work = invariant.register_pressure_work,
                    .transfer_work = transfer_work,
                    .memory_traffic = invariant.memory_traffic,
                    .peak_memory_bytes = MemoryPlan.byte_count,
                    .persistent_memory_bytes = persistent_memory_bytes,
                    .scratch_memory_bytes = MemoryPlan.byte_count - persistent_memory_bytes,
                    .code_size_units = invariant.code_size_units,
                },
            };
        }

        fn estimateInvariant(comptime program: Program) InvariantCost {
            var result: InvariantCost = .{ .code_size_units = program.node_ct };
            for (0..program.node_ct) |node_id| {
                const node = program.nodes[node_id].?;
                const compute = switch (node.op) {
                    .view => continue,
                    .compute => |value| value,
                };
                const expression_summary: ?Analysis.Cost.ExpressionSummary = switch (compute) {
                    .direct => null,
                    .kernel => |kernel| switch (kernel) {
                        .map => |plan| if (plan.strategy == .segmented) switch (plan.region.body) {
                            .expression_transfer => |expression| Analysis.Cost.summarize(expression, node.input_count),
                            .expression, .transfer => null,
                        } else null,
                        else => null,
                    },
                };
                result.arithmetic_work += invocationArithmetic(program, node, compute, expression_summary);
                result.access_work += switch (compute) {
                    .direct => |semantic| if (semantic == .matmul)
                        contractionAccessWork(program, node, .scalar)
                    else
                        directAccessWork(program, node),
                    .kernel => |kernel| switch (kernel) {
                        .map => |plan| mapAccessWork(program, node, plan, expression_summary),
                        .reduction => |plan| reductionAccessWork(program, node, plan),
                        .contraction => |plan| contractionAccessWork(program, node, plan.strategy),
                    },
                };
                result.register_pressure_work += registerPressureForNode(program, node, compute, expression_summary);
                result.code_size_units += codeSizeForNode(compute);
                for (0..node.input_count) |input_index| {
                    const tensor_id = program.input_refs[node.input_start + input_index].?;
                    result.memory_traffic.bytes_read += tensorBytes(program.tensors[tensor_id].?);
                }
                for (0..node.output_count) |output_index| {
                    const tensor_id = program.output_refs[node.output_start + output_index].?;
                    result.memory_traffic.bytes_written += tensorBytes(program.tensors[tensor_id].?);
                }
            }
            return result;
        }

        fn directAccessWork(comptime program: Program, comptime node: Program.Invocation) u128 {
            if (node.output_count == 0) return 0;
            const output = program.tensors[program.output_refs[node.output_start].?].?;
            const width = if (directElementwiseVectorizes(program, node, output))
                (std.simd.suggestVectorLength(output.dtype.Scalar()) orelse 1)
            else
                1;
            const steps = vectorSteps(output.shape.elementCount(), width);
            const axis = if (output.shape.rank == 0) 0 else output.shape.rank - 1;
            var work = steps * strideFactor(if (output.shape.rank == 0) 1 else output.layout.strides[axis]);
            for (0..node.input_count) |index| {
                const input = program.tensors[program.input_refs[node.input_start + index].?].?;
                work += steps * strideFactor(broadcastStrideForAxis(input, output.shape.slice(), axis));
            }
            return work;
        }

        fn mapAccessWork(comptime program: Program, comptime node: Program.Invocation, comptime plan: Execution.MapPlan, comptime summary: ?Analysis.Cost.ExpressionSummary) u128 {
            return switch (plan.strategy) {
                .traversal => |traversal| blk: {
                    const shape = plan.region.domain.shape;
                    const axis = if (traversal.axis_order.len == 0) 0 else traversal.axis_order[traversal.axis_order.len - 1];
                    const width = if (traversal.vector_axis != null) traversal.vector_width else 1;
                    const steps = domainSteps(shape, traversal.vector_axis, width);
                    const output = program.tensors[program.output_refs[node.output_start].?].?;
                    var work = steps * strideFactor(if (shape.len == 0) 1 else output.layout.strides[axis]);
                    for (0..node.input_count) |index| {
                        const input = program.tensors[program.input_refs[node.input_start + index].?].?;
                        work += steps * strideFactor(broadcastStrideForAxis(input, shape, axis));
                    }
                    break :blk work;
                },
                .segmented => |segmented| blk: {
                    var work: u128 = segmented.segments.len * 4;
                    for (segmented.segments) |segment| {
                        const width = switch (plan.region.body) {
                            .expression_transfer => if (expressionSegmentVectorizes(program, node, summary.?, segment, segmented.vector_width))
                                segmented.vector_width
                            else
                                1,
                            .transfer => if (segmentIsContiguous(segment)) segmented.vector_width else 1,
                            .expression => unreachable,
                        };
                        const steps = vectorSteps(segment.elementCount(), width);
                        const axis = if (segment.rank == 0) 0 else segment.rank - 1;
                        work += steps * strideFactor(if (segment.rank == 0) 1 else segment.source_strides[axis]);
                        work += steps * strideFactor(if (segment.rank == 0) 1 else segment.destination_strides[axis]);
                    }
                    break :blk work;
                },
                .loop => |loop_plan| blk: {
                    const elements = product(plan.region.domain.shape);
                    const steps = vectorSteps(elements, loop_plan.vector_width);
                    break :blk steps * (node.input_count + 1) + @as(u128, elements) * 2;
                },
            };
        }

        fn reductionAccessWork(comptime program: Program, comptime node: Program.Invocation, comptime plan: Execution.ReductionPlan) u128 {
            const shape = plan.region.domain.shape;
            const axis = plan.traversal_plan.vector_axis orelse if (plan.traversal_plan.reduction_axis_order.len != 0)
                plan.traversal_plan.reduction_axis_order[plan.traversal_plan.reduction_axis_order.len - 1]
            else
                @as(u8, @intCast(shape.len - 1));
            const steps = domainSteps(shape, plan.traversal_plan.vector_axis, plan.traversal_plan.vector_width);
            var work: u128 = 0;
            for (0..node.input_count) |index| {
                const input = program.tensors[program.input_refs[node.input_start + index].?].?;
                work += steps * strideFactor(broadcastStrideForAxis(input, shape, axis));
            }
            for (0..node.output_count) |index| {
                const output = program.tensors[program.output_refs[node.output_start + index].?].?;
                work += output.shape.elementCount();
            }
            return work;
        }

        fn contractionAccessWork(comptime program: Program, comptime node: Program.Invocation, comptime strategy: Execution.ContractionPlan.Strategy) u128 {
            const lhs = program.tensors[program.input_refs[node.input_start].?].?;
            const rhs = program.tensors[program.input_refs[node.input_start + 1].?].?;
            const output = program.tensors[program.output_refs[node.output_start].?].?;
            const m: u128 = lhs.shape.at(0);
            const k: u128 = lhs.shape.at(1);
            const n: u128 = rhs.shape.at(1);
            const width = std.simd.suggestVectorLength(lhs.dtype.Scalar()) orelse 1;
            return switch (strategy) {
                .output_columns => blk: {
                    const columns = vectorSteps(rhs.shape.at(1), width);
                    break :blk m * k * columns * (strideFactor(lhs.layout.strides[1]) + 1) +
                        m * columns * strideFactor(output.layout.strides[1]);
                },
                .contracted_axis => blk: {
                    const contracted = vectorSteps(lhs.shape.at(1), width);
                    break :blk m * n * contracted * 2 +
                        m * n * strideFactor(output.layout.strides[1]);
                },
                .output_rows => blk: {
                    const rows = vectorSteps(lhs.shape.at(0), width);
                    break :blk n * k * rows * (1 + strideFactor(rhs.layout.strides[0])) +
                        n * rows * strideFactor(output.layout.strides[0]);
                },
                .scalar => m * n * k * (strideFactor(lhs.layout.strides[1]) + strideFactor(rhs.layout.strides[0])) +
                    m * n * strideFactor(output.layout.strides[1]),
            };
        }

        fn broadcastStrideForAxis(comptime input: Program.TensorInfo, comptime shape: []const usize, comptime axis: usize) isize {
            if (input.shape.rank == 0) return 0;
            if (input.shape.rank > shape.len) return input.layout.strides[input.shape.rank - 1];
            if (shape.len == 0 or axis < shape.len - input.shape.rank) return 0;
            const input_axis = axis - (shape.len - input.shape.rank);
            if (input.shape.at(input_axis) == 1 and shape[axis] != 1) return 0;
            return input.layout.strides[input_axis];
        }

        fn strideFactor(comptime stride: isize) u128 {
            return if (stride == 0 or stride == 1) 1 else 3;
        }

        fn registerPressureForNode(comptime program: Program, comptime node: Program.Invocation, comptime compute: Execution.ExecutableCompute, comptime summary: ?Analysis.Cost.ExpressionSummary) u128 {
            var work: u128 = 0;
            const kernel = switch (compute) {
                .direct => return 0,
                .kernel => |value| value,
            };
            switch (kernel) {
                .map => |plan| {
                    const expression = switch (plan.region.body) {
                        .expression, .expression_transfer => |value| value,
                        .transfer => return 0,
                    };
                    const expression_facts = if (summary) |value| value.facts else Analysis.Cost.expressionFacts(expression);
                    const demand = expression_facts.peak_live_values +
                        expression_facts.max_arity + @min(node.input_count, 3) + 1;
                    switch (plan.strategy) {
                        .traversal => |traversal| {
                            const width = if (traversal.vector_axis != null) traversal.vector_width else 1;
                            const steps = domainSteps(plan.region.domain.shape, traversal.vector_axis, width);
                            work += Analysis.Cost.registerPressureWork(steps, width, demand);
                        },
                        .segmented => |segmented| {
                            for (segmented.segments) |segment| {
                                const width = if (expressionSegmentVectorizes(program, node, summary.?, segment, segmented.vector_width))
                                    segmented.vector_width
                                else
                                    1;
                                const steps = vectorSteps(segment.elementCount(), width);
                                work += Analysis.Cost.registerPressureWork(steps, width, demand);
                            }
                        },
                        .loop => |loop_plan| {
                            const steps = vectorSteps(product(plan.region.domain.shape), loop_plan.vector_width);
                            work += Analysis.Cost.registerPressureWork(steps, loop_plan.vector_width, demand);
                        },
                    }
                },
                .reduction => |plan| {
                    const expression = plan.region.expressions;
                    const width = plan.traversal_plan.vector_width;
                    const accumulator_demand = plan.region.accumulators.len * (if (width > 1) @as(usize, 2) else 1);
                    var selection_demand: usize = 0;
                    for (plan.region.accumulators) |accumulator| {
                        selection_demand += switch (accumulator.selection) {
                            .none => 0,
                            .masked => 1 + @as(usize, @intFromBool(accumulator.finalize == .mean)),
                        };
                    }
                    const expression_facts = Analysis.Cost.expressionFacts(expression);
                    const demand = expression_facts.peak_live_values +
                        expression_facts.max_arity + @min(node.input_count, 3) + accumulator_demand + selection_demand;
                    const steps = domainSteps(plan.region.domain.shape, plan.traversal_plan.vector_axis, width);
                    work += Analysis.Cost.registerPressureWork(steps, width, demand);
                },
                .contraction => {},
            }
            return work;
        }

        fn tensorBytes(comptime info: Program.TensorInfo) u128 {
            return @as(u128, info.shape.elementCount()) * info.dtype.byteSize();
        }

        fn invocationArithmetic(comptime program: Program, comptime node: Program.Invocation, comptime compute: Execution.ExecutableCompute, comptime summary: ?Analysis.Cost.ExpressionSummary) u128 {
            return switch (compute) {
                .direct => |semantic| directWork(program, node, semantic),
                .kernel => |kernel| switch (kernel) {
                    .map => |plan| mapWork(program, node, plan, summary),
                    .reduction => |plan| reductionWork(plan),
                    .contraction => |plan| contractionWork(program, node, plan.strategy),
                },
            };
        }

        fn directWork(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime semantic: @import("../operations/semantic.zig").Op.Compute,
        ) u128 {
            if (Elementwise.fromCompute(semantic)) |operation| {
                const elements = outputElements(program, node, 0);
                return vectorizedElementwiseWork(program, node, operation, elements);
            }
            return switch (semantic) {
                .matmul => contractionWork(program, node, .scalar),
                .sum, .mean, .min, .max => |attrs| directReductionWork(program, node, attrs.axes),
                .softmax => inputElements(program, node, 0) * 3,
                .copy, .contiguous => directCopyWork(program, node),
                .concat => directConcatWork(program, node),
                .pad, .shift, .slice_loop => outputElements(program, node, 0) *
                    @max(program.tensors[program.output_refs[node.output_start].?].?.shape.rank, 1),
                else => outputElements(program, node, 0),
            };
        }

        fn mapWork(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime plan: Execution.MapPlan,
            comptime summary: ?Analysis.Cost.ExpressionSummary,
        ) u128 {
            return switch (plan.strategy) {
                .traversal => |traversal| switch (plan.region.body) {
                    .expression => |expression| blk: {
                        const steps = domainSteps(
                            plan.region.domain.shape,
                            traversal.vector_axis,
                            traversal.vector_width,
                        );
                        break :blk steps * expressionWork(expression);
                    },
                    .transfer, .expression_transfer => unreachable,
                },
                .segmented => |segmented| blk: {
                    var work: u128 = 0;
                    for (segmented.segments) |segment| {
                        const elements = segment.elementCount();
                        switch (plan.region.body) {
                            .transfer => {
                                work += if (segmentIsContiguous(segment))
                                    transferWork(elements, segmented.vector_width)
                                else
                                    @as(u128, elements) * @max(segment.rank, 1);
                            },
                            .expression_transfer => {
                                const steps = expressionSegmentSteps(
                                    program,
                                    node,
                                    summary.?,
                                    segment,
                                    segmented.vector_width,
                                );
                                work += steps * summary.?.operation_work +
                                    steps * @max(segment.rank, 1);
                            },
                            .expression => unreachable,
                        }
                    }
                    break :blk work;
                },
                .loop => |loop_plan| blk: {
                    const elements = product(plan.region.domain.shape);
                    const iterations = loop_plan.iterations.len;
                    const spatial = if (iterations == 0) 0 else elements / iterations;
                    const steps_per_spatial = vectorSteps(iterations, loop_plan.vector_width);
                    const expression_count = switch (plan.region.body) {
                        .expression_transfer => |expression| expressionWork(expression),
                        .transfer => 1,
                        .expression => unreachable,
                    };
                    break :blk spatial * steps_per_spatial * expression_count +
                        spatial * @max(plan.region.domain.shape.len - 1, 1);
                },
            };
        }

        fn reductionWork(comptime plan: Execution.ReductionPlan) u128 {
            var operation_count = expressionWork(plan.region.expressions);
            for (plan.region.accumulators) |accumulator| {
                operation_count += 1;
                operation_count += switch (accumulator.selection) {
                    .none => 0,
                    .masked => 2 + @as(u128, @intFromBool(accumulator.finalize == .mean)),
                };
            }
            const steps = domainSteps(
                plan.region.domain.shape,
                plan.traversal_plan.vector_axis,
                plan.traversal_plan.vector_width,
            );
            return steps * operation_count;
        }

        fn contractionWork(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime strategy: Execution.ContractionPlan.Strategy,
        ) u128 {
            const lhs = program.tensors[program.input_refs[node.input_start].?].?;
            const rhs = program.tensors[program.input_refs[node.input_start + 1].?].?;
            if (lhs.shape.rank == 2 and rhs.shape.rank == 2) {
                return Analysis.contraction.estimateWork(lhs, rhs, strategy);
            }
            return outputElements(program, node, 0);
        }

        fn vectorizedElementwiseWork(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime operation: Elementwise.Operation,
            comptime elements: usize,
        ) u128 {
            const output_id = program.output_refs[node.output_start].?;
            const output = program.tensors[output_id].?;
            if (!directElementwiseVectorizes(program, node, output)) {
                const indexing = @as(u128, elements) * @max(output.shape.rank, 1) * (node.input_count + 1);
                return indexing + @as(u128, elements) * Analysis.Cost.operationWork(operation);
            }
            const width = std.simd.suggestVectorLength(output.dtype.Scalar()) orelse 1;
            return vectorSteps(elements, width) * Analysis.Cost.operationWork(operation);
        }

        fn directReductionWork(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime axes: u64,
        ) u128 {
            const input = program.tensors[program.input_refs[node.input_start].?].?;
            if (@popCount(axes) == 1) {
                const axis: usize = @intCast(@ctz(axes));
                if (input.layout.strides[axis] == 1) {
                    const extent = input.shape.at(axis);
                    const outer = input.shape.elementCount() / extent;
                    const width = std.simd.suggestVectorLength(input.dtype.Scalar()) orelse 1;
                    return outer * vectorSteps(extent, width);
                }
            }
            return input.shape.elementCount() * @max(input.shape.rank, 1);
        }

        fn domainSteps(comptime shape: []const usize, comptime vector_axis: ?u8, comptime vector_width: usize) u128 {
            const elements = product(shape);
            const axis = vector_axis orelse return elements;
            const extent = shape[axis];
            return (elements / extent) * vectorSteps(extent, vector_width);
        }

        fn expressionSegmentSteps(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime summary: Analysis.Cost.ExpressionSummary,
            comptime segment: Execution.MapPlan.SegmentedPlan.Segment,
            comptime vector_width: usize,
        ) u128 {
            const elements = segment.elementCount();
            if (!expressionSegmentVectorizes(program, node, summary, segment, vector_width)) return elements;
            const extent = segment.extents[segment.rank - 1];
            return (elements / extent) * vectorSteps(extent, vector_width);
        }

        fn expressionSegmentVectorizes(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime summary: Analysis.Cost.ExpressionSummary,
            comptime segment: Execution.MapPlan.SegmentedPlan.Segment,
            comptime vector_width: usize,
        ) bool {
            if (vector_width <= 1 or segment.rank == 0 or segment.expression_rank == 0) return false;
            const inner_axis = segment.rank - 1;
            const expression_axis = segment.expression_rank - 1;
            const inner_extent = segment.extents[inner_axis];
            const expression_extent = segment.expression_shape[expression_axis];
            if (inner_extent < vector_width or
                segment.expression_strides[inner_axis] != 1 or
                segment.destination_strides[inner_axis] != 1 or
                segment.expression_offset % expression_extent + inner_extent > expression_extent)
            {
                return false;
            }
            for (segment.expression_strides[0..inner_axis]) |stride| {
                if (@mod(stride, @as(isize, @intCast(expression_extent))) != 0) return false;
            }
            for (0..node.input_count) |input_index| {
                if (!summary.usesInput(input_index)) continue;
                const tensor_id = program.input_refs[node.input_start + input_index].?;
                const input = program.tensors[tensor_id].?;
                if (input.shape.rank > segment.expression_rank) return false;
                const leading = segment.expression_rank - input.shape.rank;
                const stride = if (expression_axis < leading)
                    0
                else blk: {
                    const input_axis = expression_axis - leading;
                    break :blk if (input.shape.at(input_axis) == 1 and expression_extent != 1)
                        0
                    else
                        input.layout.strides[input_axis];
                };
                if (stride != 0 and stride != 1) return false;
            }
            return true;
        }

        fn expressionWork(comptime expression: anytype) u128 {
            var work: u128 = 0;
            for (expression.instructions) |instruction| work += Analysis.Cost.operationWork(instruction.operation);
            return @max(work, 1);
        }

        fn memoryTransferWork(comptime traffic: MemoryTraffic) u128 {
            const vector_bytes = (std.simd.suggestVectorLength(f32) orelse 1) * @sizeOf(f32);
            return transferUnits(traffic.bytes_read, vector_bytes) +
                transferUnits(traffic.bytes_written, vector_bytes);
        }

        fn transferUnits(comptime bytes: u128, comptime vector_bytes: usize) u128 {
            return bytes / vector_bytes + @intFromBool(bytes % vector_bytes != 0);
        }

        fn vectorSteps(comptime elements: usize, comptime vector_width: usize) u128 {
            if (vector_width <= 1) return elements;
            return elements / vector_width + elements % vector_width;
        }

        fn transferWork(comptime elements: usize, comptime vector_width: usize) u128 {
            return vectorSteps(elements, @max(vector_width, 1));
        }

        fn directCopyWork(comptime program: Program, comptime node: Program.Invocation) u128 {
            const input = program.tensors[program.input_refs[node.input_start].?].?;
            const output = program.tensors[program.output_refs[node.output_start].?].?;
            if (isRowMajorContiguous(input) and isRowMajorContiguous(output)) {
                return transferWork(output.shape.elementCount(), outputVectorWidth(program, node));
            }
            return @as(u128, output.shape.elementCount()) * @max(output.shape.rank, 1);
        }

        fn directConcatWork(comptime program: Program, comptime node: Program.Invocation) u128 {
            const output = program.tensors[program.output_refs[node.output_start].?].?;
            var all_contiguous = isRowMajorContiguous(output);
            for (0..node.input_count) |input_index| {
                const input_id = program.input_refs[node.input_start + input_index].?;
                all_contiguous = all_contiguous and isRowMajorContiguous(program.tensors[input_id].?);
            }
            if (all_contiguous) {
                return transferWork(output.shape.elementCount(), outputVectorWidth(program, node));
            }

            var work: u128 = 0;
            for (0..node.input_count) |input_index| {
                const input_id = program.input_refs[node.input_start + input_index].?;
                const input = program.tensors[input_id].?;
                work += @as(u128, input.shape.elementCount()) * @max(input.shape.rank, 1);
            }
            return work;
        }

        fn segmentIsContiguous(comptime segment: Execution.MapPlan.SegmentedPlan.Segment) bool {
            return stridesAreContiguous(segment.source_strides, segment.extents, segment.rank) and
                stridesAreContiguous(segment.destination_strides, segment.extents, segment.rank);
        }

        fn stridesAreContiguous(
            comptime strides: [Execution.MapPlan.SegmentedPlan.max_rank]isize,
            comptime extents: [Execution.MapPlan.SegmentedPlan.max_rank]usize,
            comptime rank: usize,
        ) bool {
            var expected: isize = 1;
            var axis = rank;
            while (axis > 0) {
                axis -= 1;
                if (extents[axis] > 1 and strides[axis] != expected) return false;
                expected *= @intCast(extents[axis]);
            }
            return true;
        }

        fn outputVectorWidth(comptime program: Program, comptime node: Program.Invocation) usize {
            const output = program.tensors[program.output_refs[node.output_start].?].?;
            return std.simd.suggestVectorLength(output.dtype.Scalar()) orelse 1;
        }

        fn directElementwiseVectorizes(
            comptime program: Program,
            comptime node: Program.Invocation,
            comptime output: Program.TensorInfo,
        ) bool {
            if (!isDensePositive(output)) return false;

            var all_same_dense = true;
            var all_row_major = isRowMajorContiguous(output);
            for (0..node.input_count) |input_index| {
                const input_id = program.input_refs[node.input_start + input_index].?;
                const input = program.tensors[input_id].?;
                all_same_dense = all_same_dense and isDensePositive(input) and
                    sameShape(input, output) and sameStrides(input, output);
                all_row_major = all_row_major and sameShape(input, output) and
                    isRowMajorContiguous(input);
            }
            if (all_same_dense or all_row_major) return true;

            if (node.input_count != 2 or output.shape.rank != 2) return false;
            const lhs = program.tensors[program.input_refs[node.input_start].?].?;
            const rhs = program.tensors[program.input_refs[node.input_start + 1].?].?;
            return (sameShape(lhs, output) and sameStrides(lhs, output) and isDensePositive(lhs) and
                isTrailingVectorBroadcast(rhs, output)) or
                (sameShape(rhs, output) and sameStrides(rhs, output) and isDensePositive(rhs) and
                    isTrailingVectorBroadcast(lhs, output));
        }

        fn sameShape(comptime lhs: Program.TensorInfo, comptime rhs: Program.TensorInfo) bool {
            return lhs.shape.rank == rhs.shape.rank and
                std.mem.eql(usize, lhs.shape.dims[0..lhs.shape.rank], rhs.shape.dims[0..rhs.shape.rank]);
        }

        fn sameStrides(comptime lhs: Program.TensorInfo, comptime rhs: Program.TensorInfo) bool {
            return lhs.shape.rank == rhs.shape.rank and
                std.mem.eql(isize, lhs.layout.strides[0..lhs.shape.rank], rhs.layout.strides[0..rhs.shape.rank]);
        }

        fn isTrailingVectorBroadcast(
            comptime input: Program.TensorInfo,
            comptime output: Program.TensorInfo,
        ) bool {
            if (input.shape.rank > 2) return false;
            const first_stride = broadcastStride(input, output, 0);
            const second_stride = broadcastStride(input, output, 1);
            return first_stride == 0 and second_stride == 1;
        }

        fn broadcastStride(
            comptime input: Program.TensorInfo,
            comptime output: Program.TensorInfo,
            comptime output_axis: usize,
        ) isize {
            const leading = output.shape.rank - input.shape.rank;
            if (output_axis < leading) return 0;
            const input_axis = output_axis - leading;
            if (input.shape.at(input_axis) == 1 and output.shape.at(output_axis) != 1) return 0;
            return input.layout.strides[input_axis];
        }

        fn isRowMajorContiguous(comptime info: Program.TensorInfo) bool {
            var expected: isize = 1;
            var axis = info.shape.rank;
            while (axis > 0) {
                axis -= 1;
                if (info.shape.at(axis) > 1 and info.layout.strides[axis] != expected) return false;
                expected *= @intCast(info.shape.at(axis));
            }
            return true;
        }

        fn isDensePositive(comptime info: Program.TensorInfo) bool {
            if (info.layout.offset != 0) return false;
            var consumed: [capacity.max_rank]bool = @splat(false);
            var expected: isize = 1;
            var remaining = info.shape.rank;
            while (remaining > 0) : (remaining -= 1) {
                var found: ?usize = null;
                for (0..info.shape.rank) |axis| {
                    if (consumed[axis]) continue;
                    if (info.shape.at(axis) <= 1 or info.layout.strides[axis] == expected) {
                        found = axis;
                        if (info.shape.at(axis) > 1) break;
                    }
                }
                const axis = found orelse return false;
                consumed[axis] = true;
                expected *= @intCast(info.shape.at(axis));
            }
            return true;
        }

        fn inputElements(comptime program: Program, comptime node: Program.Invocation, comptime index: usize) u128 {
            return program.tensors[program.input_refs[node.input_start + index].?].?.shape.elementCount();
        }

        fn outputElements(comptime program: Program, comptime node: Program.Invocation, comptime index: usize) u128 {
            return program.tensors[program.output_refs[node.output_start + index].?].?.shape.elementCount();
        }

        fn product(comptime dimensions: []const usize) u128 {
            var result: u128 = 1;
            for (dimensions) |dimension| result *= dimension;
            return result;
        }

        fn persistentBytes(comptime program: Program, comptime SourcePlan: type, comptime OutputPlan: type) usize {
            var output_roots: [program.tensor_ct]bool = @splat(false);
            for (program.outputs[0..program.output_ct]) |output_id| {
                output_roots[program.tensors[output_id.?].?.storage_tensor] = true;
            }
            var bytes: usize = 0;
            for (0..program.tensor_ct) |tensor_id| {
                if (!program.materialized[tensor_id]) continue;
                const info = program.tensors[tensor_id].?;
                if (info.storage_tensor != tensor_id or !SourcePlan.isOwned(info) or OutputPlan.isBoundRoot(tensor_id)) continue;
                if (info.origin != .node or output_roots[tensor_id]) {
                    bytes += info.shape.elementCount() * info.dtype.byteSize();
                }
            }
            return bytes;
        }

        fn codeSizeForNode(comptime compute: Execution.ExecutableCompute) usize {
            var units: usize = 0;
            switch (compute) {
                .direct => units += 1,
                .kernel => |kernel| switch (kernel) {
                    .map => |plan| switch (plan.strategy) {
                        .traversal => switch (plan.region.body) {
                            .expression => |expression| units += expression.instructions.len,
                            .transfer, .expression_transfer => unreachable,
                        },
                        .segmented => |segmented| {
                            units += segmented.segments.len;
                            if (plan.region.body == .expression_transfer) {
                                units += plan.region.body.expression_transfer.instructions.len;
                            }
                        },
                        .loop => |loop_plan| {
                            units += loop_plan.iterations.len;
                            if (plan.region.body == .expression_transfer) {
                                units += plan.region.body.expression_transfer.instructions.len;
                            }
                        },
                    },
                    .reduction => |plan| {
                        units += plan.region.expressions.instructions.len + plan.region.accumulators.len;
                        for (plan.region.accumulators) |accumulator| {
                            units += switch (accumulator.selection) {
                                .none => 0,
                                .masked => 2,
                            };
                        }
                    },
                    .contraction => units += 1,
                },
            }
            return units;
        }
    };
}

test "program representations compose independent regions and reject overlaps" {
    const capacity: Graph.Capacity = .{
        .max_nodes = 3,
        .max_input_refs = 3,
        .max_tensors = 4,
        .max_outputs = 1,
        .max_sources = 1,
        .max_rank = 1,
    };

    const fusion_candidates: Analysis.FusionCandidates(capacity.max_nodes) = comptime blk: {
        var candidates: Analysis.FusionCandidates(capacity.max_nodes) = .{};
        candidates.values[0] = .{ .regime = .unfused, .regions = .{} };

        var regions: Analysis.FusionSelection(capacity.max_nodes) = .{};
        regions.map_storage[0] = &.{ .root_node = 0, .nodes = Set(3).init(&.{0}), .node_count = 1 };
        regions.map_storage[1] = &.{ .root_node = 1, .nodes = Set(3).init(&.{1}), .node_count = 1 };
        regions.node_region[0] = .{ .map = 0 };
        regions.node_region[1] = .{ .map = 1 };
        regions.map_count = 2;
        candidates.values[1] = .{ .regime = .discovered, .regions = regions };
        candidates.count = 2;
        break :blk candidates;
    };

    const remap_candidates: Analysis.RemapCandidates(capacity.max_nodes) = comptime blk: {
        var candidates: Analysis.RemapCandidates(capacity.max_nodes) = .{};
        candidates.values[0] = .{ .regime = .direct, .regions = .{} };

        var regions: Analysis.RemapSelection(capacity.max_nodes) = .{};
        regions.groups[0] = &.{ .root_node = 0, .nodes = Set(3).init(&.{0}), .node_count = 1 };
        regions.node_region[0] = 0;
        regions.region_count = 1;
        candidates.values[1] = .{ .regime = .composed, .regions = regions };
        candidates.count = 2;
        break :blk candidates;
    };

    const representations = ExecutableSearch(capacity).composeRepresentations(
        Graph.Graph(capacity, @import("../operations/semantic.zig").Op).init(),
        fusion_candidates,
        comptime blk: {
            var candidates: Analysis.LayoutCandidates(capacity) = .{};
            candidates.values[0] = .{ .regime = .canonical, .regions = .{} };
            candidates.count = 1;
            break :blk candidates;
        },
        remap_candidates,
        .{},
    );
    try std.testing.expectEqual(@as(usize, 6), representations.count);

    var found_both_maps = false;
    var found_map_and_remap = false;
    for (representations.values[0..representations.count]) |maybe_representation| {
        const representation = maybe_representation.?;
        const selections = ExecutableSearch(capacity).materialize(representation);
        try std.testing.expect(!(selections.fusion_regions.node_region[0] != null and
            selections.remap_regions.node_region[0] != null));
        found_both_maps = found_both_maps or selections.fusion_regions.map_count == 2;
        found_map_and_remap = found_map_and_remap or
            (selections.fusion_regions.node_region[1] != null and
                selections.remap_regions.node_region[0] != null);
    }
    try std.testing.expect(found_both_maps);
    try std.testing.expect(found_map_and_remap);
}

test "program representations compose independent layout regions" {
    const capacity: Graph.Capacity = .{
        .max_nodes = 1,
        .max_input_refs = 1,
        .max_tensors = 2,
        .max_outputs = 1,
        .max_sources = 1,
        .max_rank = 2,
    };
    const shape = Tensor.Shape(2).init(&.{ 4, 4 });
    const packed_layout = Tensor.Layout(2).firstAxisContiguous(shape);
    const layout_candidates: Analysis.LayoutCandidates(capacity) = comptime blk: {
        var candidates: Analysis.LayoutCandidates(capacity) = .{};
        candidates.values[0] = .{ .regime = .canonical, .regions = .{} };
        var regions: Analysis.LayoutSelection(capacity) = .{};
        regions.results[0] = .{ .tensor = 0, .layout = packed_layout };
        regions.results[1] = .{ .tensor = 1, .layout = packed_layout };
        regions.tensor_region[0] = 0;
        regions.tensor_region[1] = 1;
        regions.groups[0] = &.{ .anchor_tensor = 0, .tensors = Set(2).init(&.{0}), .tensor_count = 1 };
        regions.groups[1] = &.{ .anchor_tensor = 1, .tensors = Set(2).init(&.{1}), .tensor_count = 1 };
        regions.region_count = 2;
        candidates.values[1] = .{ .regime = .propagated, .regions = regions };
        candidates.count = 2;
        break :blk candidates;
    };
    const fusion_candidates: Analysis.FusionCandidates(capacity.max_nodes) = comptime blk: {
        var candidates: Analysis.FusionCandidates(capacity.max_nodes) = .{};
        candidates.values[0] = .{ .regime = .unfused, .regions = .{} };
        candidates.count = 1;
        break :blk candidates;
    };
    const remap_candidates: Analysis.RemapCandidates(capacity.max_nodes) = comptime blk: {
        var candidates: Analysis.RemapCandidates(capacity.max_nodes) = .{};
        candidates.values[0] = .{ .regime = .direct, .regions = .{} };
        candidates.count = 1;
        break :blk candidates;
    };

    const representations = ExecutableSearch(capacity).composeRepresentations(
        Graph.Graph(capacity, @import("../operations/semantic.zig").Op).init(),
        fusion_candidates,
        layout_candidates,
        remap_candidates,
        .{},
    );
    try std.testing.expectEqual(@as(usize, 4), representations.count);

    var found_first_only = false;
    var found_second_only = false;
    var found_both = false;
    for (representations.values[0..representations.count]) |maybe_representation| {
        const representation = maybe_representation.?;
        const selections = ExecutableSearch(capacity).materialize(representation);
        const first = selections.layout_regions.results[0] != null;
        const second = selections.layout_regions.results[1] != null;
        const expected_regime: Analysis.LayoutRegime = if (first and second)
            .propagated
        else if (first or second)
            .mixed
        else
            .canonical;
        try std.testing.expectEqual(expected_regime, representation.layoutRegime(layout_candidates, selections.layout_regions));
        found_first_only = found_first_only or first and !second;
        found_second_only = found_second_only or !first and second;
        found_both = found_both or first and second;
    }
    try std.testing.expect(found_first_only);
    try std.testing.expect(found_second_only);
    try std.testing.expect(found_both);
}
