//! Complete selected program. No search frontier, analysis, allocator, or Zig
//! source-key type is required to describe an executable.
const std = @import("std");
const Tensor = @import("../core/tensor.zig");
const Graph = @import("../core/graph.zig");
const Execution = @import("../execution/execution.zig");
const Source = @import("../storage/source.zig");
const Storage = @import("../storage/storage.zig");
const Output = @import("../storage/output.zig");

pub const format_version: u32 = 1;
pub const Lifetime = @import("lifetime.zig").Lifetime;
pub const writeZig = @import("zig_encoding.zig").write;

/// Recover named, stable source IDs without importing the frontend definition.
pub fn SourceKey(comptime program: Program) type {
    comptime var count: usize = 0;
    for (program.source_names) |name| if (name.len != 0) {
        count += 1;
    };
    var names: [count][:0]const u8 = undefined;
    var values: [count]usize = undefined;
    var index: usize = 0;
    for (program.source_names, 0..) |name, id| {
        if (name.len == 0) continue;
        names[index] = name;
        values[index] = id;
        index += 1;
    }
    return @Enum(usize, .nonexhaustive, &names, &values);
}

pub const TensorInfo = struct {
    dtype: @import("../storage/dtype.zig").Dtype,
    shape: []const usize,
    strides: []const isize,
    offset: usize,
    storage_tensor: Tensor.Id,
    origin: Tensor.Origin,
};

pub const Invocation = struct {
    op: Execution.Op,
    input_start: usize,
    input_count: usize,
    output_start: usize,
    output_count: usize,
};

/// Slices borrow immutable storage. The compiler owns that storage for the
/// lifetime of the plan; a backend adapter supplies static constants.
pub const Program = struct {
    version: u32 = format_version,
    invocations: []const Invocation,
    tensors: []const TensorInfo,
    input_refs: []const Tensor.Id,
    output_refs: []const Tensor.Id,
    outputs: []const Tensor.Id,
    sources: []const ?Tensor.Source,
    materialized: []const bool,
    source_names: []const [:0]const u8,
    source_bindings: []const Source.Binding,
    lifetimes: []const Lifetime,
    storage: Storage.Snapshot,
    output: Output.Snapshot,

    pub fn capacity(plan: Program) Graph.Capacity {
        var rank: usize = 0;
        @setEvalBranchQuota(2_000_000);
        for (plan.tensors) |tensor| rank = @max(rank, tensor.shape.len);
        return .{
            .max_nodes = plan.invocations.len,
            .max_tensors = plan.tensors.len,
            .max_input_refs = plan.input_refs.len,
            .max_output_refs = plan.output_refs.len,
            .max_outputs = plan.outputs.len,
            .max_sources = plan.sources.len,
            .max_rank = rank,
        };
    }

    pub const ValidationError = error{
        UnsupportedPlanVersion,
        InvalidPlanLength,
        InvalidTensor,
        InvalidReference,
        InvalidInvocation,
        InvalidSource,
        InvalidStorage,
        InvalidLifetime,
        InvalidOutput,
    };

    /// Structural validation runs with ordinary runtime data. Kernel-specific
    /// contracts are also checked by planning and backend specialization.
    pub fn validate(plan: Program) ValidationError!void {
        if (plan.version != format_version) return error.UnsupportedPlanVersion;
        const tensor_count = plan.tensors.len;
        if (plan.materialized.len != tensor_count or plan.lifetimes.len != tensor_count or
            plan.storage.tensor_regions.len != tensor_count or plan.output.root_output_indices.len != tensor_count or
            plan.source_bindings.len != plan.sources.len or plan.source_names.len < plan.sources.len)
            return error.InvalidPlanLength;
        if (!std.math.isPowerOfTwo(plan.storage.alignment)) return error.InvalidStorage;
        for (plan.tensors, 0..) |tensor, id| {
            if (tensor.shape.len != tensor.strides.len or tensor.storage_tensor >= tensor_count) return error.InvalidTensor;
            const root = plan.tensors[tensor.storage_tensor];
            if (root.storage_tensor != tensor.storage_tensor or root.dtype != tensor.dtype) return error.InvalidTensor;
            switch (tensor.origin) {
                // Nonmaterialized intermediates retain semantic provenance;
                // only actual storage producers use executable node IDs.
                .node => |node| if (plan.materialized[id] and node >= plan.invocations.len) return error.InvalidTensor,
                .source => |source| {
                    if (source >= plan.sources.len) return error.InvalidSource;
                    if (plan.sources[source] == null) return error.InvalidSource;
                },
                .literal => |value| if (value.dtype() != tensor.dtype) return error.InvalidTensor,
            }
            const lifetime = plan.lifetimes[id];
            if (lifetime.begin_node > plan.invocations.len) return error.InvalidLifetime;
            if (lifetime.end_node_exclusive) |end| {
                if (end < lifetime.begin_node or end > plan.invocations.len) return error.InvalidLifetime;
            }
            if (plan.storage.tensor_regions[id]) |region| {
                if (!std.math.isPowerOfTwo(region.alignment) or region.alignment > plan.storage.alignment or
                    region.offset % region.alignment != 0 or region.offset > plan.storage.byte_count or
                    region.len_bytes > plan.storage.byte_count - region.offset) return error.InvalidStorage;
            }
            if (plan.output.root_output_indices[id]) |output| {
                if (plan.output.binding != .bound or output >= plan.outputs.len) return error.InvalidOutput;
                if (plan.outputs[output] != id or tensor.storage_tensor != id) return error.InvalidOutput;
            }
        }
        for (plan.input_refs) |id| if (id >= tensor_count) return error.InvalidReference;
        for (plan.output_refs) |id| if (id >= tensor_count) return error.InvalidReference;
        for (plan.outputs) |id| if (id >= tensor_count) return error.InvalidReference;
        for (plan.invocations) |invocation| {
            if (invocation.input_start > plan.input_refs.len or
                invocation.input_count > plan.input_refs.len - invocation.input_start or
                invocation.output_start > plan.output_refs.len or
                invocation.output_count > plan.output_refs.len - invocation.output_start or
                invocation.output_count == 0) return error.InvalidInvocation;
        }
        for (plan.sources, 0..) |maybe_source, id| {
            const source = maybe_source orelse continue;
            if (source.tensor >= tensor_count) return error.InvalidSource;
            const tensor = plan.tensors[source.tensor];
            if (tensor.origin != .source or tensor.origin.source != id) return error.InvalidSource;
            switch (plan.source_bindings[id]) {
                .owned => {},
                .bound => if (source.kind != .input) return error.InvalidSource,
                .embedded => |embedded| {
                    if (source.kind != .parameter and source.kind != .constant) return error.InvalidSource;
                    var bytes = tensor.dtype.byteSize();
                    for (tensor.shape) |extent| bytes = std.math.mul(usize, bytes, extent) catch return error.InvalidSource;
                    if (bytes != embedded.bytes.len) return error.InvalidSource;
                },
                .literal => return error.InvalidSource,
            }
        }
        if (plan.output.binding == .bound) {
            for (plan.outputs, 0..) |id, output| {
                if (plan.output.root_output_indices[id] != output or !plan.materialized[id] or
                    plan.tensors[id].origin != .node) return error.InvalidOutput;
            }
        }
    }
};

/// Transitional bridge from the existing optimizer. The returned value retains
/// only the selected program and its finalized execution decisions.
pub fn capture(comptime Executable: type) Program {
    const program = Executable.program;
    var tensors: [program.tensor_ct]TensorInfo = undefined;
    for (&tensors, 0..) |*tensor, id| {
        const info = program.tensors[id].?;
        const shape = info.shape.dims[0..info.shape.rank].*;
        const strides = info.layout.strides[0..info.shape.rank].*;
        tensor.* = .{
            .dtype = info.dtype,
            .shape = &shape,
            .strides = &strides,
            .offset = info.layout.offset,
            .storage_tensor = info.storage_tensor,
            .origin = info.origin,
        };
    }
    var invocations: [program.node_ct]Invocation = undefined;
    for (&invocations, 0..) |*invocation, id| {
        const node = program.nodes[id].?;
        invocation.* = .{ .op = node.op, .input_start = node.input_start, .input_count = node.input_count, .output_start = node.output_start, .output_count = node.output_count };
    }
    const tensors_value = tensors;
    const invocations_value = invocations;
    const inputs = references(program.input_refs[0..program.input_ref_ct]);
    const outputs = references(program.output_refs[0..program.output_ref_ct]);
    const public_outputs = references(program.outputs[0..program.output_ct]);
    return .{
        .invocations = &invocations_value,
        .tensors = &tensors_value,
        .input_refs = &inputs,
        .output_refs = &outputs,
        .outputs = &public_outputs,
        .sources = &program.sources,
        .materialized = &program.materialized,
        .source_names = Executable.source_names,
        .source_bindings = &Executable.source_plan.source_bindings,
        .lifetimes = &Executable.lifetime_analysis.tensor_lifetimes,
        .storage = .{ .tensor_regions = &Executable.memory_plan.tensor_regions, .byte_count = Executable.memory_plan.byte_count, .alignment = Executable.memory_plan.alignment },
        .output = .{ .binding = Executable.output_plan.output_binding, .root_output_indices = &Executable.output_plan.root_output_indices },
    };
}

fn references(comptime refs: []const ?Tensor.Id) [refs.len]Tensor.Id {
    var result: [refs.len]Tensor.Id = undefined;
    for (&result, refs) |*destination, source| destination.* = source.?;
    return result;
}

/// Backend-only conversion to exact-sized static storage. No physical decisions
/// are made here: invocation order, layouts, and storage offsets are copied.
pub fn staticProgram(comptime plan: Program) @import("../execution/program.zig").Program(plan.capacity(), Execution.Op) {
    plan.validate() catch |err| @compileError("invalid executable plan: " ++ @errorName(err));
    const capacity = plan.capacity();
    var result: @import("../execution/program.zig").Program(capacity, Execution.Op) = .init();
    for (plan.tensors, 0..) |tensor, id| {
        var info: Tensor.Info(capacity.max_rank) = .{
            .dtype = tensor.dtype,
            .shape = .init(tensor.shape),
            .layout = .{ .offset = tensor.offset, .strides = @splat(0) },
            .storage_tensor = tensor.storage_tensor,
            .origin = tensor.origin,
        };
        @memcpy(info.layout.strides[0..tensor.strides.len], tensor.strides);
        _ = result.insertTensor(info);
        result.materialized[id] = plan.materialized[id];
    }
    for (plan.invocations) |invocation| result.insertInvocation(.{
        .op = invocation.op,
        .input_start = invocation.input_start,
        .input_count = invocation.input_count,
        .output_start = invocation.output_start,
        .output_count = invocation.output_count,
    });
    for (plan.input_refs) |id| result.insertInputRef(id);
    for (plan.output_refs) |id| result.insertOutputRef(id);
    for (plan.outputs) |id| result.insertOutput(id);
    for (plan.sources, 0..) |source, id| if (source) |entry| result.insertSource(id, entry);
    return result;
}
