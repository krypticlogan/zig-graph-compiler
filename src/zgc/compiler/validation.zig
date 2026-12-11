const Memory = @import("memory.zig");
const std = @import("std");
const Graph = @import("../core/graph.zig");
const Op = @import("../operations/semantic.zig").Op;
const Tensor = @import("../core/tensor.zig");
const layout_ops = @import("../kernels/layout.zig");
const Plan = @import("../execution/execution.zig");
const fusion = @import("optimization/fusion/expression.zig");
const Cost = @import("analysis/cost.zig");
const matmul = @import("planning/contraction.zig");

/// Validates the constructed semantic graph before analysis.
pub fn Validation(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn check(lowered_graph: Graph.Graph(capacity, Op)) void {
            for (0..lowered_graph.node_ct) |node_id| {
                const node = lowered_graph.nodes[node_id].?;
                const output = lowered_graph.tensors[node.result].?;
                const Info = Graph.Graph(capacity, Op).TensorInfo;
                var input_storage = Memory.array(Info, Memory.bound(capacity, "max_input_refs"), node.input_count, undefined);
                const inputs = input_storage[0..node.input_count];
                for (0..node.input_count) |input_index| {
                    const tensor_id = lowered_graph.input_refs[node.input_start + input_index].?;
                    inputs[input_index] = lowered_graph.tensors[tensor_id].?;
                }

                switch (node.op) {
                    .view => |view| {
                        const expected = layout_ops.infer(view, inputs, output.shape, Memory.rank(capacity));
                        if (!std.mem.eql(usize, expected.shape.slice(), output.shape.slice()) or
                            expected.layout.offset != output.layout.offset or
                            !std.mem.eql(
                                isize,
                                expected.layout.strides[0..output.shape.rank],
                                output.layout.strides[0..output.shape.rank],
                            ) or expected.storage_tensor != output.storage_tensor)
                        {
                            Memory.fail("lowered view metadata does not match its inferred alias");
                        }
                        if (output.dtype != inputs[0].dtype) {
                            Memory.fail("view output dtype does not match its input dtype");
                        }
                    },
                    .compute => |compute| {
                        const expected_shape = compute.inferShape(inputs, Memory.rank(capacity));
                        if (!std.mem.eql(usize, expected_shape.slice(), output.shape.slice())) {
                            Memory.fail("lowered operation output shape does not match its inferred shape");
                        }
                        const expected_dtype = compute.inferDtype(inputs);
                        if (output.dtype != expected_dtype) {
                            Memory.fail("lowered operation output dtype does not match its inferred dtype");
                        }
                    },
                }
            }
        }

        pub fn validate(comptime lowered_graph: Graph.Graph(capacity, Op)) type {
            check(lowered_graph);
            return struct {
                pub const graph = lowered_graph;

                pub fn View(comptime tensor_id: Tensor.Id) type {
                    const info = tensorInfo(tensor_id);
                    return Tensor.StaticView(
                        info.dtype.Scalar(),
                        info.shape.dims[0..info.shape.rank].*,
                        info.layout.strides[0..info.shape.rank].*,
                        info.layout.offset,
                    );
                }

                pub fn ConstView(comptime tensor_id: Tensor.Id) type {
                    const info = tensorInfo(tensor_id);
                    return Tensor.StaticConstView(
                        info.dtype.Scalar(),
                        info.shape.dims[0..info.shape.rank].*,
                        info.layout.strides[0..info.shape.rank].*,
                        info.layout.offset,
                    );
                }

                fn tensorInfo(comptime tensor_id: Tensor.Id) Graph.Graph(capacity, Op).TensorInfo {
                    if (tensor_id >= graph.tensor_ct) {
                        Memory.fail("tensor id is outside the validated graph");
                    }
                    return graph.tensors[tensor_id].?;
                }
            };
        }
    };
}

/// Validates optimizer output before lifetime analysis and executable generation.
/// Failures here indicate an invalid compiler rewrite or execution plan.
pub fn FinalValidation(comptime capacity: ?Graph.Capacity) type {
    return struct {
        pub fn check(executable: anytype) void {
            const size_scope = if (capacity == null) Memory.SizeScope.enter(executable.sizes()) else {};
            defer if (capacity == null) size_scope.leave();
            const Program = @TypeOf(executable);
            for (0..executable.node_ct) |node_id| {
                const node = executable.nodes[node_id].?;
                const Inputs = Memory.Array(Program.TensorInfo, if (capacity) |c| c.max_input_refs else null);
                var input_storage: Inputs = Memory.array(Program.TensorInfo, Memory.bound(capacity, "max_input_refs"), node.input_count, undefined);
                const inputs = input_storage[0..node.input_count];
                for (0..node.input_count) |input_index| {
                    const tensor_id = executable.input_refs[node.input_start + input_index].?;
                    inputs[input_index] = executable.tensors[tensor_id].?;
                }
                const Outputs = Memory.Array(Program.TensorInfo, if (capacity) |c| c.max_output_refs orelse c.max_tensors else null);
                var output_storage: Outputs = Memory.array(Program.TensorInfo, if (capacity) |c| c.max_output_refs orelse c.max_tensors else null, node.output_count, undefined);
                const outputs = output_storage[0..node.output_count];
                for (0..node.output_count) |output_index| {
                    const tensor_id = executable.output_refs[node.output_start + output_index].?;
                    outputs[output_index] = executable.tensors[tensor_id].?;
                }

                switch (node.op) {
                    .view => |view| {
                        requireOutputCount(node.output_count, 1);
                        validateView(view, inputs, outputs[0]);
                    },
                    .compute => |compute| switch (compute) {
                        .direct => |semantic| {
                            requireOutputCount(node.output_count, 1);
                            validateSemantic(semantic, inputs, outputs[0]);
                        },
                        .kernel => |kernel_plan| switch (kernel_plan) {
                            .map => |plan| validateMapPlan(plan, inputs, outputs),
                            .reduction => |plan| validateReductionPlan(plan, inputs, outputs),
                            .contraction => |plan| {
                                validateContractionPlan(plan, inputs, outputs);
                            },
                        },
                    },
                }
            }
        }

        pub fn validate(comptime executable: anytype) type {
            check(executable);
            return assumeValidated(executable);
        }

        /// Selection only changes a validated program's array capacities;
        /// active nodes, references, and tensor metadata are copied unchanged.
        pub fn assumeValidated(comptime executable: anytype) type {
            const Program = @TypeOf(executable);
            return struct {
                pub const graph = executable;

                pub fn View(comptime tensor_id: Tensor.Id) type {
                    const info = tensorInfo(tensor_id);
                    return Tensor.StaticView(
                        info.dtype.Scalar(),
                        info.shape.dims[0..info.shape.rank].*,
                        info.layout.strides[0..info.shape.rank].*,
                        info.layout.offset,
                    );
                }

                pub fn ConstView(comptime tensor_id: Tensor.Id) type {
                    const info = tensorInfo(tensor_id);
                    return Tensor.StaticConstView(
                        info.dtype.Scalar(),
                        info.shape.dims[0..info.shape.rank].*,
                        info.layout.strides[0..info.shape.rank].*,
                        info.layout.offset,
                    );
                }

                fn tensorInfo(comptime tensor_id: Tensor.Id) Program.TensorInfo {
                    if (tensor_id >= graph.tensor_ct) Memory.fail("tensor id is outside the final validated graph");
                    return graph.tensors[tensor_id].?;
                }
            };
        }

        fn validateView(view: Op.View, inputs: anytype, output: anytype) void {
            const expected = layout_ops.infer(view, inputs, output.shape, Memory.rank(capacity));
            if (!std.mem.eql(usize, expected.shape.slice(), output.shape.slice()) or
                expected.layout.offset != output.layout.offset or
                !std.mem.eql(isize, expected.layout.strides[0..output.shape.rank], output.layout.strides[0..output.shape.rank]) or
                expected.storage_tensor != output.storage_tensor)
            {
                Memory.fail("optimized view metadata does not match its inferred alias");
            }
            if (output.dtype != inputs[0].dtype) Memory.fail("optimized view output dtype does not match its input");
        }

        fn validateSemantic(compute: Op.Compute, inputs: anytype, output: anytype) void {
            const expected_shape = compute.inferShape(inputs, Memory.rank(capacity));
            if (!std.mem.eql(usize, expected_shape.slice(), output.shape.slice())) {
                Memory.fail("optimized operation output shape does not match semantic inference");
            }
            if (output.dtype != compute.inferDtype(inputs)) {
                Memory.fail("optimized operation output dtype does not match semantic inference");
            }
        }

        fn requireOutputCount(actual: usize, expected: usize) void {
            if (actual != expected) Memory.fail("executable operation has an invalid output count");
        }

        fn validateMapPlan(plan: Plan.MapPlan, inputs: anytype, outputs: anytype) void {
            if (plan.region.stores.len != outputs.len) Memory.fail("map stores must match invocation outputs");
            if (outputs.len != 1) Memory.fail("multi-store map execution is not implemented");
            const store = plan.region.stores[0];
            if (store.output != 0) Memory.fail("single-output map store must target output zero");
            if (!std.mem.eql(usize, plan.region.domain.shape, outputs[0].shape.slice())) {
                Memory.fail("map domain must match its output shape");
            }
            if (plan.region.loads.len != inputs.len) Memory.fail("map loads must match invocation inputs");
            for (plan.region.loads, 0..) |load, index| {
                if (load.input != index) Memory.fail("map loads must identify invocation inputs in order");
            }
            switch (plan.strategy) {
                .traversal => |traversal| {
                    const expression = switch (plan.region.body) {
                        .expression => |expression| expression,
                        .transfer, .expression_transfer => Memory.fail("map traversal requires an expression body"),
                    };
                    if (store.access != .logical) Memory.fail("expression map stores require logical access");
                    validateElementwiseProgram(expression, inputs, outputs[0]);
                    switch (store.value) {
                        .expression => |value| switch (value) {
                            .instruction => |index| if (index != expression.instructions.len - 1) {
                                Memory.fail("map executor requires its store to reference the final instruction");
                            },
                            .input, .accumulator => Memory.fail("map store must reference an expression instruction"),
                        },
                        .accumulator, .contraction, .transfer => {
                            Memory.fail("map executor requires its store to reference the final instruction");
                        },
                    }
                    if (traversal.vector_width == 0 or traversal.unroll == 0) {
                        Memory.fail("map traversal factors must be nonzero");
                    }
                    if (traversal.axis_order.len != outputs[0].shape.rank) {
                        Memory.fail("map traversal plan must order every output axis");
                    }
                    var seen: Memory.Array(bool, Memory.rank(capacity)) = Memory.array(bool, Memory.rank(capacity), Memory.sizes().max_rank, false);
                    for (traversal.axis_order) |axis| {
                        if (axis >= outputs[0].shape.rank or seen[axis]) Memory.fail("map axis order is invalid");
                        seen[axis] = true;
                    }
                    if (traversal.vector_axis) |axis| {
                        if (axis >= outputs[0].shape.rank) Memory.fail("map vector axis is outside the output rank");
                        if (traversal.axis_order[traversal.axis_order.len - 1] != axis) {
                            Memory.fail("map vector axis must be the innermost planned loop");
                        }
                        if (outputs[0].shape.at(axis) < traversal.vector_width or outputs[0].layout.strides[axis] != 1) {
                            Memory.fail("map vector axis must be contiguous and at least one vector wide");
                        }
                        for (inputs) |input| {
                            const leading_axes = outputs[0].shape.rank - input.shape.rank;
                            if (axis < leading_axes) continue;
                            const input_axis = axis - leading_axes;
                            if (input.shape.at(input_axis) == 1 and outputs[0].shape.at(axis) != 1) continue;
                            if (input.layout.strides[input_axis] != 1) {
                                Memory.fail("map vector inputs must be contiguous or broadcast on the vector axis");
                            }
                        }
                    } else if (traversal.vector_width != 1) {
                        Memory.fail("scalar map traversal plans must have vector width one");
                    }
                },
                .segmented => |segmented| {
                    const expression = switch (plan.region.body) {
                        .transfer => null,
                        .expression_transfer => |program| program,
                        .expression => Memory.fail("segmented maps require a transfer body"),
                    };
                    if (store.access != .segmented or store.value != .transfer) {
                        Memory.fail("segmented map stores are defined by their transfer segments");
                    }
                    validateSegmentedMap(segmented, expression, inputs, outputs);
                },
                .loop => |loop_plan| {
                    const expression: ?fusion.Program = switch (plan.region.body) {
                        .transfer => null,
                        .expression_transfer => |program| program,
                        .expression => Memory.fail("loop maps require a transfer body"),
                    };
                    if (store.access != .loop or store.value != .transfer) {
                        Memory.fail("loop map stores are defined by their loop plan");
                    }
                    if (loop_plan.axis >= outputs[0].shape.rank) Memory.fail("loop axis is outside the output rank");
                    if (loop_plan.iterations.len != outputs[0].shape.at(loop_plan.axis)) {
                        Memory.fail("loop iterations must match the loop-axis extent");
                    }
                    if (loop_plan.vector_width == 0) Memory.fail("loop vector width must be nonzero");
                    if (loop_plan.vector_width > 1 and loop_plan.axis != outputs[0].shape.rank - 1) {
                        Memory.fail("vector loop execution requires the innermost axis");
                    }
                    for (loop_plan.iterations) |iteration| {
                        if (iteration.offsets.len + 1 != outputs[0].shape.rank) {
                            Memory.fail("loop offsets must cover every non-loop axis");
                        }
                        switch (iteration.boundary) {
                            .wrap => {},
                            .redirect => |redirect| if (redirect >= loop_plan.iterations.len) {
                                Memory.fail("loop redirect is outside the loop-axis extent");
                            },
                        }
                    }
                    if (expression) |program| {
                        validateElementwiseProgramForShape(program, inputs, plan.region.domain.shape, outputs[0].dtype);
                        validateExpressionResult(program, loop_plan.value, inputs, outputs[0].dtype);
                    } else switch (loop_plan.value) {
                        .input => |index| {
                            if (index >= inputs.len or inputs[index].dtype != outputs[0].dtype) {
                                Memory.fail("loop transfer input must match its output dtype");
                            }
                        },
                        .instruction, .accumulator => Memory.fail("loop transfer must reference an input"),
                    }
                },
            }
        }

        fn validateSegmentedMap(
            plan: Plan.MapPlan.SegmentedPlan,
            expression: ?fusion.Program,
            inputs: anytype,
            outputs: anytype,
        ) void {
            requireOutputCount(outputs.len, 1);
            if (plan.segments.len == 0) Memory.fail("segmented map plan requires at least one segment");
            if (plan.vector_width == 0) Memory.fail("segmented map vector width must be nonzero");
            const output = outputs[0];
            const used_inputs: ?[]const bool = if (expression) |program| Cost.inputUsage(program, inputs.len) else null;
            if (expression) |program| validateElementwiseProgramTypes(program, inputs, output.dtype);
            var written_elements: usize = 0;
            var last_expression_shape: ?[Plan.MapPlan.SegmentedPlan.max_rank]usize = null;
            var last_expression_rank: usize = 0;
            for (plan.segments) |segment| {
                if (segment.rank != output.shape.rank) Memory.fail("remap segment rank must match its output");
                var destination_max: isize = @intCast(segment.destination_offset);
                for (0..segment.rank) |axis| {
                    const extent = segment.extents[axis];
                    if (extent == 0) Memory.fail("remap segment extents must be nonzero");
                    const distance: isize = @intCast(extent - 1);
                    const destination_delta = distance * segment.destination_strides[axis];
                    if (destination_delta < 0 and destination_max + destination_delta < 0) Memory.fail("remap destination geometry is outside storage");
                    destination_max += @max(destination_delta, 0);
                }
                const destination_bounds = viewBounds(output);
                if (segment.destination_offset < destination_bounds.minimum or destination_max > destination_bounds.maximum) {
                    Memory.fail("remap destination geometry is outside its output view");
                }
                if (segment.expression_value) |value| {
                    const program = expression orelse Memory.fail("expression segment requires an expression body");
                    const shape = segment.expression_shape[0..segment.expression_rank];
                    if (last_expression_shape == null or
                        last_expression_rank != shape.len or
                        !std.mem.eql(usize, last_expression_shape.?[0..last_expression_rank], shape))
                    {
                        validateElementwiseInputsForShape(used_inputs.?, inputs, shape);
                        last_expression_shape = segment.expression_shape;
                        last_expression_rank = shape.len;
                    }
                    validateExpressionResult(program, value, inputs, output.dtype);
                    var expression_max: isize = @intCast(segment.expression_offset);
                    for (0..segment.rank) |axis| {
                        const delta = @as(isize, @intCast(segment.extents[axis] - 1)) * segment.expression_strides[axis];
                        if (delta < 0 and expression_max + delta < 0) Memory.fail("composed expression access is outside its domain");
                        expression_max += @max(delta, 0);
                    }
                    var expression_elements: usize = 1;
                    for (shape) |extent| expression_elements *= extent;
                    if (expression_max >= expression_elements) Memory.fail("composed expression access is outside its domain");
                } else {
                    if (segment.input >= inputs.len) Memory.fail("remap segment refers to an unknown input");
                    if (inputs[segment.input].dtype != output.dtype) Memory.fail("remap input and output dtypes must match");
                    var source_max: isize = @intCast(segment.source_offset);
                    for (0..segment.rank) |axis| {
                        const delta = @as(isize, @intCast(segment.extents[axis] - 1)) * segment.source_strides[axis];
                        if (delta < 0 and source_max + delta < 0) Memory.fail("remap source geometry is outside storage");
                        source_max += @max(delta, 0);
                    }
                    const source_bounds = viewBounds(inputs[segment.input]);
                    if (segment.source_offset < source_bounds.minimum or source_max > source_bounds.maximum) {
                        Memory.fail("remap source geometry is outside its input view");
                    }
                }
                written_elements += segment.elementCount();
            }
            if (written_elements != output.shape.elementCount()) {
                Memory.fail("remap segments must cover the output exactly once");
            }
        }

        fn validateContractionPlan(plan: Plan.ContractionPlan, inputs: anytype, outputs: anytype) void {
            requireOutputCount(outputs.len, 1);
            if (inputs.len != 2) Memory.fail("contraction plan requires two inputs");
            if (plan.region.loads.len != inputs.len) Memory.fail("contraction loads must match invocation inputs");
            for (plan.region.loads, 0..) |load, index| {
                if (load.input != index or load.access != .logical) {
                    Memory.fail("contraction loads must identify logical invocation inputs in order");
                }
            }
            if (plan.region.stores.len != 1) Memory.fail("contraction plan requires one store");
            const store = plan.region.stores[0];
            if (store.output != 0 or store.access != .logical or store.value != .contraction) {
                Memory.fail("contraction result must store directly to output zero");
            }
            if (!std.mem.eql(usize, plan.region.domain.shape, outputs[0].shape.slice())) {
                Memory.fail("contraction domain must match its output shape");
            }
            validateSemantic(.matmul, inputs, outputs[0]);
            matmul.validate(plan, inputs[0], inputs[1], outputs[0]);
        }

        fn viewBounds(info: anytype) struct { minimum: usize, maximum: isize } {
            var minimum: isize = @intCast(info.layout.offset);
            var maximum: isize = @intCast(info.layout.offset);
            for (info.shape.slice(), info.layout.strides[0..info.shape.rank]) |extent, stride| {
                const delta = @as(isize, @intCast(extent - 1)) * stride;
                minimum += @min(delta, 0);
                maximum += @max(delta, 0);
            }
            if (minimum < 0) Memory.fail("tensor view addresses storage before its origin");
            return .{ .minimum = @intCast(minimum), .maximum = maximum };
        }

        fn validateReductionPlan(plan: Plan.ReductionPlan, inputs: anytype, outputs: anytype) void {
            const region = plan.region;
            const traversal_plan = plan.traversal_plan;
            const rank = region.domain.shape.len;

            if (outputs.len == 0) Memory.fail("reduction plan requires an output");
            if (plan.region.stores.len != outputs.len) Memory.fail("reduction stores must match invocation outputs");
            if (plan.region.accumulators.len == 0) Memory.fail("reduction plan requires an accumulator");
            if (region.loads.len != inputs.len) Memory.fail("reduction loads must match invocation inputs");
            for (region.loads, 0..) |load, index| {
                if (load.input != index or load.access != .logical) {
                    Memory.fail("reduction loads must identify logical invocation inputs in order");
                }
            }
            if (rank > 64 or region.reduction_axes == 0 or
                (rank < 64 and region.reduction_axes >= (@as(u64, 1) << @intCast(rank))))
            {
                Memory.fail("reduction plan axes are outside its domain rank");
            }
            for (region.domain.shape) |extent| {
                if (extent == 0) Memory.fail("reduction domain extents must be nonzero");
            }

            const dtype = outputs[0].dtype;
            if (dtype.kind() == .boolean) Memory.fail("reduction plans require a numeric dtype");
            for (inputs) |input| {
                if (input.dtype != dtype and input.dtype != .bool) Memory.fail("reduction expression inputs must be numeric values or boolean predicates");
                if (!broadcastsToShape(input, region.domain.shape)) {
                    Memory.fail("reduction expression input does not broadcast to the reduction domain");
                }
            }
            for (outputs) |output| {
                if (output.dtype != dtype) Memory.fail("reduction outputs must have matching dtypes");
                if (!isReductionOutputShape(region.domain.shape, region.reduction_axes, region.keep_dims, output)) {
                    Memory.fail("reduction output shape does not match its domain and axes");
                }
            }

            validateReductionExpressions(region.expressions, inputs);

            for (region.accumulators) |accumulator| {
                validateReductionValueRef(
                    accumulator.update,
                    inputs.len,
                    region.expressions.instructions.len,
                    0,
                );
                validateReductionReferenceDtype(accumulator.update, region.expressions, inputs, dtype);
                switch (accumulator.selection) {
                    .none => {},
                    .masked => |mask| validateReductionPredicate(mask.condition, region.expressions, inputs),
                }
                if (accumulator.finalize == .mean and dtype.kind() != .float) {
                    Memory.fail("mean reduction finalization requires a floating-point dtype");
                }
            }

            const stored_outputs = Memory.alloc(bool, outputs.len);
            @memset(stored_outputs, false);
            const stored_accumulators = Memory.alloc(bool, region.accumulators.len);
            @memset(stored_accumulators, false);
            for (region.stores) |store| {
                if (store.output >= outputs.len) Memory.fail("reduction store refers to an unknown output");
                if (stored_outputs[store.output]) Memory.fail("reduction output has more than one store");
                stored_outputs[store.output] = true;
                if (store.access != .logical) Memory.fail("reduction stores require logical access");
                const accumulator_index = switch (store.value) {
                    .accumulator => |index| index,
                    .expression, .contraction, .transfer => Memory.fail("reduction stores must refer to accumulators"),
                };
                if (accumulator_index >= region.accumulators.len) {
                    Memory.fail("reduction store refers to an unknown accumulator");
                }
                stored_accumulators[accumulator_index] = true;
            }
            for (stored_outputs) |stored| {
                if (!stored) Memory.fail("reduction output is missing a store");
            }
            for (stored_accumulators) |stored| {
                if (!stored) Memory.fail("reduction plan contains an unused accumulator");
            }

            if (traversal_plan.vector_width == 0 or traversal_plan.accumulator_lanes == 0 or traversal_plan.unroll == 0) {
                Memory.fail("reduction traversal factors must be nonzero");
            }
            if (traversal_plan.vector_axis == null and traversal_plan.vector_width != 1) {
                Memory.fail("a scalar reduction traversal plan must have vector width one");
            }
            if (traversal_plan.vector_axis) |axis| {
                if (axis >= rank) Memory.fail("reduction vector axis is outside the domain rank");
                if (region.reduction_axes & (@as(u64, 1) << @intCast(axis)) == 0) {
                    Memory.fail("reduction vector axis must be a reduced axis");
                }
                if (region.domain.shape[axis] < traversal_plan.vector_width) {
                    Memory.fail("reduction vector axis is shorter than its vector width");
                }
                for (inputs) |input| {
                    if (!supportsReductionVectorAxis(input, region.domain.shape, axis)) {
                        Memory.fail("reduction input is neither contiguous nor broadcast on its vector axis");
                    }
                }
            }
            validateReductionAxisOrder(
                rank,
                region.reduction_axes,
                traversal_plan.outer_axis_order,
                traversal_plan.reduction_axis_order,
            );
        }

        fn supportsReductionVectorAxis(input: anytype, domain_shape: []const usize, axis: usize) bool {
            const leading_axes = domain_shape.len - input.shape.rank;
            if (axis < leading_axes) return true;
            const input_axis = axis - leading_axes;
            if (input.shape.at(input_axis) == 1 and domain_shape[axis] != 1) return true;
            return input.layout.strides[input_axis] == 1;
        }

        fn validateReductionExpressions(
            program: fusion.Program,
            inputs: anytype,
        ) void {
            for (program.instructions, 0..) |instruction, instruction_index| {
                var operand_dtypes: [3]@import("../storage/dtype.zig").Dtype = undefined;
                for (instruction.args[0..instruction.operation.arity()], 0..) |reference, operand_index| {
                    validateReductionValueRef(reference, inputs.len, instruction_index, 0);
                    operand_dtypes[operand_index] = reductionReferenceDtype(reference, program, inputs);
                }
                if (!instruction.operation.acceptsOperands(operand_dtypes[0..instruction.operation.arity()]) or
                    instruction.dtype != instruction.operation.inferDtype(operand_dtypes[0..instruction.operation.arity()]))
                {
                    Memory.fail("reduction expression instruction has invalid operand or result dtypes");
                }
            }
        }

        fn reductionReferenceDtype(reference: fusion.Program.ValueRef, program: fusion.Program, inputs: anytype) @import("../storage/dtype.zig").Dtype {
            return switch (reference) {
                .input => |index| inputs[index].dtype,
                .instruction => |index| program.instructions[index].dtype,
                .accumulator => Memory.fail("reduction expressions cannot read accumulators"),
            };
        }

        fn validateReductionReferenceDtype(reference: fusion.Program.ValueRef, program: fusion.Program, inputs: anytype, dtype: @import("../storage/dtype.zig").Dtype) void {
            validateReductionValueRef(reference, inputs.len, program.instructions.len, 0);
            if (reductionReferenceDtype(reference, program, inputs) != dtype) Memory.fail("reduction update dtype must match the output dtype");
        }

        fn validateReductionPredicate(reference: fusion.Program.ValueRef, program: fusion.Program, inputs: anytype) void {
            validateReductionValueRef(reference, inputs.len, program.instructions.len, 0);
            if (reductionReferenceDtype(reference, program, inputs) != .bool) Memory.fail("reduction selection condition must be boolean");
        }

        fn validateReductionValueRef(
            reference: fusion.Program.ValueRef,
            input_count: usize,
            instruction_limit: usize,
            accumulator_count: usize,
        ) void {
            switch (reference) {
                .input => |index| if (index >= input_count) {
                    Memory.fail("reduction expression refers to an unknown input");
                },
                .instruction => |index| if (index >= instruction_limit) {
                    Memory.fail("reduction expression must refer only to prior instructions");
                },
                .accumulator => |index| if (index >= accumulator_count) {
                    Memory.fail("reduction expression cannot read an accumulator at this stage");
                },
            }
        }

        fn validateReductionAxisOrder(
            rank: usize,
            reduction_axes: u64,
            outer_order: []const u8,
            reduction_order: []const u8,
        ) void {
            if (outer_order.len + reduction_order.len != rank) {
                Memory.fail("reduction traversal axes must partition the domain");
            }
            const seen = Memory.alloc(bool, rank);
            @memset(seen, false);
            for (outer_order) |axis| {
                if (axis >= rank or seen[axis]) Memory.fail("reduction outer-axis order is invalid");
                if (reduction_axes & (@as(u64, 1) << @intCast(axis)) != 0) {
                    Memory.fail("reduction outer-axis order contains a reduced axis");
                }
                seen[axis] = true;
            }
            for (reduction_order) |axis| {
                if (axis >= rank or seen[axis]) Memory.fail("reduction axis order is invalid");
                if (reduction_axes & (@as(u64, 1) << @intCast(axis)) == 0) {
                    Memory.fail("reduction axis order contains a retained axis");
                }
                seen[axis] = true;
            }
        }

        fn isReductionOutputShape(
            domain_shape: []const usize,
            reduction_axes: u64,
            keep_dims: bool,
            output: anytype,
        ) bool {
            const expected_rank = if (keep_dims) domain_shape.len else domain_shape.len - @popCount(reduction_axes);
            if (output.shape.rank != expected_rank) return false;
            var output_axis: usize = 0;
            for (domain_shape, 0..) |extent, domain_axis| {
                const reduced = reduction_axes & (@as(u64, 1) << @intCast(domain_axis)) != 0;
                if (reduced and !keep_dims) continue;
                const expected_extent: usize = if (reduced) 1 else extent;
                if (output.shape.at(output_axis) != expected_extent) return false;
                output_axis += 1;
            }
            return true;
        }

        fn broadcastsToShape(input: anytype, shape: []const usize) bool {
            if (input.shape.rank > shape.len) return false;
            for (0..input.shape.rank) |axis_from_end| {
                const input_extent = input.shape.at(input.shape.rank - 1 - axis_from_end);
                const output_extent = shape[shape.len - 1 - axis_from_end];
                if (input_extent != 1 and input_extent != output_extent) return false;
            }
            return true;
        }

        fn validateElementwiseProgram(program: fusion.Program, inputs: anytype, output: anytype) void {
            validateElementwiseProgramForShape(program, inputs, output.shape.slice(), output.dtype);
        }

        fn validateElementwiseProgramForShape(
            program: fusion.Program,
            inputs: anytype,
            shape: []const usize,
            output_dtype: @import("../storage/dtype.zig").Dtype,
        ) void {
            const used_inputs = Cost.inputUsage(program, inputs.len);
            validateElementwiseInputsForShape(used_inputs, inputs, shape);
            validateElementwiseProgramTypes(program, inputs, output_dtype);
        }

        fn validateElementwiseInputsForShape(
            used_inputs: []const bool,
            inputs: anytype,
            shape: []const usize,
        ) void {
            for (inputs, 0..) |input, input_index| {
                if (!used_inputs[input_index]) continue;
                if (!broadcastsToShape(input, shape)) Memory.fail("fused elementwise input does not broadcast to its output shape");
            }
        }

        fn validateElementwiseProgramTypes(
            program: fusion.Program,
            inputs: anytype,
            output_dtype: @import("../storage/dtype.zig").Dtype,
        ) void {
            if (program.instructions.len == 0) Memory.fail("fused elementwise program must contain an instruction");
            for (program.instructions, 0..) |instruction, instruction_index| {
                var operand_dtypes: [3]@import("../storage/dtype.zig").Dtype = undefined;
                for (instruction.args[0..instruction.operation.arity()], 0..) |reference, operand_index| {
                    switch (reference) {
                        .input => |input_index| {
                            if (input_index >= inputs.len) {
                                Memory.fail("fused elementwise instruction refers to an unknown input");
                            }
                            operand_dtypes[operand_index] = inputs[input_index].dtype;
                        },
                        .instruction => |prior| {
                            if (prior >= instruction_index) {
                                Memory.fail("fused elementwise instruction must refer only to prior instructions");
                            }
                            operand_dtypes[operand_index] = program.instructions[prior].dtype;
                        },
                        .accumulator => Memory.fail("map expressions cannot refer to accumulators"),
                    }
                }
                if (!instruction.operation.acceptsOperands(operand_dtypes[0..instruction.operation.arity()])) {
                    Memory.fail("fused pointwise instruction has invalid operand dtypes");
                }
                if (instruction.dtype != instruction.operation.inferDtype(operand_dtypes[0..instruction.operation.arity()])) {
                    Memory.fail("fused pointwise instruction result dtype is invalid");
                }
            }
            if (program.instructions[program.instructions.len - 1].dtype != output_dtype) {
                Memory.fail("fused pointwise program result dtype does not match its output");
            }
        }

        fn validateExpressionResult(
            program: fusion.Program,
            value: fusion.Program.ValueRef,
            inputs: anytype,
            output_dtype: @import("../storage/dtype.zig").Dtype,
        ) void {
            const dtype = switch (value) {
                .input => |index| if (index < inputs.len) inputs[index].dtype else Memory.fail("expression result refers to an unknown input"),
                .instruction => |index| if (index < program.instructions.len) program.instructions[index].dtype else Memory.fail("expression result refers to an unknown instruction"),
                .accumulator => Memory.fail("map expressions cannot refer to accumulators"),
            };
            if (dtype != output_dtype) Memory.fail("composed expression result dtype does not match its output");
        }
    };
}
