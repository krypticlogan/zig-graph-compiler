const Memory = @import("../memory.zig");
const builtin = @import("builtin");
const Elementwise = @import("../../operations/elementwise.zig");
pub const Expression = @import("../optimization/fusion/expression.zig").Program;

pub const ExpressionFacts = struct {
    peak_live_values: usize,
    max_arity: usize,
};

pub const ExpressionSummary = struct {
    facts: ExpressionFacts,
    operation_work: u128,
    used_inputs: []const bool,

    pub fn usesInput(self: @This(), index: usize) bool {
        return self.used_inputs[index];
    }
};

pub fn inputUsage(expression: Expression, input_count: usize) []const bool {
    const used = Memory.alloc(bool, input_count);
    @memset(used, false);
    for (expression.instructions) |instruction| {
        for (instruction.args[0..instruction.operation.arity()]) |reference| {
            if (reference == .input) {
                if (reference.input >= input_count) Memory.fail("expression refers to an unknown input");
                used[reference.input] = true;
            }
        }
    }
    return Memory.copy(bool, used);
}

/// Facts independent of the segment or traversal that executes an expression.
pub fn summarize(expression: Expression, input_count: usize) ExpressionSummary {
    const result = analyze(expression, input_count, true);
    const frozen = Memory.copy(bool, result.used_inputs);
    return .{
        .facts = result.facts,
        .operation_work = @max(result.operation_work, 1),
        .used_inputs = frozen,
    };
}

/// Count simultaneously live expression results in the unrolled kernel body.
/// Values with no instruction consumer are treated as live through the store.
pub fn peakLiveValues(expression: Expression) usize {
    return expressionFacts(expression).peak_live_values;
}

pub fn expressionFacts(expression: Expression) ExpressionFacts {
    return analyze(expression, 0, false).facts;
}

fn AnalysisResult() type {
    return struct {
        facts: ExpressionFacts,
        operation_work: u128,
        used_inputs: []const bool,
    };
}

fn analyze(expression: Expression, input_count: usize, include_inputs: bool) AnalysisResult() {
    const count = expression.instructions.len;
    const last_use = Memory.alloc(usize, count);
    const has_consumer = Memory.alloc(bool, count);
    @memset(has_consumer, false);
    const used_inputs = Memory.alloc(bool, input_count);
    @memset(used_inputs, false);
    var operation_work: u128 = 0;
    var max_arity: usize = 0;
    for (0..count) |index| last_use[index] = index;

    for (expression.instructions, 0..) |instruction, user| {
        const arity = instruction.operation.arity();
        max_arity = @max(max_arity, arity);
        if (include_inputs) operation_work += operationWork(instruction.operation);
        for (instruction.args[0..arity]) |reference| {
            switch (reference) {
                .input => |index| if (include_inputs) {
                    if (index >= input_count) Memory.fail("expression refers to an unknown input");
                    used_inputs[index] = true;
                },
                .instruction => |producer| {
                    has_consumer[producer] = true;
                    last_use[producer] = @max(last_use[producer], user);
                },
                .accumulator => {},
            }
        }
    }
    for (has_consumer, 0..) |used, index| {
        if (!used) last_use[index] = count;
    }

    const ends = Memory.alloc(usize, count + 1);
    @memset(ends, 0);
    for (last_use) |last| ends[last] += 1;
    var peak: usize = 0;
    var live: usize = 0;
    for (0..count) |current| {
        live += 1;
        peak = @max(peak, live);
        live -= ends[current];
    }
    return .{
        .facts = .{ .peak_live_values = peak, .max_arity = max_arity },
        .operation_work = operation_work,
        .used_inputs = used_inputs,
    };
}

pub fn operationWork(operation: Elementwise.Operation) u128 {
    return switch (operation) {
        .div, .reciprocal, .sqrt => 4,
        .exp, .log => 8,
        else => 1,
    };
}

/// Conservative architectural register budget. This is a cost threshold,
/// not a promise about the register allocator's exact assignment.
pub fn registerBudget(vector_width: usize) usize {
    if (vector_width <= 1) return 24;
    return switch (builtin.target.cpu.arch) {
        .aarch64 => 32,
        .x86_64 => 16,
        else => 16,
    };
}

pub fn registerPressureWork(iterations: u128, vector_width: usize, demand: usize) u128 {
    const budget = registerBudget(vector_width);
    if (demand <= budget) return 0;
    const excess = demand - budget;
    // One spill creates both a store and a later load. Vector spills move a
    // wider value, so account for their lane width as well.
    return iterations * excess * (2 + @as(u128, @max(vector_width, 1)) / 4);
}
