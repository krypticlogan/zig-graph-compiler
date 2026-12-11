const Memory = @import("../compiler/memory.zig");
/// Half-open execution interval for one tensor's backing storage.
/// A null end marks storage that must remain reserved for the runtime lifetime.
pub const Lifetime = struct {
    begin_node: usize,
    end_node_exclusive: ?usize,

    pub fn isPersistent(lifetime: Lifetime) bool {
        return lifetime.end_node_exclusive == null;
    }
};

pub fn Set(comptime tensor_count: ?usize) type {
    return struct {
        tensor_lifetimes: Memory.Array(Lifetime, tensor_count),
    };
}
