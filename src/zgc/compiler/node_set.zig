//! Fixed-capacity membership mask. Iteration visits set IDs only, in ID order.
const Memory = @import("memory.zig");
pub fn Set(comptime capacity: ?usize) type {
    return struct {
        const Self = @This();
        words: if (capacity) |n| [(n + 63) / 64]u64 else []u64 = if (capacity != null) @splat(0) else &.{},

        pub fn init(ids: []const usize) Self {
            var result: Self = Memory.init(Self);
            for (ids) |id| result.set(id);
            return result;
        }

        pub fn isSet(self: *const Self, id: usize) bool {
            if (id / 64 >= self.words.len) return false;
            return self.words[id / 64] & (@as(u64, 1) << @as(u6, @intCast(id % 64))) != 0;
        }

        pub fn set(self: *Self, id: usize) void {
            if (capacity == null) {
                const words = Memory.alloc(u64, @max(self.words.len, id / 64 + 1));
                @memset(words, 0);
                @memcpy(words[0..self.words.len], self.words);
                self.words = words;
            }
            self.words[id / 64] |= @as(u64, 1) << @as(u6, @intCast(id % 64));
        }

        pub fn intersects(self: *const Self, other: *const Self) bool {
            for (self.words[0..@min(self.words.len, other.words.len)], other.words[0..@min(self.words.len, other.words.len)]) |lhs, rhs| if (lhs & rhs != 0) return true;
            return false;
        }

        pub fn containsAll(self: *const Self, other: *const Self) bool {
            for (other.words, 0..) |word, i| if (word & ~(if (i < self.words.len) self.words[i] else @as(u64, 0)) != 0) return false;
            return true;
        }
        pub fn include(self: *Self, other: *const Self) void {
            if (capacity == null) {
                const words = Memory.alloc(u64, @max(self.words.len, other.words.len));
                @memset(words, 0);
                @memcpy(words[0..self.words.len], self.words);
                self.words = words;
            }
            for (other.words, 0..) |word, i| self.words[i] |= word;
        }
        pub fn eql(self: *const Self, other: *const Self) bool {
            return self.containsAll(other) and other.containsAll(self);
        }
        pub fn iterator(self: *const Self) Iterator {
            return .{ .source = self };
        }

        pub const Iterator = struct {
            source: *const Self,
            word: usize = 0,
            pending: u64 = 0,
            pub fn next(it: *Iterator) ?usize {
                if (comptime capacity != null and capacity.? == 0) return null;
                while (it.pending == 0) {
                    if (it.word == it.source.words.len) return null;
                    it.pending = it.source.words[it.word];
                    it.word += 1;
                }
                const bit = @ctz(it.pending);
                it.pending &= it.pending - 1;
                return (it.word - 1) * 64 + bit;
            }
        };
    };
}
