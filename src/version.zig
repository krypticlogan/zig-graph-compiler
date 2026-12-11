const std = @import("std");

pub const string = "0.2.0";
pub const current = std.SemanticVersion.parse(string) catch unreachable;
