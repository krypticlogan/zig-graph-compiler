//! Backend adapter consuming executable ZGIR
const zgc = @import("zgc");
const program = @import("graph").program;
pub const Executable = zgc.materialize(zgc.executable_zgir.SourceKey(program), program);
