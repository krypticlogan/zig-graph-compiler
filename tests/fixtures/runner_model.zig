const Sources = enum(usize) { input };
pub fn define(builder: anytype) void {
    const builder_sources = builder.sources(Sources);
    const input = builder_sources.input(.input, .f32, &.{4});
    builder.output(builder.relu(input));
}
