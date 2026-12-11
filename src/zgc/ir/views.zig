//! Static tensor views derived solely from finalized executable metadata.
const Tensor = @import("../core/tensor.zig");

pub fn Views(comptime program: anytype) type {
    return struct {
        pub fn View(comptime tensor_id: Tensor.Id) type {
            const info = tensorInfo(tensor_id);
            return Tensor.StaticView(info.dtype.Scalar(), info.shape.slice().*, info.layout.strides[0..info.shape.rank].*, info.layout.offset);
        }

        pub fn ConstView(comptime tensor_id: Tensor.Id) type {
            const info = tensorInfo(tensor_id);
            return Tensor.StaticConstView(info.dtype.Scalar(), info.shape.slice().*, info.layout.strides[0..info.shape.rank].*, info.layout.offset);
        }

        fn tensorInfo(comptime id: Tensor.Id) @TypeOf(program).TensorInfo {
            if (id >= program.tensor_ct) @compileError("tensor id is outside the executable plan");
            return program.tensors[id].?;
        }
    };
}
