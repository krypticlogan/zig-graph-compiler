//! Shared geometry for benchmark frontends and direct implementations.

pub const Contraction = struct {
    pub const m = 64;
    pub const k = 64;
    pub const n = 64;
};

pub const Reduction = struct {
    pub const rows = 256;
    pub const columns = 256;
};

pub const Fusion = struct {
    pub const rows = 256;
    pub const columns = 256;
};

pub const Dense = struct {
    pub const batch_size = 32;
    pub const input_width = 128;
    pub const hidden_width = 64;
    pub const output_width = 10;
};

pub const Lbm = struct {
    pub const H = 180;
    pub const W = 320;
};

pub const Conway = struct {
    pub const width = 120;
    pub const height = 88;
};
