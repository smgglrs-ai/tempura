//! sm_120 PTX kernel: f16 -> f32 element cast (#57 rung 2b).
//!
//! The cutile `cutile_cast_f16_f32` twin has a latent DSL-level bug
//! ("Expected cuda_tile_ty for load_view_tko return type") on its first
//! ever execution -- the p24 swap path never ran it. This kernel is the
//! transparent replacement: one u32 (two f16 bits) per thread, two
//! `cvt.rn.f32.f16`, one v2.f32 store. Grid-stride-free: exactly
//! ceil(npairs / 256) blocks, 256 threads, bounds-checked.
//!
//! Targets sm_120 (no arch-specific features).

pub const ENTRY: &str = "marlin_cast_f16_f32";
pub const ENTRY_F32_F16: &str = "marlin_cast_f32_f16";
pub const MIN_CC: u32 = 1200;

pub const PTX: &str = r#"
.version 8.7
.target sm_120
.address_size 64
.visible .entry marlin_cast_f16_f32(.param .u64 srcp, .param .u64 dstp, .param .u32 npairs)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<4>;
    .reg .b16 %hs<4>;
    ld.param.u64 %rd1, [srcp];
    ld.param.u64 %rd2, [dstp];
    ld.param.u32 %r1, [npairs];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r2, %r3;
    add.u32 %r5, %r5, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd3, %rd3, %rd1;
    ld.global.u32 %r0, [%rd3];
    mov.b32 {%hs1, %hs2}, %r0;
    cvt.f32.f16 %f1, %hs1;
    cvt.f32.f16 %f2, %hs2;
    mul.wide.u32 %rd4, %r5, 8;
    add.u64 %rd4, %rd4, %rd2;
    st.global.v2.f32 [%rd4], {%f1, %f2};
DONE:
    ret;
}
.visible .entry marlin_cast_f32_f16(.param .u64 srcp, .param .u64 dstp, .param .u32 row_pairs, .param .u32 nrows, .param .u32 src_stride)
{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .b16 %h1, %h2;
    ld.param.u64 %rd1, [srcp];
    ld.param.u64 %rd2, [dstp];
    ld.param.u32 %r1, [row_pairs];
    ld.param.u32 %r2, [nrows];
    ld.param.u32 %r3, [src_stride];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mul.lo.u32 %r7, %r4, %r5;
    add.u32 %r7, %r7, %r6;
    // r = gid / row_pairs ; c = gid % row_pairs
    mov.u32 %r8, %r7;
    div.u32 %r9, %r8, %r1;
    rem.u32 %r10, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r2;
    @%p1 bra DONE2;
    // src byte offset = (r * src_stride + c*2) * 4
    mul.lo.u32 %r11, %r9, %r3;
    add.u32 %r11, %r11, %r10;
    add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd3, %rd3, %rd1;
    ld.global.v2.f32 {%f1, %f2}, [%rd3];
    // dst byte offset = (r * row_pairs + c) * 4 (contiguous k rows)
    mul.lo.u32 %r0, %r9, %r1;
    add.u32 %r0, %r0, %r10;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd4, %rd4, %rd2;
    cvt.rn.f16.f32 %h1, %f1;
    cvt.rn.f16.f32 %h2, %f2;
    mov.b32 %r0, {%h1, %h2};
    st.global.u32 [%rd4], %r0;
DONE2:
    ret;
}
"#;
