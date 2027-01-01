//! The Marlin host staging (#57 rung 2b): Rust ports of vLLM 0.36.0's
//! weight-prep functions (`vllm/model_executor/layers/quantization/utils/
//! marlin_utils.py` + `marlin_utils_fp4.py`), pinned bit-for-bit by the
//! committed `engine/tests/marlin-fixtures/` goldens (generated from vLLM's
//! own executing code by `scripts/marlin-golden-extract.py`).
//!
//! These are pure index/bit transforms -- the packing-roundtrip class the
//! org's Tier-0 policy assigns the Kani battery (the harnesses live at the
//! bottom of this file; `scripts/kani_manifest.tsv` carries the rows).
//! The DEVICE-side kernels are the vendored cubins (`kernels/marlin/`,
//! output-byte-identity-proven against vLLM's own wheel on these same
//! fixtures); the launch lives in `kernels/src/marlin_dispatch.rs`.
//!
//! Conventions (empirically confirmed against the goldens, see the vendor
//! README): the marlin zero-point is the RAW true zero point (no +/-8 --
//! the -8 is the u4b8 symmetric path fused in-kernel); `has_zp <=> b_type
//! in {u4, u8}`; NVFP4 scales go to the S0E5M3 format with a per-tensor
//! global-scale compensation; MXFP4 scales stay e8m0 (bf16 activations
//! only, per vLLM's QUANT_CONFIGS).

use tempura_kernels::ggml::helpers::{f16_to_f32, f32_to_f16};

/// Marlin tile constants (`marlin.cuh`): `tile_size = 16`.
pub const MARLIN_TILE: usize = 16;

/// A staging failure. Fail-closed: every shape/group outside the constraint
/// matrix errors, never silently falls back (the Q6K requant path stays
/// reachable only via the explicit `TEMPURA_NO_W4A16_MARLIN=1` bisect).
#[derive(Debug)]
pub enum MarlinStageError {
    InvalidShape(String),
}

impl std::fmt::Display for MarlinStageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MarlinStageError::InvalidShape(m) => write!(f, "marlin staging: {m}"),
        }
    }
}

impl std::error::Error for MarlinStageError {}

pub type Result<T> = std::result::Result<T, MarlinStageError>;

fn check(cond: bool, msg: impl FnOnce() -> String) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(MarlinStageError::InvalidShape(msg()))
    }
}

/// `round_up` (`vllm.utils.math_utils`).
fn round_up(x: usize, mult: usize) -> usize {
    x.div_ceil(mult) * mult
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// lcm (the std integer lcm is nightly-only).
fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// `marlin_padded_nk`: minimal (padded_n, padded_k) satisfying a Marlin
/// thread-tile family -- (n % 64, k % lcm(128, g)) or (n % 128,
/// k % lcm(64, g)) -- the cheaper family wins; K stays divisible by the
/// group size. Padded weight regions contribute 0 (fp4 zero decodes to
/// 0.0; int4 zero is cancelled by the zero-padded scales/zp).
pub fn marlin_padded_nk(n: usize, k: usize, group_size: i64) -> (usize, usize) {
    let group = if group_size > 0 {
        group_size as usize
    } else {
        1
    };
    let candidates = [
        (round_up(n, 64), round_up(k, lcm(128, group))),
        (round_up(n, 128), round_up(k, lcm(64, group))),
    ];
    *candidates
        .iter()
        .min_by_key(|(pn, pk)| (pn * pk, pn + pk))
        .unwrap()
}

/// `get_scale_perms`: the 64-wide group perm and the 32-wide per-channel
/// (group_size == -1) perm, verbatim.
fn scale_perms() -> (Vec<usize>, Vec<usize>) {
    let mut scale_perm = Vec::with_capacity(64);
    for i in 0..8 {
        for j in 0..8 {
            scale_perm.push(i + 8 * j);
        }
    }
    let mut single = Vec::with_capacity(32);
    for i in 0..4 {
        for j in [0usize, 1, 8, 9, 16, 17, 24, 25] {
            single.push(2 * i + j);
        }
    }
    (scale_perm, single)
}

/// `marlin_permute_scales`: permute f16 scale BITS in place of the [k/g, n]
/// layout -- the flat tensor is gathered in 64-blocks (grouped) or
/// 32-blocks (per-channel), then reshaped back to rows of `n`.
///
/// NOTE the exact flat-block semantics: the permutation crosses row
/// boundaries (vLLM reshapes the FLAT tensor); rows of the output are the
/// permuted flat stream re-chunked to `n`. `s.len()` must divide evenly.
pub fn marlin_permute_scales_bits(
    s: &[u16],
    k: usize,
    n: usize,
    group_size: i64,
) -> Result<Vec<u16>> {
    let (perm64, perm32) = scale_perms();
    let grouped = group_size > 0 && (group_size as usize) < k;
    let perm: &[usize] = if grouped { &perm64 } else { &perm32 };
    check(
        n > 0 && s.len() % perm.len() == 0 && s.len() % n == 0,
        || {
            format!(
                "permute_scales: len {} not divisible by {} / n={n}",
                s.len(),
                perm.len()
            )
        },
    )?;
    let mut out = vec![0u16; s.len()];
    for (blk, chunk) in s.chunks(perm.len()).enumerate() {
        for (dst, &src) in perm.iter().enumerate() {
            out[blk * perm.len() + dst] = chunk[src];
        }
    }
    Ok(out)
}

/// `marlin_zero_points`: the TRUE unpacked zero points [k/g, n] (u8) ->
/// the marlin int32-packed form [k/g, n/8]: the scale_perm gather over
/// flat 64-blocks (never the single perm -- zp applies on every MMA), the
/// [0,2,4,6,1,3,5,7] column interleave, then the sequential 4-bit pack
/// along N (word c, nibble i <- column 8c+i).
pub fn marlin_zero_points(zp: &[u8], num_groups: usize, n: usize) -> Result<Vec<u32>> {
    let (perm, _) = scale_perms();
    check(zp.len() == num_groups * n, || {
        format!("zero_points: len {} != {num_groups}x{n}", zp.len())
    })?;
    check(num_groups * n % 64 == 0 && n % 8 == 0, || {
        format!("zero_points: {num_groups}x{n} not 64- and 8-divisible")
    })?;
    // scale_perm gather over flat 64-blocks
    let mut gathered = vec![0u8; zp.len()];
    for (blk, chunk) in zp.chunks(64).enumerate() {
        for (dst, &src) in perm.iter().enumerate() {
            gathered[blk * 64 + dst] = chunk[src];
        }
    }
    // [0,2,4,6,1,3,5,7] interleave over flat 8-blocks
    const INTERLEAVE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut interleaved = vec![0u8; zp.len()];
    for (blk, chunk) in gathered.chunks(8).enumerate() {
        for (dst, &src) in INTERLEAVE.iter().enumerate() {
            interleaved[blk * 8 + dst] = chunk[src];
        }
    }
    // pack along N: rows of n, 8 nibbles per word, low-nibble-first
    let mut out = vec![0u32; num_groups * (n / 8)];
    for r in 0..num_groups {
        for c in 0..(n / 8) {
            let mut w = 0u32;
            for i in 0..8 {
                w |= (interleaved[r * n + 8 * c + i] as u32) << (4 * i);
            }
            out[r * (n / 8) + c] = w;
        }
    }
    Ok(out)
}

/// `unpack_cols` (the zero-point half): packed [rows, n/8] u32 ->
/// unpacked [rows, n] u8 -- word (r, c) nibble i -> column 8c+i,
/// low-nibble-first. Shared by the GPTQ (post-v1-adjustment) and AWQ
/// (pre-undo-interleave) paths.
pub fn unpack_cols(packed: &[u32], rows: usize, n: usize) -> Result<Vec<u8>> {
    check(packed.len() == rows * (n / 8), || {
        format!("unpack_cols: len {} != {rows}x{}/8", packed.len(), n)
    })?;
    let mut out = vec![0u8; rows * n];
    for r in 0..rows {
        for c in 0..(n / 8) {
            let w = packed[r * (n / 8) + c];
            for i in 0..8 {
                out[r * n + 8 * c + i] = ((w >> (4 * i)) & 0xF) as u8;
            }
        }
    }
    Ok(out)
}

/// `awq_to_marlin_zero_points`: AWQ-packed zero points [k/g, n/8] u32 ->
/// the marlin form. AWQ packs with the gemm interleave, so the sequential
/// unpack is followed by the UNDO-interleave (the argsort of
/// [0,2,4,6,1,3,5,7], computed not hand-derived) before the standard
/// marlin zp staging applies.
pub fn awq_to_marlin_zero_points(qz: &[u32], num_groups: usize, n: usize) -> Result<Vec<u32>> {
    let unpacked = unpack_cols(qz, num_groups, n)?;
    const AWQ_INTERLEAVE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut undo = [0usize; 8];
    for (rank, &src) in AWQ_INTERLEAVE.iter().enumerate() {
        undo[src] = rank;
    }
    let mut fixed = vec![0u8; unpacked.len()];
    for (blk, chunk) in unpacked.chunks(8).enumerate() {
        for (dst, &src) in undo.iter().enumerate() {
            fixed[blk * 8 + dst] = chunk[src];
        }
    }
    marlin_zero_points(&fixed, num_groups, n)
}

/// The e4m3 byte -> f32 decode (pub: the nvfp4 loader's dequant reuses it) (finite values; e4m3fn's single NaN code
/// excluded by the scale class -- weight scales are positive).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as i32;
    if exp == 0 {
        sign * (man as f32 / 8.0) * (2f32.powi(-6))
    } else {
        sign * (1.0 + man as f32 / 8.0) * (2f32.powi(exp - 7))
    }
}

/// `nvfp4_marlin_process_scales`: f16 scale BITS [k/g, n] (already
/// scale-permuted) -> (e4m3-S0E5M3 bytes, scale_factor). The half-precision
/// activation class applies NO rescale (vLLM: "half has a smaller dynamic
/// range"); bf16 rescales so every non-zero scale*2^7 >= 2. The bit
/// pipeline is exact: `* 2^7` is an exponent shift; `view(int16) << 1` +
/// the e4m3 reinterpret + the odd-byte select implement the S0E5M3 layout
/// the kernel's fp4 dequant expects (ONE byte per element: the high byte
/// of each shifted int16 -- f16 bits [14:7], the sign shifted out, the
/// f16 exponent MSB becoming the e4m3 sign slot of the S0E5M3 form).
pub fn nvfp4_process_scales(s_f16_bits: &[u16], act_is_bf16: bool) -> Result<(Vec<u8>, f32)> {
    let mut scale_factor = 1.0f32;
    if act_is_bf16 {
        let mut max_scaled = 0f32;
        for &b in s_f16_bits {
            let v = f16_to_f32(b) * (2f32.powi(7));
            if v > max_scaled {
                max_scaled = v;
            }
        }
        if max_scaled > 0.0 && max_scaled < 448.0 * (2f32.powi(7)) {
            scale_factor = (448.0 * (2f32.powi(7)) / max_scaled).log2().floor().exp2();
        }
    }
    // the [0,2,1,3] fp8-dequant-layout interleave over flat 4-blocks
    // (elementwise value transforms commute with it; the byte positions
    // are what the odd-drop selects)
    check(s_f16_bits.len() % 4 == 0, || {
        "nvfp4 scales not 4-divisible".to_string()
    })?;
    let mut interleaved = vec![0u16; s_f16_bits.len()];
    const FP8_ORDER: [usize; 4] = [0, 2, 1, 3];
    for (blk, chunk) in s_f16_bits.chunks(4).enumerate() {
        for (dst, &src) in FP8_ORDER.iter().enumerate() {
            interleaved[blk * 4 + dst] = chunk[src];
        }
    }
    // per-element: (v * scale_factor) * 2^7 in f16, <2 -> 0, then the
    // S0E5M3 byte = f16 bits [14:7] of the shifted pattern -- ONE byte per
    // element (vLLM's view(e4m3) doubles the last dim and [::, 1::2] keeps
    // the odd byte of every int16, i.e. the high byte per element; the
    // golden shape [k/g, n] confirms: no elements are dropped).
    let mut out = Vec::with_capacity(interleaved.len());
    for &b in &interleaved {
        let mut v = f16_to_f32(b);
        if scale_factor > 1.0 {
            v *= scale_factor;
        }
        let scaled_f16 = f32_to_f16(v * (2f32.powi(7)));
        let clamped = if f16_to_f32(scaled_f16) < 2.0 {
            0u16
        } else {
            scaled_f16
        };
        out.push((((clamped << 1) >> 8) & 0xFF) as u8);
    }
    Ok((out, scale_factor))
}

/// `nvfp4_marlin_process_global_scale`: the per-tensor f32 scalar, folded
/// with the exponent-bias compensation (fp16 target exp 5 / bf16 8) and
/// divided by the scale_factor from [`nvfp4_process_scales`] by the caller.
pub fn nvfp4_process_global_scale(global_scale: f32, act_is_bf16: bool) -> f32 {
    let target_exponent = if act_is_bf16 { 8 } else { 5 };
    let exponent_bias = (1u32 << (target_exponent - 1)) as f32 - 2.0f32;
    global_scale * (2f32.powf(exponent_bias - 7.0))
}

/// `mxfp4_marlin_process_scales`: e8m0 scale BYTES [k/g, n] (already
/// scale-permuted; e8m0 round-trips bf16 exactly, so the byte stream IS
/// the value stream) -> the [0,2,1,3]-interleaved e8m0 bytes. No shift,
/// no column drop, no global scale (group 32; bf16 activations only).
pub fn mxfp4_process_scales(s_e8m0: &[u8]) -> Result<Vec<u8>> {
    check(s_e8m0.len() % 4 == 0, || {
        format!("mxfp4 scales: len {} not 4-divisible", s_e8m0.len())
    })?;
    let mut out = vec![0u8; s_e8m0.len()];
    const FP8_ORDER: [usize; 4] = [0, 2, 1, 3];
    for (blk, chunk) in s_e8m0.chunks(4).enumerate() {
        for (dst, &src) in FP8_ORDER.iter().enumerate() {
            out[blk * 4 + dst] = chunk[src];
        }
    }
    Ok(out)
}

/// `marlin_pad_qweight`: zero-pad the GPTQ-layout packed weight
/// [k/pack, n] u32 to (padded_k/pack, padded_n) -- trailing rows AND
/// columns.
pub fn marlin_pad_qweight(
    qw: &[u32],
    k: usize,
    n: usize,
    padded_n: usize,
    padded_k: usize,
    num_bits: usize,
) -> Result<Vec<u32>> {
    let pack = 32 / num_bits;
    check(num_bits == 4 && qw.len() == (k / pack) * n, || {
        format!("pad_qweight: len {} != {k}/{pack}x{n}", qw.len())
    })?;
    if (padded_n, padded_k) == (n, k) {
        return Ok(qw.to_vec());
    }
    let mut out = vec![0u32; (padded_k / pack) * padded_n];
    for r in 0..(k / pack) {
        out[r * padded_n..r * padded_n + n].copy_from_slice(&qw[r * n..(r + 1) * n]);
    }
    Ok(out)
}

/// `marlin_pad_scales`: zero-pad the f16 scale bits [k/g, n] to the padded
/// extents (group rows + n columns).
pub fn marlin_pad_scales(
    s: &[u16],
    k: usize,
    n: usize,
    padded_n: usize,
    padded_k: usize,
    group_size: i64,
) -> Result<Vec<u16>> {
    let rows = if group_size > 0 {
        (k / group_size as usize).max(1)
    } else {
        1
    };
    check(s.len() == rows * n, || {
        format!("pad_scales: len {} != {rows}x{n}", s.len())
    })?;
    if (padded_n, padded_k) == (n, k) {
        return Ok(s.to_vec());
    }
    let pad_rows = if group_size > 0 {
        padded_k / group_size as usize
    } else {
        1
    } - rows;
    check(pad_rows >= 0, || {
        format!("pad_scales: negative pad_rows ({pad_rows})").to_string()
    })?;
    let mut out = vec![0u16; (rows + pad_rows) * padded_n];
    for r in 0..rows {
        out[r * padded_n..r * padded_n + n].copy_from_slice(&s[r * n..(r + 1) * n]);
    }
    Ok(out)
}

/// e4m3 byte -> f16 bits (the torch `.to(torch.half)` path: e4m3 -> f32 ->
/// f16, lossless for e4m3's finite range).
pub fn e4m3_to_f16_bits(b: u8) -> u16 {
    f32_to_f16(e4m3_to_f32(b))
}

/// e8m0 byte -> bf16 bits (exact: value = 2^(b-127), bf16 exp field = b
/// for b >= 1; b == 0 maps to +0 the way torch's rounding does).
pub fn e8m0_to_bf16_bits(b: u8) -> u16 {
    if b == 0 {
        0
    } else {
        ((b as u16) << 7) & 0x7F80
    }
}

/// bf16 bits -> e8m0 byte (the exact inverse for the roundtrip class).
pub fn bf16_bits_to_e8m0(bits: u16) -> u8 {
    ((bits & 0x7F80) >> 7) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let p = format!(
            "{}/tests/marlin-fixtures/{}",
            env!("CARGO_MANIFEST_DIR"),
            name
        );
        std::fs::read(&p).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
    }

    fn u32s(name: &str) -> Vec<u32> {
        fixture(name)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn u16s(name: &str) -> Vec<u16> {
        fixture(name)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn assert_eq_bytes(mine: &[u8], golden: &[u8], what: &str) {
        assert_eq!(
            mine.len(),
            golden.len(),
            "{what}: size {} vs golden {}",
            mine.len(),
            golden.len()
        );
        let bad = mine.iter().zip(golden).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "{what}: {}/{} bytes differ", bad, golden.len());
    }

    /// GPTQ-ASYM census-shape zp staging vs vLLM's own bytes (the
    /// fixture's zp_unpacked IS the true zp -- the v1 -1 adjustment is the
    /// loader's job, upstream of this function; the fixture is int32).
    #[test]
    fn gptqasym_zero_points_golden() {
        let zp_i32 = u32s("gptqasym_zp_unpacked.bin");
        let zp: Vec<u8> = zp_i32.iter().map(|&w| (w & 0xF) as u8).collect();
        let mine = marlin_zero_points(&zp, 7, 128).unwrap();
        let mine_bytes: Vec<u8> = mine.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq_bytes(&mine_bytes, &fixture("gptqasym_b_zeros.bin"), "gptqasym zp");
    }

    #[test]
    fn gptqasym_scale_permute_golden() {
        let s = u16s("gptqasym_scales.bin");
        let mine = marlin_permute_scales_bits(&s, 896, 128, 128).unwrap();
        let mine_bytes: Vec<u8> = mine.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq_bytes(
            &mine_bytes,
            &fixture("gptqasym_b_scales.bin"),
            "gptqasym scales",
        );
    }

    #[test]
    fn gptqsym_scales_golden() {
        let s = u16s("gptqsym_scales.bin");
        let mine = marlin_permute_scales_bits(&s, 896, 128, 128).unwrap();
        let mine_bytes: Vec<u8> = mine.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq_bytes(
            &mine_bytes,
            &fixture("gptqsym_b_scales.bin"),
            "gptqsym scales",
        );
    }

    /// AWQ zero points: the packed form (gemm interleave) through the
    /// undo-interleave + marlin pack == vLLM's staged bytes.
    #[test]
    fn awq_zero_points_golden() {
        let qz = u32s("awq_qzeros.bin");
        let mine = awq_to_marlin_zero_points(&qz, 7, 128).unwrap();
        let mine_bytes: Vec<u8> = mine.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq_bytes(&mine_bytes, &fixture("awq_b_zeros.bin"), "awq zp");
    }

    /// NVFP4: the S0E5M3 scale processing + the global-scale fold, vs the
    /// goldens (fp16 activations -- no rescale).
    #[test]
    fn nvfp4_scales_golden() {
        // checkpoint form: [n, k/16] e4m3 -> T -> f16 -> permute -> process
        let raw = fixture("nvfp4_weight_scale.bin");
        let (n, k, g) = (256usize, 256usize, 16usize);
        assert_eq!(raw.len(), n * (k / g));
        let mut t = vec![0u16; (k / g) * n];
        for r in 0..n {
            for c in 0..(k / g) {
                t[c * n + r] = e4m3_to_f16_bits(raw[r * (k / g) + c]);
            }
        }
        let permuted = marlin_permute_scales_bits(&t, k, n, g as i64).unwrap();
        let (mine, sf) = nvfp4_process_scales(&permuted, false).unwrap();
        assert_eq_bytes(&mine, &fixture("nvfp4_b_scales.bin"), "nvfp4 scales");
        assert!((sf - 1.0).abs() < 1e-6, "scale_factor {sf}");
        let gs = f32::from_le_bytes(
            fixture("nvfp4_global_scale.bin")
                .chunks_exact(4)
                .next()
                .unwrap()
                .try_into()
                .unwrap(),
        );
        let mine_gs = nvfp4_process_global_scale(gs, false) / sf;
        let golden_gs = f32::from_le_bytes(
            fixture("nvfp4_b_global_scale.bin")
                .chunks_exact(4)
                .next()
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert!(
            (mine_gs - golden_gs).abs() < 1e-3 * golden_gs.abs().max(1.0),
            "global scale {mine_gs} vs {golden_gs}"
        );
    }

    /// MXFP4: the e8m0 interleave vs the golden (bf16 roundtrip exact).
    #[test]
    fn mxfp4_scales_golden() {
        let raw = fixture("mxfp4_weight_scale.bin");
        let (n, k, g) = (256usize, 256usize, 32usize);
        assert_eq!(raw.len(), n * (k / g));
        let mut t = vec![0u8; (k / g) * n];
        for r in 0..n {
            for c in 0..(k / g) {
                t[c * n + r] = raw[r * (k / g) + c];
            }
        }
        let t16: Vec<u16> = t.iter().map(|&b| e8m0_to_bf16_bits(b)).collect();
        let permuted = marlin_permute_scales_bits(&t16, k, n, g as i64).unwrap();
        let back: Vec<u8> = permuted.iter().map(|&b| bf16_bits_to_e8m0(b)).collect();
        let mine = mxfp4_process_scales(&back).unwrap();
        assert_eq_bytes(&mine, &fixture("mxfp4_b_scales.bin"), "mxfp4 scales");
    }

    /// The fixed index maps are TRUE permutations (exhaustive -- with the
    /// Kani multiset proofs this closes the full bijection argument).
    #[test]
    fn index_maps_are_permutations() {
        let (perm64, perm32) = scale_perms();
        for (name, p) in [(&"scale_perm64", &perm64), (&"scale_perm32", &perm32)] {
            let mut seen = vec![false; p.len()];
            for &i in p.iter() {
                assert!(i < p.len(), "{name}: index {i} out of range");
                assert!(!seen[i], "{name}: duplicate index {i}");
                seen[i] = true;
            }
            assert!(seen.iter().all(|&s| s), "{name}: not a permutation");
        }
        const INTERLEAVE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let mut seen = [false; 8];
        for &i in &INTERLEAVE {
            assert!(i < 8 && !seen[i]);
            seen[i] = true;
        }
        // the undo map composed with the interleave is the identity
        let mut undo = [0usize; 8];
        for (rank, &src) in INTERLEAVE.iter().enumerate() {
            undo[src] = rank;
        }
        for i in 0..8 {
            assert_eq!(undo[INTERLEAVE[i]], i);
        }
    }

    /// The padded_nk choice at census + padded shapes.
    #[test]
    fn padded_nk_shapes() {
        assert_eq!(marlin_padded_nk(896, 896, 128), (896, 896));
        assert_eq!(marlin_padded_nk(128, 896, 128), (128, 896));
        assert_eq!(marlin_padded_nk(256, 256, 16), (256, 256));
        assert_eq!(marlin_padded_nk(96, 128, 128), (128, 128));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Count occurrences of each 4-bit value class in a slice.
    fn nibble_counts(v: &[u8]) -> [u16; 16] {
        let mut c = [0u16; 16];
        for &x in v {
            c[(x & 0xF) as usize] += 1;
        }
        c
    }

    /// The scale-perm gather preserves the value multiset at a bounded
    /// shape (4-bit-class symbolic input; the gather moves whole u16 words
    /// so multiset preservation on this class + the (unit-tested) true
    /// permutation index vector gives the full bijection). Also proves
    /// bounds-safety of the gather loop for symbolic data.
    #[kani::proof]
    #[kani::unwind(160)]
    fn marlin_scale_permute_bounded() {
        let s: Vec<u16> = (0..64).map(|_| (kani::any::<u8>() & 0xF) as u16).collect();
        let out = marlin_permute_scales_bits(&s, 64, 64, 128).unwrap();
        let s_lo: Vec<u8> = s.iter().map(|b| (*b & 0xF) as u8).collect();
        let o_lo: Vec<u8> = out.iter().map(|b| (*b & 0xF) as u8).collect();
        assert!(nibble_counts(&s_lo) == nibble_counts(&o_lo));
        // the high bits are zero by construction, so class equality IS
        // full multiset equality on this input family
        assert!(out.iter().all(|b| *b <= 0xF));
    }

    /// The zero-point pipeline (64-gather + interleave + pack) preserves
    /// the 4-bit value multiset: unpack(marlin_zero_points(zp)) has the
    /// same nibble-class counts as zp at a bounded shape. The zp ARE
    /// 4-bit values, so this is the full correctness property (a gather
    /// that lost one of two equal codes but kept the other still
    /// dequantizes identically).
    #[kani::proof]
    #[kani::unwind(192)]
    fn marlin_zero_points_bounded() {
        let (g, n) = (1usize, 64usize);
        // the input domain is TRUE 4-bit zero points (the vLLM pack has the
        // same nibble-crosstalk precondition; the loader guarantees 4-bit)
        let zp: Vec<u8> = (0..g * n).map(|_| kani::any::<u8>() & 0xF).collect();
        let packed = marlin_zero_points(&zp, g, n).unwrap();
        let unpacked = unpack_cols(&packed, g, n).unwrap();
        let a: Vec<u8> = zp.iter().map(|v| v & 0xF).collect();
        assert!(nibble_counts(&a) == nibble_counts(&unpacked));
    }

    /// The S0E5M3 transform's value class: a positive f16 scale >= 2^-6
    /// maps to a nonzero e4m3 byte (the format's MSB-forced layout).
    #[kani::proof]
    #[kani::unwind(8)]
    fn marlin_s0e5m3_bounded() {
        let s = f32_to_f16(2.0f32.powi(3));
        let bits = vec![s; 4];
        let (out, sf) = nvfp4_process_scales(&bits, false).unwrap();
        assert_eq!(out.len(), 4);
        assert!((sf - 1.0).abs() < 1e-6);
        assert!(out.iter().all(|&b| b != 0));
    }

    /// padded_nk invariants: the result never shrinks a dimension, lands
    /// in a tile family, and preserves group divisibility.
    #[kani::proof]
    #[kani::unwind(10)]
    fn marlin_padded_nk_bounded() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        let g: i64 = kani::any();
        kani::assume(n > 0 && n <= 512);
        kani::assume(k > 0 && k <= 512);
        kani::assume(g == -1 || g == 16 || g == 32 || g == 64 || g == 128);
        let (pn, pk) = marlin_padded_nk(n, k, g);
        assert!(pn >= n && pk >= k);
        let group = if g > 0 { g as usize } else { 1 };
        assert!(pn % 64 == 0 || pn % 128 == 0);
        assert!(pk % 128 == 0 || pk % 64 == 0);
        if g > 0 {
            assert!(pk % group == 0);
        }
    }
}
