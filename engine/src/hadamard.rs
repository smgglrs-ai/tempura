//! prism.hadamard activation runtime (PrismML Bonsai 2, GGUF
//! prism.hadamard.* metadata; llama.cpp b11556+ semantics).
//!
//! Bonsai 2 stores every large weight in a blockwise-rotated basis:
//!   W_f = W * D * H
//! where D is a diagonal +/-1 sign matrix (per input width) and H is the
//! block-diagonal normalized Sylvester-Walsh Hadamard (block 1024). Since
//! H*H = I and D*D = I, W*x = W_f * (H*(D*x)): before every folded matmul
//! the activation gets signs-then-H (blockwise); the token embedding is a
//! latent table whose rows are restored with H-then-signs after lookup.
//!
//! The GDN output projection (ssm_out) additionally reads its value heads
//! in TILED order [hd, nk, rep] while the fold used GROUPED order
//! [hd, rep, nk] -- the input is permuted first (llama.cpp
//! llama_hadamard_transform::set_gdn_v_perm).

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct HadamardRuntime {
    pub block_size: usize,
    /// input width -> +/-1 sign vector
    pub signs: HashMap<usize, Vec<f32>>,
    /// folded weights (tempura HF-style mapped names)
    pub folded: HashSet<String>,
    /// latent lookup tables (embedding): inverse transform after lookup
    pub inverse: HashSet<String>,
    /// ssm_out reads tiled head order; (head_dim, n_k_heads, rep)
    pub gdn_v_grouped: Option<(usize, usize, usize)>,
}

impl HadamardRuntime {
    pub fn is_folded(&self, name: &str) -> bool {
        self.folded.contains(name)
    }

    /// In-place fast Walsh-Hadamard transform (Sylvester): computes S@x
    /// with S[i][j] = (-1)^popcount(i&j).
    fn fwht(a: &mut [f32]) {
        let n = a.len();
        assert!(n.is_power_of_two());
        let mut h = 1usize;
        while h < n {
            let mut i = 0;
            while i < n {
                for j in i..i + h {
                    let (x, y) = (a[j], a[j + h]);
                    a[j] = x + y;
                    a[j + h] = x - y;
                }
                i += 2 * h;
            }
            h *= 2;
        }
    }

    /// tiled [hd, nk, rep] -> grouped [hd, rep, nk] permutation, one row.
    fn perm_gdn_v(row: &[f32], out: &mut [f32], hd: usize, nk: usize, rep: usize) {
        for r in 0..rep {
            for k in 0..nk {
                for d in 0..hd {
                    // tiled index: (r*nk + k)*hd + d; grouped: (k*rep + r)*hd + d
                    out[(k * rep + r) * hd + d] = row[(r * nk + k) * hd + d];
                }
            }
        }
    }

    /// TEMPURA_HD_ONLY bisection-knob filter: whether the transform applies
    /// to this weight (shared by the CPU `prepare` and the GPU hook so both
    /// sides bisect identically).
    pub fn knob_keep(&self, name: &str) -> bool {
        let Ok(only) = std::env::var("TEMPURA_HD_ONLY") else {
            return true;
        };
        let is_attn = name.contains(".self_attn.");
        let is_dn = name.contains(".ssm.");
        let is_ffn = name.contains(".mlp.");
        let is_lm = name == "lm_head.weight";
        match only.as_str() {
            "no_qkv" => !name.ends_with(".ssm.qkv_proj.weight"),
            "no_gate" => !name.ends_with(".ssm.gate_proj.weight"),
            "no_ssmout" => !name.ends_with(".ssm.out_proj.weight"),
            "no_attn" => !is_attn,
            "no_ffn" => !is_ffn,
            "no_lm" => !is_lm,
            "no_dn" => !is_dn,
            "attn" => is_attn,
            "dn" => is_dn,
            "qkv" => name.ends_with(".ssm.qkv_proj.weight"),
            "gate" => name.ends_with(".ssm.gate_proj.weight"),
            "ssmout" => name.ends_with(".ssm.out_proj.weight"),
            "ffn" => is_ffn,
            "lm" => is_lm,
            "attn_ffn" => is_attn || is_ffn,
            "dn_ffn" => is_dn || is_ffn,
            "attn_dn" => is_attn || is_dn,
            _ => true,
        }
    }

    /// Forward transform on row-major activations [m * width]:
    /// (optional GDN v permutation), signs, blockwise H. Returns a
    /// transformed copy, or None when the weight is not folded.
    pub fn prepare(&self, a: &[f32], name: &str, m: usize, width: usize) -> Option<Vec<f32>> {
        if !self.is_folded(name) {
            return None;
        }

        let gdn_v = name.ends_with(".ssm.out_proj.weight");
        // Bisection knob: restrict the transform to a weight subset.
        if !self.knob_keep(name) {
            return None;
        }
        self.transform(a, m, width, gdn_v)
    }

    /// Core forward transform (no name check): the caller has already
    /// established the weight is folded (e.g. via the typed byte pointer).
    pub fn transform(&self, a: &[f32], m: usize, width: usize, gdn_v: bool) -> Option<Vec<f32>> {
        self.transform_named(a, "", m, width, gdn_v)
    }

    /// transform with a name for the bisection knob (indexed callers pass
    /// "" -- the knob then matches on gdn_v/width only).
    pub fn transform_named(
        &self,
        a: &[f32],
        _name: &str,
        m: usize,
        width: usize,
        gdn_v: bool,
    ) -> Option<Vec<f32>> {
        let no_signs = std::env::var("TEMPURA_HD_NO_SIGNS").is_ok();
        let no_perm = std::env::var("TEMPURA_HD_NO_PERM").is_ok();
        let mut out = vec![0.0f32; m * width];
        let signs = self.signs.get(&width);
        let scale = 1.0 / (self.block_size as f32).sqrt();
        let gdn = if gdn_v { self.gdn_v_grouped } else { None };
        let mut row_buf = vec![0.0f32; width];
        for row in 0..m {
            let src = &a[row * width..(row + 1) * width];
            let work = if let (Some((hd, nk, rep)), false) = (gdn, no_perm) {
                Self::perm_gdn_v(src, &mut row_buf, hd, nk, rep);
                &row_buf
            } else {
                src
            };
            let dst = &mut out[row * width..(row + 1) * width];
            dst.copy_from_slice(work);
            if let (Some(s), false) = (signs, no_signs) {
                for (v, &sg) in dst.iter_mut().zip(s.iter()) {
                    *v *= sg;
                }
            }
            for blk in dst.chunks_mut(self.block_size) {
                Self::fwht(blk);
                for v in blk.iter_mut() {
                    *v *= scale;
                }
            }
        }
        Some(out)
    }

    /// Inverse transform on looked-up latent embedding rows [m * width]:
    /// blockwise H, then signs.
    pub fn inverse_rows(&self, a: &mut [f32], width: usize) {
        if std::env::var("TEMPURA_NO_HADAMARD").is_ok() {
            return;
        }
        let signs = self.signs.get(&width);
        let scale = 1.0 / (self.block_size as f32).sqrt();
        for row in a.chunks_mut(width) {
            for blk in row.chunks_mut(self.block_size) {
                Self::fwht(blk);
                for v in blk.iter_mut() {
                    *v *= scale;
                }
            }
            if let Some(s) = signs {
                for (v, &sg) in row.iter_mut().zip(s.iter()) {
                    *v *= sg;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_matches_dense_sylvester() {
        let n = 1024;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let mut got = x.clone();
        HadamardRuntime::fwht(&mut got);
        let scale = 1.0 / (n as f32).sqrt();
        for v in got.iter_mut() {
            *v *= scale;
        }
        // dense reference: H[i][j] = (-1)^popcount(i&j)/sqrt(n)
        for i in (0..n).step_by(97) {
            let mut acc = 0.0f64;
            for j in 0..n {
                let parity = ((i & j) as u64).count_ones() & 1;
                let h = if parity == 1 { -scale } else { scale };
                acc += h as f64 * x[j] as f64;
            }
            assert!(
                (acc - got[i] as f64).abs() < 1e-4,
                "row {i}: fwht {} vs dense {acc}",
                got[i]
            );
        }
    }

    #[test]
    fn forward_inverse_roundtrip() {
        let rt = HadamardRuntime {
            block_size: 1024,
            signs: vec![(1024, vec![1.0; 1024])].into_iter().collect(),
            folded: ["w"].iter().map(|s| s.to_string()).collect(),
            inverse: HashSet::new(),
            gdn_v_grouped: None,
        };
        let x: Vec<f32> = (0..1024)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0)
            .collect();
        let fwd = rt.prepare(&x, "w", 1, 1024).unwrap();
        let mut back = fwd.clone();
        rt.inverse_rows(&mut back, 1024);
        for i in 0..1024 {
            assert!(
                (back[i] - x[i]).abs() < 1e-4,
                "i={i}: {} vs {}",
                back[i],
                x[i]
            );
        }
    }

    #[test]
    fn gdn_v_perm_roundtrip() {
        let (hd, nk, rep) = (128usize, 16usize, 3usize);
        let w = hd * nk * rep;
        let src: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let mut perm = vec![0.0; w];
        HadamardRuntime::perm_gdn_v(&src, &mut perm, hd, nk, rep);
        let mut back = vec![0.0; w];
        // inverse permutation: grouped -> tiled
        for r in 0..rep {
            for k in 0..nk {
                for d in 0..hd {
                    back[(r * nk + k) * hd + d] = perm[(k * rep + r) * hd + d];
                }
            }
        }
        assert_eq!(src, back);
    }
}
