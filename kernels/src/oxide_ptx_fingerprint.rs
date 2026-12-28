//! The oxide-PTX embed fingerprint — the stale-embed class of the 2026-12-28
//! GB10 m>16 window bisect (issue #23) closed at its root.
//!
//! `kernels/build.rs` extracts (or falls back to the crate-root copy of)
//! `oxide_gemv_q4k.ptx` into OUT_DIR and `include_bytes!` bakes it into the
//! binary. A STALE artifact at either site is indistinguishable from a good
//! one by every numerics gate that quantizes through the `blocks/4` grid
//! sites (the stale geometry is exact there) while silently corrupting every
//! `quantize_q8_1_window` caller (the production `blocks/16` grid
//! under-launches the pre-2026-11-28 32-lane kernel 4x -> 3/4 of the
//! activation rows stay zero -> the 48/64, 96/128 m>16 whole-window
//! false-alarm signature).
//!
//! This module gives that artifact class a FINGERPRINT so it fails LOUD at
//! build time and at module-load time, never a silent stale run:
//!
//! - [`verify_q4k_embed`] is the fail-closed gate. An empty embed stays the
//!   documented non-fatal fallback (`try_load` returns None, cuTile takes
//!   over); a NON-empty embed must be a post-2026-11-28 module, proven
//!   either by its md5 matching a recorded production artifact or by the
//!   `quantize_q8_1_verified` twin entry being present (the structural
//!   discriminator the bisect named: the twin has shipped in every module
//!   since the first Lean-verified quantize, and the stale pre-swap
//!   artifact predates it).
//! - [`md5_hex`] is the operator-facing fingerprint, printed on the
//!   `oxide-gemv-q4k: loaded (...)` line and in the build log so any
//!   artifact can be compared against [`PRODUCTION_Q4K_PTX_MD5`].
//!
//! The same source is `include!`d by `kernels/build.rs` — it must stay
//! std-only and self-contained (no `crate::` references).
//!
//! The runtime side (`OxideQ4kGemv::try_load`) layers a GEOMETRY PROBE on
//! top (see `oxide_q4k_gemv_host.rs`): the structural check dates the
//! module, the probe verifies the actual coverage invariant at the
//! production grid, so a future geometry drift is caught even when it
//! passes the structural check.

/// Recorded production-class `oxide_gemv_q4k.ptx` artifacts (md5, provenance).
/// A legitimate fresh `cargo oxide build` may produce a NEW md5 (the recorded
/// two differ) — an unlisted-but-structurally-valid artifact passes the gate
/// and is annotated on the load line as unregistered.
pub const PRODUCTION_Q4K_PTX_MD5: &[(&str, &str)] = &[
    (
        "09d5c3f5cf0f2539b37ac4d2204556ad",
        "round-32 GB10 native build 2026-12-21 (all bisect cells PASS)",
    ),
    (
        "61215ec7697ff997253297efc7ac5a5d",
        "fishtank build 2026-12-05 (the fishtank ign7 gates)",
    ),
];

/// Artifacts PROVEN to produce the m>16 whole-window false alarm (the stale
/// pre-2026-11-28 32-lane `quantize_q8_1`, shipped as the mma16 round's
/// crate-root fallback). These can never be legitimately rebuilt — their
/// source is retired — so matching one is a hard failure, not an advisory.
pub const STALE_Q4K_PTX_MD5: &[(&str, &str)] = &[
    (
        "f4ad2283a57eb948dc23e4240d7b5616",
        "the laptop tempura crate-root copy of 2026-12-02 (273592 B, no \
         quantize_q8_1_verified entry; preserved as \
         kernels/tests/fixtures/oxide_gemv_q4k_stale_f4ad2283.ptx)",
    ),
];

/// The module entry whose presence dates an `oxide_gemv_q4k.ptx` to the
/// Lean-verified era: the 32-lane `quantize_q8_1_verified` twin has shipped
/// alongside the production 8-lane `quantize_q8_1` since 2026-11-28, while
/// every stale pre-swap artifact predates it. Absence of this entry is the
/// bisect's sufficient discriminator for the stale class.
pub const Q4K_EPOCH_ENTRY: &[u8] = b".entry quantize_q8_1_verified";

/// The remediation printed with every verification failure.
pub const Q4K_EMBED_REMEDIATION: &str = "rebuild with a production-class PTX: copy a known-good \
     oxide_gemv_q4k.ptx (see PRODUCTION_Q4K_PTX_MD5 in \
     kernels/src/oxide_ptx_fingerprint.rs) to tools/oxide-gemv-q4k/, then \
     `rm -f target/<profile>/build/tempura-kernels-*/out/oxide_q4k_gemv.ptx` \
     and remove the kernels fingerprints (target/<profile>/\
     .fingerprint/tempura-kernels-*) before rebuilding — the OUT_DIR embed is \
     sticky; see the FRESH-WORKTREE PTX TRAP note in kernels/AGENTS.md";

fn bytes_contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Verify a non-empty `oxide_gemv_q4k.ptx` embed is production-class.
/// Empty input is `Ok(())` — absence is the documented non-fatal fallback
/// handled by the caller (`OxideQ4kGemv::try_load` returns None, cuTile
/// takes over). A stale or stale-class artifact returns `Err(reason)`
/// naming the md5 and the remediation; the callers FAIL CLOSED on it
/// (build.rs panics the build, try_load panics at load).
pub fn verify_q4k_embed(ptx: &[u8]) -> Result<(), String> {
    if ptx.is_empty() {
        return Ok(());
    }
    let md5 = md5_hex(ptx);
    if let Some((_, provenance)) = STALE_Q4K_PTX_MD5.iter().find(|(m, _)| *m == md5) {
        return Err(format!(
            "STALE oxide_q4k_gemv.ptx embed (md5 {md5}: {provenance}) — this artifact \
             under-launches quantize_q8_1_window 4x and silently zeroes 3/4 of the \
             activation rows (the m>16 whole-window false-alarm class, #23). \
             Remediation: {Q4K_EMBED_REMEDIATION}"
        ));
    }
    if !bytes_contains(ptx, Q4K_EPOCH_ENTRY) {
        return Err(format!(
            "STALE-CLASS oxide_q4k_gemv.ptx embed (md5 {md5}): no `quantize_q8_1_verified` \
             entry — the module predates the 2026-11-28 Lean-verified epoch, so its \
             quantize_q8_1 geometry mismatches the host grids (the #23 m>16 \
             whole-window false-alarm class). Remediation: {Q4K_EMBED_REMEDIATION}",
        ));
    }
    Ok(())
}

/// Annotate a verified embed for the load line: the recorded provenance of
/// a known artifact, or a loud "unregistered" note for a fresh rebuild.
pub fn q4k_embed_provenance(ptx: &[u8]) -> String {
    if ptx.is_empty() {
        return "empty (oxide q4k disabled; cuTile fallback)".to_string();
    }
    let md5 = md5_hex(ptx);
    for (m, provenance) in PRODUCTION_Q4K_PTX_MD5 {
        if *m == md5 {
            return format!("md5 {m} (recorded production: {provenance})");
        }
    }
    for (m, provenance) in STALE_Q4K_PTX_MD5 {
        if *m == md5 {
            return format!("md5 {m} (STALE: {provenance})");
        }
    }
    format!("md5 {md5} (UNREGISTERED — structurally valid; verify provenance against kernels/src/oxide_ptx_fingerprint.rs)")
}

/// Minimal RFC 1321 MD5 (std-only; the operator ecosystem compares against
/// `md5sum` output, so the fingerprint must be a real md5, not a home hash).
pub fn md5_hex(data: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20,
        5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    // Padded message: data + 0x80 + zeros + 64-bit LE bit length.
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f2 = f
                .wrapping_add(a)
                .wrapping_add(K[i])
                .wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f2.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = String::with_capacity(32);
    for w in [a0, b0, c0, d0] {
        for byte in w.to_le_bytes() {
            out.push_str(&format!("{byte:02x}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stale artifact the bisect preserved, byte-identical to the copy
    /// shipped to gx10-d33b as the mma16 round's crate-root fallback.
    const STALE_FIXTURE: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/oxide_gemv_q4k_stale_f4ad2283.ptx"
    ));

    #[test]
    fn md5_matches_rfc1321_vectors() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(b"The quick brown fox jumps over the lazy dog"),
            "9e107d9d372bb6826bd81d3542a419d6"
        );
        // > 64-byte message (2 chunks) — the boundary path.
        assert_eq!(
            md5_hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            "03dd8807a93175fb062dfb55dc7d359c"
        );
    }

    #[test]
    fn md5_matches_the_recorded_artifact_md5s() {
        // The stale fixture must hash to the md5 the bisect recorded for it
        // (and that STALE_Q4K_PTX_MD5 carries) — pins the registry to the
        // actual bytes, not a transcription.
        assert_eq!(md5_hex(STALE_FIXTURE), STALE_Q4K_PTX_MD5[0].0);
    }

    #[test]
    fn verify_rejects_the_stale_artifact() {
        let err = verify_q4k_embed(STALE_FIXTURE).unwrap_err();
        assert!(err.contains(STALE_Q4K_PTX_MD5[0].0), "names the md5: {err}");
        assert!(err.contains("STALE"), "says the class: {err}");
        assert!(q4k_embed_provenance(STALE_FIXTURE).contains("STALE"));
    }

    #[test]
    fn verify_rejects_a_module_without_the_epoch_entry() {
        // Production-shaped module text minus the verified twin entry: the
        // structural discriminator (not the md5 list) catches it.
        let synthetic = b"// .target sm_80\n.entry quantize_q8_1(.param .u64 x){ret;}\n";
        let err = verify_q4k_embed(synthetic).unwrap_err();
        assert!(err.contains("quantize_q8_1_verified"), "{err}");
    }

    #[test]
    fn verify_accepts_a_post_epoch_module_and_empty() {
        let synthetic = b"// .target sm_80\n.entry quantize_q8_1(.param .u64 x){ret;}\n.entry quantize_q8_1_verified(.param .u64 x){ret;}\n";
        assert!(verify_q4k_embed(synthetic).is_ok());
        assert!(q4k_embed_provenance(synthetic).contains("UNREGISTERED"));
        assert!(verify_q4k_embed(b"").is_ok());
        assert!(q4k_embed_provenance(b"").contains("empty"));
    }
}
