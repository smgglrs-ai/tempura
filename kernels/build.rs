// The stale-embed verification shared with the runtime loader
// (OxideQ4kGemv::try_load): std-only and self-contained, the same
// source compiles in both crates (issue #23, the 2026-12-28 GB10
// window bisect — a full-size STALE oxide_q4k_gemv.ptx passes the
// stub guard below and every numerics gate that quantizes through
// the blocks/4 sites; this check is what makes it fail the build).
#[path = "src/oxide_ptx_fingerprint.rs"]
mod oxide_ptx_fingerprint;
use oxide_ptx_fingerprint::{q4k_embed_provenance, verify_q4k_embed};

fn main() {
    #[cfg(feature = "openmp")]
    {
        cc::Build::new()
            .file("src/openmp_gemv.c")
            .flag("-fopenmp")
            .flag("-O3")
            .flag("-march=native")
            .compile("openmp_gemv");
        println!("cargo:rustc-link-lib=gomp");
        println!("cargo:rerun-if-changed=src/openmp_gemv.c");
    }

    let out_dir = std::env::var("OUT_DIR").unwrap();

    // Generate f16->f32 lookup table (65536 entries x 4 bytes = 256KB).
    // Matches llama.cpp's ggml_table_f32_f16 -- allows single indexed load [table+idx*4].
    let table_path = std::path::Path::new(&out_dir).join("f16_table.bin");
    if !table_path.exists() {
        let mut table = Vec::with_capacity(65536 * 4);
        for i in 0u32..=65535 {
            let f16_bits = i as u16;
            let f32_val = f16_bits_to_f32(f16_bits);
            table.extend_from_slice(&f32_val.to_le_bytes());
        }
        std::fs::write(&table_path, &table).unwrap();
    }

    // GELU lookup table: gelu(f32_from_f16(i)) stored as f16 bits (65536 x 2 = 128KB).
    // Matches llama.cpp's ggml_table_gelu_f16 -- f32->f16 index + one load replaces tanh/exp.
    let gelu_path = std::path::Path::new(&out_dir).join("gelu_table.bin");
    if !gelu_path.exists() {
        let mut table = Vec::with_capacity(65536 * 2);
        for i in 0u32..=65535 {
            let x = f16_bits_to_f32(i as u16);
            let gelu_val = gelu_f32_build(x);
            let gelu_f16 = f32_to_f16_bits(gelu_val);
            table.extend_from_slice(&gelu_f16.to_le_bytes());
        }
        std::fs::write(&gelu_path, &table).unwrap();
    }

    // GELU-quick lookup table: x * sigmoid(1.702*x) stored as f16 bits (128KB).
    let gelu_quick_path = std::path::Path::new(&out_dir).join("gelu_quick_table.bin");
    if !gelu_quick_path.exists() {
        let mut table = Vec::with_capacity(65536 * 2);
        for i in 0u32..=65535 {
            let x = f16_bits_to_f32(i as u16);
            let val = gelu_quick_f32_build(x);
            let f16 = f32_to_f16_bits(val);
            table.extend_from_slice(&f16.to_le_bytes());
        }
        std::fs::write(&gelu_quick_path, &table).unwrap();
    }

    // E8M0 half lookup table: ggml_table_f32_e8m0_half (256 entries x 4 bytes = 1KB).
    // Matches llama.cpp's ggml_table_f32_e8m0_half = GGML_E8M0_TO_FP32_HALF(i).
    // Value = 2^(i-128) = ggml_e8m0_to_fp32(i) / 2.
    let e8m0_half_path = std::path::Path::new(&out_dir).join("e8m0_half_table.bin");
    if !e8m0_half_path.exists() {
        let mut table = Vec::with_capacity(256 * 4);
        for i in 0u8..=255 {
            let val = e8m0_to_f32_half_build(i);
            table.extend_from_slice(&val.to_le_bytes());
        }
        std::fs::write(&e8m0_half_path, &table).unwrap();
    }

    // UE4M3 lookup table: ggml_table_f32_ue4m3 (256 entries x 4 bytes = 1KB).
    // Matches llama.cpp's ggml_ue4m3_to_fp32: unsigned 4-exp 3-mantissa, bias=7,
    // returns raw * 0.5 to match kvalues_mxfp4 convention (kvalues = 2 x E2M1_float).
    let ue4m3_path = std::path::Path::new(&out_dir).join("ue4m3_table.bin");
    if !ue4m3_path.exists() {
        let mut table = Vec::with_capacity(256 * 4);
        for i in 0u8..=255 {
            let val = ue4m3_to_f32_build(i);
            table.extend_from_slice(&val.to_le_bytes());
        }
        std::fs::write(&ue4m3_path, &table).unwrap();
    }

    println!("cargo:rerun-if-changed=build.rs");

    // -- oxide-decode-attn: copy pre-built PTX to OUT_DIR ----------------------
    // The PTX is hand-authored and lives in tools/oxide-decode-attn/.
    // It contains oxide_decode_attn, oxide_decode_attn_kpar, and oxide_decode_attn_batch.
    {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tools/oxide-decode-attn/oxide_decode_attn.ptx");
        let dst = std::path::Path::new(&out_dir).join("oxide_decode_attn.ptx");
        std::fs::copy(&src, &dst)
            .unwrap_or_else(|e| panic!("build.rs: failed to copy oxide_decode_attn.ptx: {e}"));
        println!("cargo:rerun-if-changed=../tools/oxide-decode-attn/oxide_decode_attn.ptx");
    }

    // -- oxide-gemv: compile Q2_0 GEMV kernel with rustc-codegen-cuda ---------
    // When the `oxide-gemv` feature is requested and `cargo-oxide` is in PATH,
    // we build `tools/oxide-gemv` with `cargo oxide build`, then extract the
    // embedded PTX from the compiled binary and write it to OUT_DIR.
    //
    // Failure is non-fatal: the `OxideQ2Gemv::try_load` constructor returns
    // `None` when the PTX is absent, and the cuTile kernel is used as fallback.
    if std::env::var("CARGO_FEATURE_OXIDE_GEMV").is_ok() {
        build_oxide_q2_gemv(&out_dir);
        build_oxide_q4k_gemv(&out_dir);
        build_oxide_q6k_gemv(&out_dir);
        build_oxide_argmax(&out_dir);
        build_oxide_moe_route(&out_dir);
    } else {
        // oxide_argmax.ptx must exist for include_bytes! in greedy_argmax.rs
        // even when the feature is off: an empty file makes the runtime
        // loader fall back to the hand-written PTX (same semantics as the
        // feature being off).
        ensure_ptx_file(
            &std::path::Path::new(&out_dir).join("oxide_argmax.ptx"),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("tools/oxide-argmax/oxide_argmax.ptx"),
        );
        // Same for oxide_moe_route.ptx (moe_route_ptx.rs is cutile-gated,
        // independent of the oxide-gemv feature).
        ensure_ptx_file(
            &std::path::Path::new(&out_dir).join("oxide_moe_route.ptx"),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("tools/oxide-moe-route/oxide_moe_route.ptx"),
        );
    }

    // -- stub-PTX guard (2026-12-10 benchmig) ----------------------------------
    // The oxide kernel PTX files are include_bytes!-embedded at COMPILE time:
    // a present-but-trivial file (a stray copy of a stub, a truncated write)
    // is baked in permanently and NO out-dir copy can fix it post-hoc -- the
    // 2026-12-09 fresh-worktree trap (argmax/NaN intact, bits_sum garbage).
    // An EMPTY file stays the documented non-fatal fallback (try_load returns
    // None, cuTile takes over); anything non-empty but implausibly small is a
    // stub and fails the build with the remediation.
    const MIN_CREDIBLE_PTX: u64 = 4096;
    for name in [
        "oxide_q4k_gemv.ptx",
        "oxide_q6k_gemv.ptx",
        "oxide_q2_gemv.ptx",
        "oxide_decode_attn.ptx",
    ] {
        let p = std::path::Path::new(&out_dir).join(name);
        if let Ok(meta) = std::fs::metadata(&p) {
            let len = meta.len();
            if len > 0 && len < MIN_CREDIBLE_PTX {
                panic!(
                    "tempura-kernels build.rs: {name} in OUT_DIR is {len} bytes -- a stub PTX \
                     embedded at COMPILE time bakes in permanently (include_bytes!) and cannot \
                     be fixed by out-dir copies.  Delete it and regenerate the real PTX with \
                     `scripts/gpu-remote.sh oxide` (or copy tools/oxide-*/target/release/* \
                     from a host that built them), then rebuild tempura-kernels."
                );
            }
        }
    }

    // -- stale-embed guard (2026-12-28, the #23 GB10 window bisect) -----------
    // A FULL-SIZE stale oxide_q4k_gemv.ptx sails past the stub guard above
    // whichever way it reached OUT_DIR (extracted from a stale binary, the
    // crate-root fallback copy, or a leftover from an earlier build) — and
    // once include_bytes! bakes it in, it silently corrupts every
    // quantize_q8_1_window caller. Verify EVERY non-empty q4k embed here, so
    // the crate-root fallback verifies what it copies and a stale OUT_DIR
    // file fails the build instead of the eval. FAIL-CLOSED: a verified
    // embed prints its md5 for the operator; a stale one panics with the
    // remediation. Empty stays the documented non-fatal fallback.
    if std::env::var("CARGO_FEATURE_OXIDE_GEMV").is_ok() {
        let p = std::path::Path::new(&out_dir).join("oxide_q4k_gemv.ptx");
        // The embed file is a COMPILE input (include_bytes!) that cargo does
        // not otherwise track: without this, an out-of-band swap of the
        // OUT_DIR PTX after a successful build would silently re-embed at
        // the next crate recompile with build.rs never re-running (the
        // d33b "baked OUT_DIR" contamination path). Declaring it
        // rerun-if-changed makes ANY change re-run this script -- and the
        // verification above -- before the new bytes can bake in. This also
        // un-sticks the 2026-12-10f trap's remediation: copying a good
        // crate-root PTX over an empty embed now triggers a rebuild.
        println!("cargo:rerun-if-changed={}", p.display());
        if let Ok(bytes) = std::fs::read(&p) {
            if let Err(reason) = verify_q4k_embed(&bytes) {
                panic!(
                    "tempura-kernels build.rs: refusing to embed a stale oxide PTX -- \
                     OUT_DIR/oxide_q4k_gemv.ptx ({} bytes) failed verification.\n  {reason}",
                    bytes.len()
                );
            }
            if !bytes.is_empty() {
                eprintln!(
                    "build.rs: oxide_q4k_gemv.ptx embed verified -- {}",
                    q4k_embed_provenance(&bytes)
                );
            }
        }
    }
}

/// Ensure `ptx_path` exists so `include_bytes!` in the host wrappers
/// compiles.  Called after a failed/absent binary extraction: fall back to
/// the crate-root PTX left by `scripts/gpu-remote.sh oxide` (or a manual
/// `cargo oxide build`), and finally write an EMPTY file -- the runtime
/// `try_load` constructors return `None` for empty PTX and the cuTile
/// fallback is used (non-fatal, same semantics as the feature being off).
/// The crate-root copy is a TRUSTED-INPUT SEAM: whatever it hands over gets
/// verified after this function returns (the stale-embed guard in main(),
/// shared with the runtime via src/oxide_ptx_fingerprint.rs) — a stale
/// crate-root PTX fails the build LOUD instead of baking in (the mma16
/// round shipped a stale copy this way and produced the #23 m>16 false
/// alarm; empty stays the documented fallback).
///
/// WHY this matters (2026-11-15): a fresh fingerprinted OUT_DIR on a host
/// without the oxide binaries produced a MISSING ptx -> include_bytes!
/// hard-failed the build OR (with a stale OUT_DIR) embedded whatever old
/// PTX happened to be there.  The serving binary built WITHOUT the
/// oxide-gemv feature silently ran every Q4K projection on the slow cuTile
/// fallback (0.5 s/step at m=6 -- 92% of GPU time in nsys) while the
/// bench-gpu binary (feature-unified) ran the oxide kernels.
fn ensure_ptx_file(ptx_path: &std::path::Path, crate_root_ptx: &std::path::Path) {
    if ptx_path.exists() {
        return;
    }
    if let Ok(bytes) = std::fs::read(crate_root_ptx) {
        if !bytes.is_empty() {
            let _ = std::fs::write(ptx_path, &bytes);
            eprintln!(
                "build.rs: copied {} -> {}",
                crate_root_ptx.display(),
                ptx_path.display()
            );
            return;
        }
    }
    let _ = std::fs::write(ptx_path, b"");
    eprintln!(
        "build.rs: {} missing and no crate-root PTX at {} -- wrote an empty file \
         (oxide kernel disabled at runtime; run scripts/gpu-remote.sh oxide)",
        ptx_path.display(),
        crate_root_ptx.display()
    );
}

// A cached oxide binary from a previous `cargo oxide build` is STALE when the
// kernel source is newer (the 2026-12-01 stale-PTX incident: the q2-gpu
// retarget changed src/main.rs, build.rs re-ran via rerun-if-changed, but the
// exists()-only check extracted the PRE-RETARGET gen-1 PTX from the old
// binary -> smem overflow / DriverError 700 at module load).
fn oxide_binary_stale(oxide_crate_dir: &std::path::Path, oxide_binary: &std::path::Path) -> bool {
    let src_newer = |p: &std::path::Path| match (p.metadata(), oxide_binary.metadata()) {
        (Ok(s), Ok(b)) => s
            .modified()
            .map_or(true, |sm| b.modified().map_or(true, |bm| sm > bm)),
        _ => true,
    };
    src_newer(&oxide_crate_dir.join("src/main.rs"))
        || src_newer(&oxide_crate_dir.join("Cargo.toml"))
}

fn build_oxide_q2_gemv(out_dir: &str) {
    use std::path::Path;
    use std::process::Command;

    // Path to the oxide-gemv standalone crate (relative to workspace root).
    let oxide_crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent() // kernels/ -> workspace root
        .unwrap()
        .join("tools/oxide-gemv");

    // PTX destination.
    let ptx_path = Path::new(out_dir).join("oxide_q2_gemv.ptx");

    // Trigger rebuild when the oxide kernel source changes.
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("src/main.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("Cargo.toml").display()
    );

    // Check if the oxide binary already exists from a previous `cargo oxide build`.
    // If it does, just extract the PTX. If not, run `cargo oxide build` first.
    let oxide_binary = oxide_crate_dir.join("target/release/oxide-gemv");

    if !oxide_binary.exists() || oxide_binary_stale(&oxide_crate_dir, &oxide_binary) {
        // Run `cargo oxide build` to compile the kernel.
        eprintln!("build.rs: running `cargo oxide build` for oxide_q2_gemv kernel...");
        let status = Command::new("cargo")
            // cargo-oxide >= 0.4.0 rejects `--manifest-path` (found
            // 2026-12-02 on fishtank: "unexpected argument"); run from the
            // crate dir instead, which every driver version accepts.
            .current_dir(&oxide_crate_dir)
            .args(["oxide", "build"])
            .status();

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "build.rs: `cargo oxide build` failed (exit {:?}); \
                     oxide Q2_0 GEMV kernel disabled",
                    s.code()
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv.ptx"));
            }
            Err(e) => {
                eprintln!(
                    "build.rs: failed to invoke `cargo oxide build` ({e}); \
                     oxide Q2_0 GEMV kernel disabled"
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv.ptx"));
            }
        }
    }

    if !oxide_binary.exists() {
        eprintln!("build.rs: oxide binary not found after build; oxide kernel disabled");
        return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv.ptx"));
    }

    // Extract PTX from the compiled binary using Python.
    // The PTX is embedded in the `.oxart` ELF section as tag+content.
    let binary = &oxide_binary;

    let extract_script = r#"
import sys, struct

with open(sys.argv[1], 'rb') as f:
    data = f.read()

# Parse the .oxart OXIDEART container (oxide-artifacts crate format:
# 32-byte header, 24-byte payload records with exact data offset/len).
# The old find-tag-then-scan-to-NUL heuristic broke twice against
# cargo-oxide 0.4.0 binaries (NUL padding after the tag -> empty
# extraction; no NUL terminator before the next record -> trailing junk
# that fails cuModuleLoadData with rc=218). Found 2026-12-02.
want = b'oxide_gemv.ptx'
pos = data.find(b'OXIDEART')
while pos != -1:
    if pos + 32 > len(data):
        break
    version, hlen = struct.unpack_from('<HH', data, pos + 8)
    if hlen != 32 or version not in (1, 2):
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    (total,) = struct.unpack_from('<I', data, pos + 12)
    blob = data[pos:pos + total]
    if len(blob) < total:
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    name_len, target_len, payload_count, _entries = struct.unpack_from('<HHHH', blob, 16)
    cur = 32 + name_len + target_len
    for idx in range(payload_count):
        rec = cur + idx * 24
        doff, dlen, noff = struct.unpack_from('<III', blob, rec + 4)
        (nlen,) = struct.unpack_from('<H', blob, rec + 16)
        if blob[noff:noff + nlen] == want:
            sys.stdout.buffer.write(blob[doff:doff + dlen])
            sys.exit(0)
    pos = data.find(b'OXIDEART', pos + 1)
print('payload %s not found in .oxart section' % want.decode(), file=sys.stderr)
sys.exit(1)
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(extract_script)
        .arg(binary.to_str().unwrap())
        .output();

    match output {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            std::fs::write(&ptx_path, &out.stdout).unwrap();
            eprintln!(
                "build.rs: oxide PTX extracted -> {} ({} bytes)",
                ptx_path.display(),
                out.stdout.len()
            );
        }
        Ok(out) => {
            eprintln!(
                "build.rs: PTX extraction failed; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) => {
            eprintln!("build.rs: python3 not available ({e}); oxide kernel disabled");
        }
    }
    ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv.ptx"));
}

fn build_oxide_q4k_gemv(out_dir: &str) {
    use std::path::Path;
    use std::process::Command;

    let oxide_crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tools/oxide-gemv-q4k");

    let ptx_path = Path::new(out_dir).join("oxide_q4k_gemv.ptx");

    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("src/main.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("Cargo.toml").display()
    );

    let oxide_binary = oxide_crate_dir.join("target/release/oxide-gemv-q4k");

    if !oxide_binary.exists() || oxide_binary_stale(&oxide_crate_dir, &oxide_binary) {
        eprintln!("build.rs: running `cargo oxide build` for oxide_q4k_gemv kernel...");
        let status = Command::new("cargo")
            // cargo-oxide >= 0.4.0 rejects `--manifest-path` (found
            // 2026-12-02 on fishtank: "unexpected argument"); run from the
            // crate dir instead, which every driver version accepts.
            .current_dir(&oxide_crate_dir)
            .args(["oxide", "build"])
            .status();

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "build.rs: `cargo oxide build` for Q4K failed (exit {:?}); \
                     oxide Q4_K GEMV kernel disabled",
                    s.code()
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q4k.ptx"));
            }
            Err(e) => {
                eprintln!(
                    "build.rs: failed to invoke `cargo oxide build` for Q4K ({e}); \
                     oxide Q4_K GEMV kernel disabled"
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q4k.ptx"));
            }
        }
    }

    if !oxide_binary.exists() {
        eprintln!("build.rs: oxide-gemv-q4k binary not found after build; Q4K kernel disabled");
        return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q4k.ptx"));
    }

    let extract_script = r#"
import sys, struct

with open(sys.argv[1], 'rb') as f:
    data = f.read()

want = b'oxide_gemv_q4k.ptx'
pos = data.find(b'OXIDEART')
while pos != -1:
    if pos + 32 > len(data):
        break
    version, hlen = struct.unpack_from('<HH', data, pos + 8)
    if hlen != 32 or version not in (1, 2):
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    (total,) = struct.unpack_from('<I', data, pos + 12)
    blob = data[pos:pos + total]
    if len(blob) < total:
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    name_len, target_len, payload_count, _entries = struct.unpack_from('<HHHH', blob, 16)
    cur = 32 + name_len + target_len
    for idx in range(payload_count):
        rec = cur + idx * 24
        doff, dlen, noff = struct.unpack_from('<III', blob, rec + 4)
        (nlen,) = struct.unpack_from('<H', blob, rec + 16)
        if blob[noff:noff + nlen] == want:
            sys.stdout.buffer.write(blob[doff:doff + dlen])
            sys.exit(0)
    pos = data.find(b'OXIDEART', pos + 1)
print('payload %s not found in .oxart section' % want.decode(), file=sys.stderr)
sys.exit(1)
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(extract_script)
        .arg(oxide_binary.to_str().unwrap())
        .output();

    match output {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            std::fs::write(&ptx_path, &out.stdout).unwrap();
            eprintln!(
                "build.rs: oxide Q4K PTX extracted -> {} ({} bytes)",
                ptx_path.display(),
                out.stdout.len()
            );
        }
        Ok(out) => {
            eprintln!(
                "build.rs: Q4K PTX extraction failed; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) => {
            eprintln!("build.rs: python3 not available ({e}); Q4K oxide kernel disabled");
        }
    }
    ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q4k.ptx"));
}

fn build_oxide_q6k_gemv(out_dir: &str) {
    use std::path::Path;
    use std::process::Command;

    let oxide_crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tools/oxide-gemv-q6k");

    let ptx_path = Path::new(out_dir).join("oxide_q6k_gemv.ptx");

    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("src/main.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("Cargo.toml").display()
    );

    let oxide_binary = oxide_crate_dir.join("target/release/oxide-gemv-q6k");

    if !oxide_binary.exists() || oxide_binary_stale(&oxide_crate_dir, &oxide_binary) {
        eprintln!("build.rs: running `cargo oxide build` for oxide_q6k_gemv kernel...");
        let status = Command::new("cargo")
            // cargo-oxide >= 0.4.0 rejects `--manifest-path` (found
            // 2026-12-02 on fishtank: "unexpected argument"); run from the
            // crate dir instead, which every driver version accepts.
            .current_dir(&oxide_crate_dir)
            .args(["oxide", "build"])
            .status();

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "build.rs: `cargo oxide build` for Q6K failed (exit {:?}); \
                     oxide Q6_K GEMV kernel disabled",
                    s.code()
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q6k.ptx"));
            }
            Err(e) => {
                eprintln!(
                    "build.rs: failed to invoke `cargo oxide build` for Q6K ({e}); \
                     oxide Q6_K GEMV kernel disabled"
                );
                return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q6k.ptx"));
            }
        }
    }

    if !oxide_binary.exists() {
        eprintln!("build.rs: oxide-gemv-q6k binary not found after build; Q6K kernel disabled");
        return ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q6k.ptx"));
    }

    let extract_script = r#"
import sys, struct

with open(sys.argv[1], 'rb') as f:
    data = f.read()

want = b'oxide_gemv_q6k.ptx'
pos = data.find(b'OXIDEART')
while pos != -1:
    if pos + 32 > len(data):
        break
    version, hlen = struct.unpack_from('<HH', data, pos + 8)
    if hlen != 32 or version not in (1, 2):
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    (total,) = struct.unpack_from('<I', data, pos + 12)
    blob = data[pos:pos + total]
    if len(blob) < total:
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    name_len, target_len, payload_count, _entries = struct.unpack_from('<HHHH', blob, 16)
    cur = 32 + name_len + target_len
    for idx in range(payload_count):
        rec = cur + idx * 24
        doff, dlen, noff = struct.unpack_from('<III', blob, rec + 4)
        (nlen,) = struct.unpack_from('<H', blob, rec + 16)
        if blob[noff:noff + nlen] == want:
            sys.stdout.buffer.write(blob[doff:doff + dlen])
            sys.exit(0)
    pos = data.find(b'OXIDEART', pos + 1)
print('payload %s not found in .oxart section' % want.decode(), file=sys.stderr)
sys.exit(1)
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(extract_script)
        .arg(oxide_binary.to_str().unwrap())
        .output();

    match output {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            std::fs::write(&ptx_path, &out.stdout).unwrap();
            eprintln!(
                "build.rs: oxide Q6K PTX extracted -> {} ({} bytes)",
                ptx_path.display(),
                out.stdout.len()
            );
        }
        Ok(out) => {
            eprintln!(
                "build.rs: Q6K PTX extraction failed; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) => {
            eprintln!("build.rs: python3 not available ({e}); Q6K oxide kernel disabled");
        }
    }
    ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_gemv_q6k.ptx"));
}

// Lean-verified greedy argmax (tools/oxide-argmax, the #1891/#1892 port of
// the hand-written PTX kernel). Same build/extract pattern as the GEMV
// crates; failure is non-fatal and the runtime loader falls back to the
// in-tree PTX string (greedy_argmax.rs).
fn build_oxide_argmax(out_dir: &str) {
    use std::path::Path;
    use std::process::Command;

    let oxide_crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tools/oxide-argmax");

    let ptx_path = Path::new(out_dir).join("oxide_argmax.ptx");

    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("src/main.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("Cargo.toml").display()
    );

    let oxide_binary = oxide_crate_dir.join("target/release/oxide-argmax");

    if !oxide_binary.exists() || oxide_binary_stale(&oxide_crate_dir, &oxide_binary) {
        eprintln!("build.rs: running `cargo oxide build` for oxide_argmax kernel...");
        let status = Command::new("cargo")
            // cargo-oxide >= 0.4.0 rejects `--manifest-path`; run from the
            // crate dir instead.
            .current_dir(&oxide_crate_dir)
            .args(["oxide", "build"])
            .status();

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "build.rs: `cargo oxide build` for argmax failed (exit {:?}); \
                     verified argmax kernel disabled",
                    s.code()
                );
                ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_argmax.ptx"));
                return;
            }
            Err(e) => {
                eprintln!(
                    "build.rs: failed to invoke `cargo oxide build` for argmax ({e}); \
                     verified argmax kernel disabled"
                );
                ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_argmax.ptx"));
                return;
            }
        }
    }

    if !oxide_binary.exists() {
        eprintln!("build.rs: oxide-argmax binary not found after build; verified argmax disabled");
        ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_argmax.ptx"));
        return;
    }

    let extract_script = r#"
import sys, struct

with open(sys.argv[1], 'rb') as f:
    data = f.read()

want = b'oxide_argmax.ptx'
pos = data.find(b'OXIDEART')
while pos != -1:
    if pos + 32 > len(data):
        break
    version, hlen = struct.unpack_from('<HH', data, pos + 8)
    if hlen != 32 or version not in (1, 2):
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    (total,) = struct.unpack_from('<I', data, pos + 12)
    blob = data[pos:pos + total]
    if len(blob) < total:
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    name_len, target_len, payload_count, _entries = struct.unpack_from('<HHHH', blob, 16)
    cur = 32 + name_len + target_len
    for idx in range(payload_count):
        rec = cur + idx * 24
        doff, dlen, noff = struct.unpack_from('<III', blob, rec + 4)
        (nlen,) = struct.unpack_from('<H', blob, rec + 16)
        if blob[noff:noff + nlen] == want:
            sys.stdout.buffer.write(blob[doff:doff + dlen])
            sys.exit(0)
    pos = data.find(b'OXIDEART', pos + 1)
print('payload %s not found in .oxart section' % want.decode(), file=sys.stderr)
sys.exit(1)
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(extract_script)
        .arg(oxide_binary.to_str().unwrap())
        .output();

    match output {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            std::fs::write(&ptx_path, &out.stdout).unwrap();
            eprintln!(
                "build.rs: oxide argmax PTX extracted -> {} ({} bytes)",
                ptx_path.display(),
                out.stdout.len()
            );
        }
        Ok(out) => {
            eprintln!(
                "build.rs: argmax PTX extraction failed; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) => {
            eprintln!("build.rs: python3 not available ({e}); verified argmax disabled");
        }
    }
    ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_argmax.ptx"));
}

// Rust-level oxide MoE router (tools/oxide-moe-route, the port of the
// hand-written moe_route_sm120 PTX kernel). Same build/extract pattern as
// the other oxide crates; failure is non-fatal and the runtime loader
// falls back to the in-tree PTX string (moe_route_ptx.rs).
fn build_oxide_moe_route(out_dir: &str) {
    use std::path::Path;
    use std::process::Command;

    let oxide_crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tools/oxide-moe-route");

    let ptx_path = Path::new(out_dir).join("oxide_moe_route.ptx");

    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("src/main.rs").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        oxide_crate_dir.join("Cargo.toml").display()
    );

    let oxide_binary = oxide_crate_dir.join("target/release/oxide-moe-route");

    if !oxide_binary.exists() || oxide_binary_stale(&oxide_crate_dir, &oxide_binary) {
        eprintln!("build.rs: running `cargo oxide build` for oxide_moe_route kernel...");
        let status = Command::new("cargo")
            .current_dir(&oxide_crate_dir)
            .args(["oxide", "build"])
            .status();

        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "build.rs: `cargo oxide build` for moe_route failed (exit {:?}); \
                     oxide moe_route kernel disabled",
                    s.code()
                );
                ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_moe_route.ptx"));
                return;
            }
            Err(e) => {
                eprintln!(
                    "build.rs: failed to invoke `cargo oxide build` for moe_route ({e}); \
                     oxide moe_route kernel disabled"
                );
                ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_moe_route.ptx"));
                return;
            }
        }
    }

    if !oxide_binary.exists() {
        eprintln!(
            "build.rs: oxide-moe-route binary not found after build; oxide moe_route disabled"
        );
        ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_moe_route.ptx"));
        return;
    }

    let extract_script = r#"
import sys, struct

with open(sys.argv[1], 'rb') as f:
    data = f.read()

want = b'oxide_moe_route.ptx'
pos = data.find(b'OXIDEART')
while pos != -1:
    if pos + 32 > len(data):
        break
    version, hlen = struct.unpack_from('<HH', data, pos + 8)
    if hlen != 32 or version not in (1, 2):
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    (total,) = struct.unpack_from('<I', data, pos + 12)
    blob = data[pos:pos + total]
    if len(blob) < total:
        pos = data.find(b'OXIDEART', pos + 1)
        continue
    name_len, target_len, payload_count, _entries = struct.unpack_from('<HHHH', blob, 16)
    cur = 32 + name_len + target_len
    for idx in range(payload_count):
        rec = cur + idx * 24
        doff, dlen, noff = struct.unpack_from('<III', blob, rec + 4)
        (nlen,) = struct.unpack_from('<H', blob, rec + 16)
        if blob[noff:noff + nlen] == want:
            sys.stdout.buffer.write(blob[doff:doff + dlen])
            sys.exit(0)
    pos = data.find(b'OXIDEART', pos + 1)
print('payload %s not found in .oxart section' % want.decode(), file=sys.stderr)
sys.exit(1)
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(extract_script)
        .arg(oxide_binary.to_str().unwrap())
        .output();

    match output {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            std::fs::write(&ptx_path, &out.stdout).unwrap();
            eprintln!(
                "build.rs: oxide moe_route PTX extracted -> {} ({} bytes)",
                ptx_path.display(),
                out.stdout.len()
            );
        }
        Ok(out) => {
            eprintln!(
                "build.rs: moe_route PTX extraction failed; stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(e) => {
            eprintln!("build.rs: python3 not available ({e}); oxide moe_route disabled");
        }
    }
    ensure_ptx_file(&ptx_path, &oxide_crate_dir.join("oxide_moe_route.ptx"));
}

fn e8m0_to_f32_half_build(x: u8) -> f32 {
    // Matches ggml_e8m0_to_fp32_half: 2^(x-128).
    // x < 2: denormal bit patterns; x >= 2: normalized with exponent (x-1).
    let bits: u32 = if x < 2 {
        0x00200000u32 << x
    } else {
        (x as u32 - 1) << 23
    };
    f32::from_bits(bits)
}

fn ue4m3_to_f32_build(x: u8) -> f32 {
    // Matches ggml_ue4m3_to_fp32: UE4M3 unsigned (4 exp bits, bias=7; 3 mantissa bits).
    // Returns raw * 0.5 to match kvalues_mxfp4 convention (kvalues = 2 x E2M1_float).
    if x == 0 || x == 0x7F {
        return 0.0f32;
    }
    let exp = (x >> 3) & 0xF;
    let man = x & 0x7;
    let raw: f32 = if exp == 0 {
        // subnormal: man * 2^(-9)
        (man as f32) * (1.0f32 / 512.0f32)
    } else {
        // normalized: (1 + man/8) * 2^(exp-7)
        (1.0f32 + (man as f32) / 8.0f32) * (2.0f32.powi(exp as i32 - 7))
    };
    raw * 0.5f32
}

fn gelu_f32_build(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    const GELU_COEF_A: f32 = 0.044715;
    if x.is_nan() {
        return x;
    }
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

fn gelu_quick_f32_build(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    x * (1.0 / (1.0 + (-1.702_f32 * x).exp()))
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return (sign << 15) | (0x1f << 10) | ((mant >> 13) as u16 & 0x3ff);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return (sign << 15) | (0x1f << 10);
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign << 15;
        }
        let m = (mant | 0x800000) >> (1 - new_exp + 13);
        return (sign << 15) | (m as u16 & 0x3ff);
    }
    let truncated = (mant >> 13) as u16 & 0x3ff;
    let remainder = mant & 0x1fff;
    let round_up = remainder > 0x1000 || (remainder == 0x1000 && (truncated & 1) != 0);
    let mut h = (sign << 15) | ((new_exp as u16) << 10) | truncated;
    if round_up {
        h += 1;
    }
    h
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = 0u32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e += 1;
        }
        return f32::from_bits((sign << 31) | ((127 - 15 + 1 - e) << 23) | ((m & 0x3ff) << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13))
}
