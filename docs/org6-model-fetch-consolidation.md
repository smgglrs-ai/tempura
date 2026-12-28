# org #6 — the model-fetch consolidation: design

Two full implementations existed: tempura's `model/` crate (~540 LOC;
HF-only; blocking reqwest; owns the LOAD-BEARING store layout) and
noren's `navra-model-hub` (~2,100 LOC; `ModelTransport` trait,
streaming `pull_to_file`, HF/OCI/ollama backends, content-addressed
cache with digest pinning). The consolidation (org #6): the hub
becomes the org model-fetch crate; tempura delegates fetch to it
behind a store-layout adapter that preserves `~/.cache/tempura/models`
byte-for-byte. HIGH value / MEDIUM risk — the risk center is the
store layout, which gpu-remote, 40+ gate scripts, `/data/models` and
the GB10 bundles all reference.

## 1. The home decision: navra-model-hub STAYS in noren

> **AMENDED (owner ruling, 2026-12-28, org #6 issuecomment-8162482490):
> the hub gets ITS OWN REPO.** navra-model-hub graduates to
> `smgglrs-ai/model-hub` (the openai-wire/tp-ring org-crate pattern),
> the `navra-` prefix shed per the graduation convention. The reasoning
> below is the historical record of the staged decision it supersedes —
> the adapter contract (§2-§5) stands UNCHANGED; only the pin target
> moves (the git dep points at the new repo's tag `v0.1.0` instead of a
> noren branch) and an extraction step is added (the crate leaves the
> noren workspace; noren's remaining consumers pin the same tag). The
> noren-side seam branch (`org6-hub-public-transport` @ b3571ff4) is
> superseded — its one line is folded into the extracted crate.

Weighed: its own repo (the openai-wire/tp-ring org-crate pattern) vs
staying in noren. **Stays.** The reasons, in decision order:

1. **The konro shrink KEEP-lists it** (`konro/docs/graduation/
   step3-design.md`: model-hub is on the "stay" list with 4 tests)
   and hangs a riding condition on it (shrink step S1: the
   registry-2 URL fixes). Extracting now would amend the shrink plan
   mid-flight and move S1's target to a repo that does not exist.
2. **noren is PUBLIC.** A tempura git dep on `smgglrs-ai/noren`
   resolves anonymously in CI — the konro step-3 P1/P2
   private-repo-PAT problem class does not exist for this flip.
3. **The repo-creation blocker.** The owner creates org repos (the
   session PAT gets 403 — org #4 and org #7 both hit it); tp-ring's
   flip has been queued on that owner action since 2026-12-26.
   Queueing #6 behind a NEW repo creation would couple this flip to
   an owner action the consolidation does not need.
4. **The hub is a leaf crate** (zero navra deps), so the git dep's
   BUILD graph is tiny even though the noren clone is 182 MiB (cargo
   caches it; a cold CI clone is ~15 s).
5. noren stays a consumer itself (navra-server's `cmd_model`), so
   co-location keeps the round-trip cheap.

Extraction to its own repo remains a **recorded follow-up trigger**:
a third consumer outside noren/tempura, or a reversal of the shrink,
re-opens the decision. Nothing in this design blocks it — the
consumer pin is one Cargo.toml line either way.

The seam change noren needs is ONE LINE: `pub use
transport::huggingface::HuggingFaceTransport;` (branch
`org6-hub-public-transport` @ b3571ff4, additive visibility only,
43/0 + clippy clean). Everything else the adapter uses — `ModelUri`,
`ModelTransport::pull_to_file`, `PullProgress` — was already public.

## 2. The adapter: tempura-side, in `model/src/hub.rs`

The division of labor: **the hub supplies the fetch engine; tempura
keeps the layout.** The adapter drives per-file pulls (`hf://org/repo/
<file>` URIs) straight into the tempura store layout — NOT through
the hub's content-addressed cache (double-storing multi-GB weights
and risking dangling symlink refs is exactly the failure mode the
adapter exists to avoid).

- `model/src/store.rs` — **UNTOUCHED.** `ModelStore`, `ModelEntry`,
  `manifest.json` writing, `list`/`get` semantics are the byte
  contract.
- `model/src/inspect.rs` — **UNTOUCHED.** GGUF/safetensors inspection
  goes through tempura-engine's loaders; nothing to consolidate.
- `model/src/hub.rs` — rewritten internals, same public surface:
  `pub fn pull(&store, &repo_id) -> Result<ModelEntry, ModelError>`.
  A private `RepoFileFetcher` trait is the seam (production impl
  wraps the hub transport behind a current-thread tokio runtime; the
  golden suite injects a fixture fetcher — no network, deterministic).
- CLI (`pull`/`list`/`inspect`) and tempura-server links are
  unchanged; `tempura-model` drops its direct `reqwest` dep (the
  fetch stack becomes the hub's reqwest 0.13 + rustls — reviewed
  lock delta; `tools/bench`/`compare`/`integration` keep their own
  reqwest 0.12 blocking pins, so the two majors coexist).

## 3. The compatibility contract (what the golden suite pins)

Every byte of the layout that anything in the org observes:

1. **Root geometry.** `dirs::cache_dir()/tempura/models`
   (XDG_CACHE_HOME respected) — unchanged; `store.rs` is not touched.
2. **Name mangling.** `name = repo_id.replace('/', "--")`;
   `model_dir = root/<name>`.
3. **manifest.json bytes.** `serde_json::to_string_pretty(ModelEntry)`
   in struct field order — `name, repo_id, path, format, size_bytes,
   architecture, quantization` — with `quantization: null` on pull.
   Pinned against a frozen literal.
4. **size_bytes semantics.** The directory byte-size at manifest
   time, computed BEFORE the manifest is written — the manifest never
   counts itself; foreign files (sha.txt sidecars) DO count. Pinned.
5. **The pull fingerprint.** For a given repo state the exact file
   set on disk: `config.json`, `tokenizer.json`,
   `tokenizer_config.json` (best-effort, skip on any fetch error);
   `model.safetensors` when present (fetch-as-probe: one GET replaces
   the old HEAD+GET pair), else `model.safetensors.index.json` + the
   weight_map shards sorted+deduped (hard-fail on shard error — the
   old `download_file` semantics, including skip-if-exists); the
   index file is written before shards are pulled and survives a
   shard failure (no manifest written in that case).
6. **Idempotent re-pull.** Existing weight files are never
   re-downloaded; metadata files are re-fetched and overwritten (the
   old behavior, reproduced exactly).
7. **Foreign content is untouchable.** Bare GGUFs at the store root,
   externally-downloaded model dirs, `sha.txt` sidecars (the
   `/data/qwen4` operator convention: `sha256sum`-format lines +
   `SHA-DONE` terminator) — pull never reads, moves, or deletes them.
   The real fishtank store shape (bare GGUFs + `*-GGUF/` +
   `eagle3-*` dirs, zero manifest.json subdirs — `tempura pull` was
   never the tool that populated it) is the fixture for the
   read-geometry golden test.
8. **list() semantics.** Only subdirs with a parseable manifest.json
   list, sorted by name.

## 4. Recorded behavior deltas (deliberate, fail-closed)

- **Degenerate repo ids** (`no-slash`, 3+ components): old pull built
  nonsense URLs and silently wrote an `format: "unknown"` manifest;
  the adapter rejects them (the hub's URI shape is `org/repo`). Fail
  closed, pinned by test.
- **The safetensors corner.** Local `model.safetensors` present +
  remote repo since reshaped to shards: old code re-probed the
  remote (HEAD 404) and downloaded the shards alongside the stale
  file — a mixed dir; the adapter's fetch-as-probe keeps the local
  file and skips the index arm. Pinned by test; arguably better.
- **HF_TOKEN support** (from the hub transport): `tempura pull` gains
  private-repo pulls. Additive capability.
- **User-Agent.** Old client sent `tempura/<ver>`; the hub transport
  sends the reqwest default. Cosmetic, wire-side only.
- **The fail-open quirk KEPT for compat**: a total network failure on
  the weights arm still degrades to a warning + `format: "unknown"`
  manifest (the old behavior). Hardening is a recorded follow-up, NOT
  smuggled into the consolidation.

## 5. Verification tier

The manifest format + pull fingerprint are wire-format-class
(Tier 0 battery by policy): the golden suite is the empirical gate
and is mandatory per round. No Kani (the store code is serde+fs with
no indexing arithmetic; no harness exists today and none is owed —
any debt goes to `docs/status/verification-debt.md`). Laptop-scoped:
`cargo test -p tempura-model`. The CLI/`cargo check` build proof and
the lock-diff review ride the branch; heavy batteries stay flip-day.

## 6. Sequencing (the three restructurings)

org #7 (tp-ring, staged) and org #6 (this) BOTH touch tempura's
manifest+lock: whichever lands second rebases + regenerates the lock.
konro step-3 (noren↔konro, staged) is disjoint (different repos,
different files); this round's noren-side is a one-line branch that
can merge before or after step-3 (trivially rebaseable). The full
ordered plan with rollback points lives on org #6.
