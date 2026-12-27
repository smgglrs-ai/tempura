use std::fs;
use std::path::{Path, PathBuf};

use crate::store::{ModelEntry, ModelStore};
use crate::ModelError;

/// Metadata files every pull attempts, in the historical order.
const METADATA_FILES: [&str; 3] = ["config.json", "tokenizer.json", "tokenizer_config.json"];

/// The fetch seam over navra-model-hub's HuggingFace transport (org #6).
///
/// The hub is the org model-fetch crate; this adapter keeps tempura's
/// store layout byte-for-byte — the hub supplies fetch, tempura owns
/// the layout. The trait exists so the golden compatibility suite can
/// pin disk-state fingerprints against a fixture fetcher with no
/// network (see `tests` below and
/// docs/org6-model-fetch-consolidation.md for the full contract).
trait RepoFileFetcher {
    /// Stream `{repo_id}/{file}` from the registry to `dest`.
    ///
    /// Errors on any non-success or transport failure; the caller
    /// decides whether that means skip, fall through, or hard fail.
    fn fetch_to(&self, repo_id: &str, file: &str, dest: &Path) -> Result<(), ModelError>;
}

/// Production fetcher: navra-model-hub's HF transport on a dedicated
/// runtime thread. The CLI's `#[tokio::main]` worker cannot host a
/// nested runtime ("cannot start a runtime from within a runtime" —
/// found by the real end-to-end pull), so the adapter owns a thread
/// whose sole job is driving the async transport; `fetch_to` is a
/// blocking send + recv from any calling context.
struct HubFetcher {
    jobs: std::sync::mpsc::Sender<(navra_model_hub::ModelUri, PathBuf)>,
    results: std::sync::mpsc::Receiver<Result<(), ModelError>>,
}

impl HubFetcher {
    fn new() -> Result<Self, ModelError> {
        let (job_tx, job_rx) = std::sync::mpsc::channel::<(navra_model_hub::ModelUri, PathBuf)>();
        let (res_tx, res_rx) = std::sync::mpsc::channel::<Result<(), ModelError>>();
        std::thread::Builder::new()
            .name("tempura-model-fetch".to_string())
            .spawn(move || {
                let transport = navra_model_hub::HuggingFaceTransport::new();
                let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                while let Ok((uri, dest)) = job_rx.recv() {
                    let res = rt
                        .block_on(navra_model_hub::ModelTransport::pull_to_file(
                            &transport, &uri, &dest, None,
                        ))
                        .map_err(|e| ModelError::Download(e.to_string()));
                    if res_tx.send(res).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| ModelError::Io(e.to_string()))?;
        Ok(Self {
            jobs: job_tx,
            results: res_rx,
        })
    }
}

impl RepoFileFetcher for HubFetcher {
    fn fetch_to(&self, repo_id: &str, file: &str, dest: &Path) -> Result<(), ModelError> {
        let uri = navra_model_hub::ModelUri::parse(&format!("hf://{repo_id}/{file}"))
            .map_err(|e| ModelError::Download(e.to_string()))?;
        self.jobs
            .send((uri, dest.to_path_buf()))
            .map_err(|e| ModelError::Io(e.to_string()))?;
        self.results
            .recv()
            .map_err(|e| ModelError::Io(e.to_string()))?
    }
}

/// Pull a model into the store, preserving the store layout exactly.
///
/// Fetches through navra-model-hub; the on-disk contract (paths, file
/// set, manifest bytes) is pinned by the golden suite in this file.
pub fn pull(store: &ModelStore, repo_id: &str) -> Result<ModelEntry, ModelError> {
    let fetcher = HubFetcher::new()?;
    pull_with_fetcher(store, repo_id, &fetcher)
}

fn pull_with_fetcher(
    store: &ModelStore,
    repo_id: &str,
    fetcher: &dyn RepoFileFetcher,
) -> Result<ModelEntry, ModelError> {
    store
        .ensure_dir()
        .map_err(|e| ModelError::Io(e.to_string()))?;

    // The hub's URI shape is org/repo. The old pull accepted any
    // string, built nonsense URLs, and silently wrote an empty
    // `format: "unknown"` manifest for degenerate ids — fail closed
    // instead (recorded delta, org #6 design §4).
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|p| p.is_empty()) {
        return Err(ModelError::Download(format!(
            "repo id must be org/model: {repo_id}"
        )));
    }

    let name = repo_id.replace('/', "--");
    let model_dir = store.model_dir(&name);
    fs::create_dir_all(&model_dir).map_err(|e| ModelError::Io(e.to_string()))?;

    tracing::info!("Downloading {repo_id} to {}", model_dir.display());

    for file in METADATA_FILES {
        match fetch_file(fetcher, repo_id, file, &model_dir.join(file)) {
            Ok(()) => tracing::info!("  Downloaded {file}"),
            Err(_) => tracing::debug!("  {file} not found, skipping"),
        }
    }

    // Fetch-as-probe replaces the old HEAD+GET pair: one GET either
    // lands the file (same disk state as HEAD-then-GET) or fails into
    // the shard-index arm (same as a non-2xx HEAD). A local
    // model.safetensors short-circuits the probe — the local file
    // wins (recorded delta: the old code re-probed the remote and
    // could mix shards into a dir that already holds a single file).
    download_file(
        fetcher,
        repo_id,
        "model.safetensors",
        &model_dir.join("model.safetensors"),
    )
    .or_else(|e| {
        tracing::debug!("  no single model.safetensors ({e}), trying shard index");
        pull_index_arm(fetcher, repo_id, &model_dir)
    })?;

    let total_size = dir_size(&model_dir);

    let format = if model_dir.join("model.safetensors").exists()
        || fs::read_dir(&model_dir).ok().map(|d| {
            d.filter_map(|e| e.ok())
                .any(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"))
        }) == Some(true)
    {
        "safetensors"
    } else {
        "unknown"
    };

    let architecture = fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|data| serde_json::from_str::<serde_json::Value>(&data).ok())
        .and_then(|v| {
            v.get("architectures")?
                .as_array()?
                .first()?
                .as_str()
                .map(|s| s.to_string())
        });

    let entry = ModelEntry {
        name: name.clone(),
        repo_id: repo_id.to_string(),
        path: model_dir.clone(),
        format: format.to_string(),
        size_bytes: total_size,
        architecture,
        quantization: None,
    };

    store
        .save_manifest(&entry)
        .map_err(|e| ModelError::Io(e.to_string()))?;

    Ok(entry)
}

/// The shard-index arm: fetch `model.safetensors.index.json`, then
/// every file its weight_map names (sorted, deduped). A missing index
/// is the old "No safetensors files found" warning — a failed shard
/// download hard-fails the pull with the index left in place.
fn pull_index_arm(
    fetcher: &dyn RepoFileFetcher,
    repo_id: &str,
    model_dir: &Path,
) -> Result<(), ModelError> {
    let index_dest = model_dir.join("model.safetensors.index.json");
    match fetch_file(
        fetcher,
        repo_id,
        "model.safetensors.index.json",
        &index_dest,
    ) {
        Ok(()) => {
            let index_data =
                fs::read_to_string(&index_dest).map_err(|e| ModelError::Io(e.to_string()))?;
            let index: serde_json::Value = serde_json::from_str(&index_data)
                .map_err(|e| ModelError::Download(e.to_string()))?;

            if let Some(weight_map) = index.get("weight_map").and_then(|m| m.as_object()) {
                let mut shard_files: Vec<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str())
                    .map(|s| s.to_string())
                    .collect();
                shard_files.sort();
                shard_files.dedup();

                for shard in &shard_files {
                    download_file(fetcher, repo_id, shard, &model_dir.join(shard))?;
                }
            }
        }
        Err(_) => {
            tracing::warn!("No safetensors files found for {repo_id}");
        }
    }
    Ok(())
}

/// Fetch a metadata file: always (re)fetched, never skipped. Lands
/// via a temp file + rename so a failed fetch leaves any previously
/// downloaded copy intact — matching the old buffered-write behavior.
fn fetch_file(
    fetcher: &dyn RepoFileFetcher,
    repo_id: &str,
    file: &str,
    dest: &Path,
) -> Result<(), ModelError> {
    let tmp = staging_path(dest, file);
    fetcher.fetch_to(repo_id, file, &tmp)?;
    fs::rename(&tmp, dest).map_err(|e| ModelError::Io(e.to_string()))?;
    Ok(())
}

/// Fetch a weights file with the historical resume semantics: an
/// existing destination is never re-downloaded, and any failure is
/// the caller's hard error. Stages through a temp file + rename so a
/// partial download can never masquerade as a complete weight file
/// (the old code's partial-at-dest landmine is gone).
fn download_file(
    fetcher: &dyn RepoFileFetcher,
    repo_id: &str,
    file: &str,
    dest: &Path,
) -> Result<(), ModelError> {
    if dest.exists() {
        tracing::info!("  {} already exists, skipping", dest.display());
        return Ok(());
    }
    fetch_file(fetcher, repo_id, file, dest)
}

fn staging_path(dest: &Path, file: &str) -> PathBuf {
    dest.with_file_name(format!(".pulling-{file}"))
}

fn dir_size(path: &Path) -> u64 {
    fs::read_dir(path)
        .ok()
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Fixture registry fetcher: `files` is the repo content (absent
    /// key = HTTP 404), `fail` names files whose fetch must hard-fail
    /// (the network-error class). Records every request so the suite
    /// can pin the pull fingerprint's exact file set and order.
    struct FixtureFetcher {
        files: HashMap<String, Vec<u8>>,
        fail: Vec<String>,
        requests: Mutex<Vec<String>>,
    }

    impl FixtureFetcher {
        fn new(files: &[(&str, &str)]) -> Self {
            Self {
                files: files
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.as_bytes().to_vec()))
                    .collect(),
                fail: Vec::new(),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn failing(mut self, files: &[&str]) -> Self {
            self.fail = files.iter().map(|s| s.to_string()).collect();
            self
        }

        fn requested(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl RepoFileFetcher for FixtureFetcher {
        fn fetch_to(&self, _repo_id: &str, file: &str, dest: &Path) -> Result<(), ModelError> {
            self.requests.lock().unwrap().push(file.to_string());
            if self.fail.iter().any(|f| f == file) {
                return Err(ModelError::Download(format!("network error on {file}")));
            }
            match self.files.get(file) {
                Some(bytes) => fs::write(dest, bytes).map_err(|e| ModelError::Io(e.to_string())),
                None => Err(ModelError::Download(format!("HTTP 404: {file}"))),
            }
        }
    }

    fn fixture_store() -> (tempfile::TempDir, ModelStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path().to_path_buf());
        store.ensure_dir().unwrap();
        (dir, store)
    }

    const CONFIG: &str = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 8}"#;

    /// The /data/qwen4 operator sidecar convention: sha256sum-format
    /// lines terminated by the SHA-DONE marker.
    const SHA_TXT: &str = "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76  model.safetensors\nSHA-DONE\n";

    fn manifest_of(store: &ModelStore, name: &str) -> String {
        fs::read_to_string(store.model_dir(name).join("manifest.json")).unwrap()
    }

    /// The manifest byte-format pin: field order, pretty-printing,
    /// null quantization, and the size_bytes semantics (directory
    /// bytes at manifest time, the manifest itself excluded, foreign
    /// sidecars included).
    #[test]
    fn golden_manifest_bytes() {
        let (dir, store) = fixture_store();
        let model_dir = store.model_dir("org--model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), CONFIG).unwrap();
        fs::write(model_dir.join("model.safetensors"), [0u8; 4096]).unwrap();
        // Foreign sidecar: counted by size_bytes, never touched.
        fs::write(model_dir.join("sha.txt"), SHA_TXT).unwrap();

        let fetcher = FixtureFetcher::new(&[]);
        let entry = pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        assert_eq!(
            entry.size_bytes,
            CONFIG.len() as u64 + 4096 + SHA_TXT.len() as u64
        );

        let manifest = manifest_of(&store, "org--model");
        let expected = format!(
            "{{\n  \"name\": \"org--model\",\n  \"repo_id\": \"org/model\",\n  \"path\": \"{}\",\n  \"format\": \"safetensors\",\n  \"size_bytes\": {},\n  \"architecture\": \"LlamaForCausalLM\",\n  \"quantization\": null\n}}",
            model_dir.display(),
            entry.size_bytes,
        );
        assert_eq!(manifest, expected);
        assert!(!manifest.ends_with('\n'));

        // Field-order pin: the byte contract is the STRUCT order — a
        // reordered ModelEntry must fail this, not silently reshape
        // every existing store's manifest.
        let pos = |k: &str| manifest.find(&format!("\"{k}\"")).unwrap();
        assert!(
            pos("name") < pos("repo_id")
                && pos("repo_id") < pos("path")
                && pos("path") < pos("format")
                && pos("format") < pos("size_bytes")
                && pos("size_bytes") < pos("architecture")
                && pos("architecture") < pos("quantization")
        );
        drop(dir);
    }

    /// Single-file repo: the exact file set, the fetch order, and a
    /// complete manifest — the canonical pull fingerprint.
    #[test]
    fn golden_single_file_repo() {
        let (dir, store) = fixture_store();
        let fetcher = FixtureFetcher::new(&[
            ("config.json", CONFIG),
            ("tokenizer.json", "{\"tk\": 1}"),
            ("tokenizer_config.json", "{}"),
            ("model.safetensors", "weights-bytes"),
        ]);

        let entry = pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        let model_dir = store.model_dir("org--model");
        let mut on_disk: Vec<String> = fs::read_dir(&model_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        on_disk.sort();
        assert_eq!(
            on_disk,
            vec![
                "config.json",
                "manifest.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
        );
        assert_eq!(
            fetcher.requested(),
            vec![
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
            ]
        );
        assert_eq!(entry.format, "safetensors");
        assert_eq!(entry.architecture.as_deref(), Some("LlamaForCausalLM"));
        assert_eq!(entry.quantization, None);
        assert_eq!(
            entry.size_bytes as usize,
            CONFIG.len() + 9 + 2 + "weights-bytes".len()
        );
        drop(dir);
    }

    /// Sharded repo: index + sorted/deduped shards; the single-file
    /// probe ran (and 404'd) before the index arm.
    #[test]
    fn golden_sharded_repo() {
        let (dir, store) = fixture_store();
        let index = r#"{"weight_map": {
            "b": "shard-2-of-2.safetensors",
            "a": "shard-1-of-2.safetensors",
            "a2": "shard-1-of-2.safetensors"
        }}"#;
        let fetcher = FixtureFetcher::new(&[
            ("config.json", CONFIG),
            ("model.safetensors.index.json", index),
            ("shard-1-of-2.safetensors", "shard-one-bytes"),
            ("shard-2-of-2.safetensors", "shard-two-bytes"),
        ]);

        let entry = pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        let model_dir = store.model_dir("org--model");
        for f in [
            "model.safetensors.index.json",
            "shard-1-of-2.safetensors",
            "shard-2-of-2.safetensors",
        ] {
            assert!(model_dir.join(f).exists(), "missing {f}");
        }
        assert_eq!(
            fetcher.requested(),
            vec![
                "config.json",
                "tokenizer.json",        // 404 -> skipped
                "tokenizer_config.json", // 404 -> skipped
                "model.safetensors",     // 404 -> index arm
                "model.safetensors.index.json",
                "shard-1-of-2.safetensors",
                "shard-2-of-2.safetensors",
            ]
        );
        assert_eq!(entry.format, "safetensors");
        drop(dir);
    }

    /// Repo with no weights at all: the old warn-and-write-manifest
    /// behavior (`format: "unknown"`), reproduced exactly.
    #[test]
    fn golden_missing_weights_warns_and_writes_manifest() {
        let (dir, store) = fixture_store();
        let fetcher = FixtureFetcher::new(&[("config.json", CONFIG)]);

        let entry = pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        assert_eq!(entry.format, "unknown");
        assert!(manifest_of(&store, "org--model").contains("\"format\": \"unknown\""));
        assert_eq!(
            fetcher.requested(),
            vec![
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
                "model.safetensors.index.json",
            ]
        );
        drop(dir);
    }

    /// Re-pull with existing weights: never re-downloaded; metadata
    /// re-fetched (the old overwrite behavior).
    #[test]
    fn golden_re_pull_skips_existing_weights() {
        let (dir, store) = fixture_store();
        let model_dir = store.model_dir("org--model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("model.safetensors"), "SENTINEL").unwrap();
        fs::write(model_dir.join("config.json"), "OLD-CONFIG").unwrap();

        let fetcher = FixtureFetcher::new(&[
            ("config.json", CONFIG),
            ("model.safetensors", "NEW-WEIGHTS"),
        ]);
        pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        // Weights: local sentinel wins, never re-fetched.
        assert_eq!(
            fs::read_to_string(model_dir.join("model.safetensors")).unwrap(),
            "SENTINEL"
        );
        // Metadata: re-fetched and overwritten.
        assert_eq!(
            fs::read_to_string(model_dir.join("config.json")).unwrap(),
            CONFIG
        );
        // The single-file GET short-circuited at the local skip; the
        // metadata 404s still round-tripped (old best-effort shape).
        assert_eq!(
            fetcher.requested(),
            vec!["config.json", "tokenizer.json", "tokenizer_config.json"]
        );
        // No staging residue.
        assert!(!model_dir.join(".pulling-model.safetensors").exists());
        drop(dir);
    }

    /// The recorded corner (org #6 design §4): local single file +
    /// remote since reshaped to shards — the local file wins and the
    /// index arm is skipped (the old code would have mixed shards in).
    #[test]
    fn golden_local_file_beats_reshaped_remote() {
        let (dir, store) = fixture_store();
        let model_dir = store.model_dir("org--model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("model.safetensors"), "SENTINEL").unwrap();

        let index = r#"{"weight_map": {"a": "shard.safetensors"}}"#;
        let fetcher = FixtureFetcher::new(&[
            ("model.safetensors.index.json", index),
            ("shard.safetensors", "shard-bytes"),
        ]);
        pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        assert_eq!(
            fs::read_to_string(model_dir.join("model.safetensors")).unwrap(),
            "SENTINEL"
        );
        assert!(!model_dir.join("model.safetensors.index.json").exists());
        assert!(!model_dir.join("shard.safetensors").exists());
        drop(dir);
    }

    /// A failed shard download hard-fails the pull, leaves the index
    /// in place, and writes NO manifest — the old semantics.
    #[test]
    fn golden_shard_failure_hard_fails() {
        let (dir, store) = fixture_store();
        let index = r#"{"weight_map": {
            "a": "shard-1.safetensors",
            "b": "shard-2.safetensors"
        }}"#;
        let fetcher = FixtureFetcher::new(&[
            ("model.safetensors.index.json", index),
            ("shard-1.safetensors", "shard-one-bytes"),
        ])
        .failing(&["shard-2.safetensors"]);

        let err = pull_with_fetcher(&store, "org/model", &fetcher).unwrap_err();
        assert!(matches!(err, ModelError::Download(_)));

        let model_dir = store.model_dir("org--model");
        assert!(model_dir.join("model.safetensors.index.json").exists());
        assert!(model_dir.join("shard-1.safetensors").exists());
        assert!(!model_dir.join("manifest.json").exists());
        drop(dir);
    }

    /// Degenerate repo ids fail closed (recorded delta: the old pull
    /// silently wrote an empty `format: "unknown"` manifest).
    #[test]
    fn golden_degenerate_repo_ids_fail_closed() {
        let (_dir, store) = fixture_store();
        let fetcher = FixtureFetcher::new(&[]);
        for bad in ["noslash", "a/b/c", "", "/model", "org/"] {
            assert!(
                pull_with_fetcher(&store, bad, &fetcher).is_err(),
                "{bad} must be rejected"
            );
        }
    }

    /// Foreign content in the store root — bare GGUFs, external
    /// model dirs, sha.txt sidecars — is never touched by a pull.
    /// The fixture replicates the REAL fishtank store shape (zero
    /// manifest.json subdirs; populated by external tools, not
    /// `tempura pull`), which is the load-bearing read geometry.
    #[test]
    fn golden_foreign_content_untouched() {
        let (dir, store) = fixture_store();
        // The real store shape (fishtank 2026-12-27, names verbatim).
        fs::write(
            store.root().join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
            "llama-bytes",
        )
        .unwrap();
        fs::create_dir(store.root().join("Qwen3-0.6B-GGUF")).unwrap();
        fs::write(
            store.root().join("Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"),
            "qwen-bytes",
        )
        .unwrap();
        fs::create_dir(store.root().join("eagle3-llama3.1-8b")).unwrap();

        let fetcher = FixtureFetcher::new(&[
            ("config.json", CONFIG),
            ("model.safetensors", "weights-bytes"),
        ]);
        pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        assert_eq!(
            fs::read_to_string(store.root().join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"))
                .unwrap(),
            "llama-bytes"
        );
        assert_eq!(
            fs::read_to_string(store.root().join("Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")).unwrap(),
            "qwen-bytes"
        );
        assert!(store.root().join("eagle3-llama3.1-8b").is_dir());

        // list() sees ONLY manifest.json subdirs — the external
        // entries are invisible to it, exactly as before.
        let listed = store.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "org--model");
        drop(dir);
    }

    /// The metadata-file failure class never destroys a previously
    /// downloaded copy (temp+rename staging).
    #[test]
    fn golden_failed_metadata_fetch_keeps_old_copy() {
        let (dir, store) = fixture_store();
        let model_dir = store.model_dir("org--model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), "OLD-CONFIG").unwrap();

        let fetcher =
            FixtureFetcher::new(&[("model.safetensors", "weights")]).failing(&["config.json"]);
        pull_with_fetcher(&store, "org/model", &fetcher).unwrap();

        assert_eq!(
            fs::read_to_string(model_dir.join("config.json")).unwrap(),
            "OLD-CONFIG"
        );
        assert!(!model_dir.join(".pulling-config.json").exists());
        drop(dir);
    }

    /// The CLI is `#[tokio::main]`, so `pull` runs on a runtime
    /// worker: the production fetcher must never create a nested
    /// runtime there (the real end-to-end pull's panic, pinned).
    /// The fetch itself is the flip-day e2e gate — this pins the
    /// construction + channel round-trip from inside an async
    /// context without asserting on network results.
    #[test]
    fn golden_fetcher_constructs_inside_ambient_runtime() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let fetcher = HubFetcher::new().expect("construction must be runtime-safe");
            // A nonexistent repo: the dedicated thread must answer
            // with an error, never a nested-runtime panic.
            let dest = std::env::temp_dir().join("org6-probe-never-written");
            let res = fetcher.fetch_to("smgglrs-ai/org6-does-not-exist", "config.json", &dest);
            assert!(res.is_err(), "nonexistent repo must error, not panic");
            let _ = fs::remove_file(&dest);
            drop(fetcher);
        });
    }
}
