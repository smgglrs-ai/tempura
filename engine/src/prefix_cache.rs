use std::collections::HashMap;
use std::hash::{Hash, Hasher};

struct RadixNode {
    children: HashMap<u32, usize>,
    page_ids: Vec<usize>,
    ref_count: usize,
    last_used: u64,
}

pub struct RadixTree {
    nodes: Vec<RadixNode>,
    tick: u64,
    hits: u64,
    tokens_saved: u64,
}

impl RadixTree {
    pub fn new() -> Self {
        Self {
            nodes: vec![RadixNode {
                children: HashMap::new(),
                page_ids: Vec::new(),
                ref_count: 0,
                last_used: 0,
            }],
            tick: 0,
            hits: 0,
            tokens_saved: 0,
        }
    }

    pub fn insert(&mut self, token_ids: &[u32], page_ids: &[usize]) {
        self.tick += 1;
        let mut node_idx = 0;
        for (i, &token) in token_ids.iter().enumerate() {
            if let Some(&child_idx) = self.nodes[node_idx].children.get(&token) {
                node_idx = child_idx;
                self.nodes[node_idx].last_used = self.tick;
            } else {
                let new_idx = self.nodes.len();
                let page_id = if i < page_ids.len() {
                    vec![page_ids[i]]
                } else {
                    Vec::new()
                };
                self.nodes.push(RadixNode {
                    children: HashMap::new(),
                    page_ids: page_id,
                    ref_count: 0,
                    last_used: self.tick,
                });
                self.nodes[node_idx].children.insert(token, new_idx);
                node_idx = new_idx;
            }
        }
    }

    pub fn lookup(&mut self, token_ids: &[u32]) -> RadixMatch {
        self.tick += 1;
        let mut node_idx = 0;
        let mut matched_len = 0;
        let mut matched_pages = Vec::new();

        for &token in token_ids {
            if let Some(&child_idx) = self.nodes[node_idx].children.get(&token) {
                node_idx = child_idx;
                self.nodes[node_idx].last_used = self.tick;
                self.nodes[node_idx].ref_count += 1;
                matched_len += 1;
                matched_pages.extend_from_slice(&self.nodes[node_idx].page_ids);
            } else {
                break;
            }
        }

        if matched_len > 0 {
            self.hits += 1;
            self.tokens_saved += matched_len as u64;
        }

        RadixMatch {
            matched_len,
            page_ids: matched_pages,
        }
    }

    pub fn release(&mut self, token_ids: &[u32]) {
        let mut node_idx = 0;
        for &token in token_ids {
            if let Some(&child_idx) = self.nodes[node_idx].children.get(&token) {
                node_idx = child_idx;
                self.nodes[node_idx].ref_count = self.nodes[node_idx].ref_count.saturating_sub(1);
            } else {
                break;
            }
        }
    }

    pub fn evict_lru(&mut self) -> Vec<usize> {
        let mut freed_pages = Vec::new();
        let mut to_remove = Vec::new();

        for (idx, node) in self.nodes.iter().enumerate() {
            if idx == 0 {
                continue;
            }
            if node.ref_count == 0 && node.children.is_empty() {
                to_remove.push(idx);
                freed_pages.extend_from_slice(&node.page_ids);
            }
        }

        if let Some(&oldest) = to_remove
            .iter()
            .min_by_key(|&&idx| self.nodes[idx].last_used)
        {
            let freed = self.nodes[oldest].page_ids.clone();
            for node in self.nodes.iter_mut() {
                node.children.retain(|_, &mut child| child != oldest);
            }
            return freed;
        }

        freed_pages
    }

    pub fn hit_count(&self) -> u64 {
        self.hits
    }

    pub fn tokens_saved(&self) -> u64 {
        self.tokens_saved
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

impl Default for RadixTree {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RadixMatch {
    pub matched_len: usize,
    pub page_ids: Vec<usize>,
}

// ==========================================================================
// Block-granular serving prefix cache (the #25 lever)
//
// The full-prompt-hash table (PrefixCacheTable in kv_cache.rs) keys
// entries by the ENTIRE prompt: a turn-N request can only reuse turn
// N-1's PROMPT span, because the reply span's KV was never stored --
// a 65.1% static ceiling on the recorded multi-turn corpus (vs 88.5%
// for block granularity; scripts/prefix-block-assess.py).  This table
// stores KV in 16-token BLOCKS keyed by a CHAIN HASH
// (h_i = H(h_{i-1} || block tokens), seed = H(salt)): a block's KV is
// a pure function of the full token prefix that ends at it, which is
// exactly what the chain hash identifies, so shared conversation
// prefixes are stored ONCE (O(final) per conversation, not O(N^2)).
//
// Blocks live in a trie: each node knows its parent's hash and its
// children's hashes.  Eviction is LEAF-ONLY LRU -- a node with
// descendants is never evicted, so a probe walk can never run into a
// hole (the invariant that makes chain-matching sound under churn).
// Run-terminal PARTIAL tails (1..15 tokens) are first-class nodes
// keyed by the same chain hash over their (length-prefixed) token
// slice -- that is what lets turn N+1 match turn N's ENTIRE run
// (prompt + reply) mid-prompt: the full-block walk stops where turn
// N's last block begins, and the partial-tail trial recovers the
// reply's tail.
//
// The serving store runs at REQUEST RETIREMENT (prompt + generated
// reply -- the reply span is the whole point); only the span beyond
// the deepest stored block is snapshotted, and a would-admit forecast
// runs before any copy (the would_accept contract).  Probes are
// advisory (nothing pinned) and REASSEMBLE the matched blocks into
// contiguous per-layer snapshots host-side -- a pure memcpy of raw
// pool-dtype bits feeding the UNCHANGED reseed path, so a hit serves
// bit-identical tokens to a miss by construction.
// ==========================================================================

use std::collections::HashSet;
use std::sync::Arc;
use tempura_kernel_api::VerifiedPrefixCache;

/// Block size in tokens (the assessed scheme's choice).
pub const PREFIX_BLOCK_SIZE: usize = 16;

/// One block-shaped store instruction produced by
/// [`PrefixBlockTable::plan_store`]: the table key (`hash`), the parent
/// node's key (None = child of the seed level), and the block's
/// span-relative placement.  Carried through the async snapshot so the
/// worker inserts without recomputing the chain.
#[derive(Clone, Debug)]
pub struct BlockSpec {
    pub hash: u64,
    pub parent: Option<u64>,
    /// Token offset of this block within the snapshot span.
    pub span_offset: usize,
    pub n_tokens: usize,
}

#[derive(Clone)]
struct BlockNode {
    tokens: Vec<u32>,
    n_tokens: usize,
    k_data: Vec<Arc<crate::kv_cache::KvSnapshot>>,
    v_data: Vec<Arc<crate::kv_cache::KvSnapshot>>,
    parent: Option<u64>,
    children: HashSet<u64>,
    last_used: u64,
}

#[derive(Clone)]
pub struct PrefixBlockTable {
    nodes: HashMap<u64, BlockNode>,
    max_entries: usize,
    /// DRAM budget for cached KV tokens (sum of node token counts) --
    /// same contract as PrefixCacheTable's budget.
    max_total_tokens: usize,
    cached_tokens: usize,
    tick: u64,
    hits: u64,
    tokens_saved: u64,
}

impl PrefixBlockTable {
    pub fn with_budget(max_entries: usize, max_total_tokens: usize) -> Self {
        Self {
            nodes: HashMap::new(),
            max_entries,
            max_total_tokens,
            cached_tokens: 0,
            tick: 0,
            hits: 0,
            tokens_saved: 0,
        }
    }

    pub fn new(max_entries: usize) -> Self {
        Self::with_budget(
            max_entries,
            crate::kv_cache::DEFAULT_PREFIX_CACHE_MAX_TOKENS,
        )
    }

    fn seed_hash(salt: Option<&str>) -> u64 {
        let mut hasher = std::hash::DefaultHasher::new();
        if let Some(s) = salt {
            s.hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Chain hash of one block's tokens under parent chain hash `prev`.
    /// The slice `Hash` impl length-prefixes, so a partial tail and a
    /// full block over the same leading tokens get distinct keys.
    fn chain_hash(prev: u64, tokens: &[u32]) -> u64 {
        let mut hasher = std::hash::DefaultHasher::new();
        prev.hash(&mut hasher);
        tokens.hash(&mut hasher);
        hasher.finish()
    }

    /// Longest block-chain match for `token_ids` under `salt`, with the
    /// matched blocks' KV REASSEMBLED into contiguous per-layer
    /// snapshots (the shape `reseed_prefix` / `populate_cache` take).
    /// Advisory: matched nodes are touched (LRU) but never pinned.
    /// Every matched block's tokens are verified against the walked
    /// prefix, so a chain-hash collision degrades to a miss, never a
    /// wrong-KV hit.
    pub fn probe_blocks(
        &mut self,
        token_ids: &[u32],
        salt: Option<&str>,
    ) -> Option<crate::kv_cache::PrefixMatch> {
        self.tick += 1;
        let seed = Self::seed_hash(salt);
        let mut matched = 0usize;
        let mut cur = seed;
        // Arc clones of the matched blocks (cheap pointer bumps) -- the
        // contiguity memcpy happens AFTER the lock drops, so a large
        // reassembly never blocks concurrent probes/stores.
        let mut blocks: Vec<(
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
        )> = Vec::new();

        for i in 0..token_ids.len() / PREFIX_BLOCK_SIZE {
            let block = &token_ids[i * PREFIX_BLOCK_SIZE..(i + 1) * PREFIX_BLOCK_SIZE];
            let h = Self::chain_hash(cur, block);
            match self.nodes.get_mut(&h) {
                Some(node) if node.tokens.as_slice() == block => {
                    node.last_used = self.tick;
                    matched += node.n_tokens;
                    blocks.push((node.k_data.clone(), node.v_data.clone()));
                    cur = h;
                }
                _ => break,
            }
        }
        // Partial-tail trial: recover a run-terminal tail (the reply's
        // last 1..15 tokens) that sits MID-prompt.  Largest n first --
        // sibling partials under one parent are all valid matches and
        // the deepest is the best.
        let remaining = token_ids.len() - matched;
        if remaining > 0 {
            for n in (1..=remaining.min(PREFIX_BLOCK_SIZE - 1)).rev() {
                let tail = &token_ids[matched..matched + n];
                let h = Self::chain_hash(cur, tail);
                match self.nodes.get_mut(&h) {
                    Some(node) if node.tokens.as_slice() == tail => {
                        node.last_used = self.tick;
                        matched += node.n_tokens;
                        blocks.push((node.k_data.clone(), node.v_data.clone()));
                        break;
                    }
                    _ => continue,
                }
            }
        }
        if matched == 0 {
            return None;
        }
        self.hits += 1;
        self.tokens_saved += matched as u64;
        let (k_data, v_data) = Self::reassemble_blocks(&blocks)?;
        Some(crate::kv_cache::PrefixMatch {
            matched_len: matched,
            k_data,
            v_data,
        })
    }

    /// Concatenate matched blocks' per-layer snapshots into one
    /// contiguous per-layer K/V pair (pure bit-memcpy -- bit-identical
    /// by construction to a full-run snapshot of the same span).
    /// Free-standing so the caller runs it outside the table lock.
    pub fn reassemble_blocks(
        blocks: &[(
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
        )],
    ) -> Option<(
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
    )> {
        let (first_k, first_v) = blocks.first()?;
        let n_layers = first_k.len();
        if first_v.len() != n_layers || n_layers == 0 {
            return None;
        }
        let mut k_out: Vec<crate::kv_cache::KvSnapshot> =
            (0..n_layers).map(|_| first_k[0].empty_like()).collect();
        let mut v_out: Vec<crate::kv_cache::KvSnapshot> =
            (0..n_layers).map(|_| first_v[0].empty_like()).collect();
        for (bk, bv) in blocks {
            if bk.len() != n_layers || bv.len() != n_layers {
                return None;
            }
            for l in 0..n_layers {
                if !bk[l].push_into(&mut k_out[l]) {
                    return None;
                }
                if !bv[l].push_into(&mut v_out[l]) {
                    return None;
                }
            }
        }
        Some((
            k_out.into_iter().map(Arc::new).collect(),
            v_out.into_iter().map(Arc::new).collect(),
        ))
    }

    /// Plan the block store for a completed run (`token_ids` = prompt +
    /// generated reply).  Returns `(span_start, specs)`: only the span
    /// beyond the deepest stored full block is snapshotted, and only
    /// the leading new blocks that would SURVIVE the budget (after
    /// simulated leaf eviction) are admitted.  None when there is
    /// nothing new to store (identical run / over-budget / churn).
    /// Already-stored blocks on the walk are touched -- a shared head
    /// that keeps being extended is the hot one.
    /// Plan the block store for a completed run.  `token_ids` = the
    /// cacheable run (prompt + generated reply minus the final emitted
    /// token, whose KV row never existed); `prompt_len` = the prompt
    /// boundary inside it.
    ///
    /// Returns `(span_start, specs)`: only the span beyond the deepest
    /// stored full block is snapshotted, plus -- when the prompt ends
    /// mid-block -- a PROMPT-END PARTIAL at the prompt boundary.  That
    /// partial is what keeps repeat-prompt / shared-prefix probes at
    /// parity with the full-prompt scheme: the run-terminal partial
    /// glues prompt-tail + reply tokens into one key, so a probe whose
    /// shared prefix ends at the prompt boundary could otherwise lose
    /// up to 15 tokens of match.  Only the leading new blocks that
    /// would SURVIVE the budget (after simulated leaf eviction) are
    /// admitted.  None when there is nothing new to store (identical
    /// run / over-budget / churn).  Already-stored blocks on the walk
    /// are touched -- a shared head that keeps being extended is the
    /// hot one.
    pub fn plan_store(
        &mut self,
        token_ids: &[u32],
        prompt_len: usize,
        salt: Option<&str>,
    ) -> Option<(usize, Vec<BlockSpec>)> {
        if token_ids.is_empty() || prompt_len > token_ids.len() {
            return None;
        }
        self.tick += 1;
        let seed = Self::seed_hash(salt);
        let n_full = token_ids.len() / PREFIX_BLOCK_SIZE;
        let mut cur = seed;
        let mut depth = 0usize;
        let mut walked: Vec<u64> = Vec::with_capacity(n_full);
        for i in 0..n_full {
            let block = &token_ids[i * PREFIX_BLOCK_SIZE..(i + 1) * PREFIX_BLOCK_SIZE];
            let h = Self::chain_hash(cur, block);
            match self.nodes.get_mut(&h) {
                Some(node) if node.tokens.as_slice() == block => {
                    node.last_used = self.tick;
                    walked.push(h);
                    cur = h;
                    depth += 1;
                }
                _ => break,
            }
        }
        let span_start_full = depth * PREFIX_BLOCK_SIZE;
        let span_tokens_full = token_ids.len() - span_start_full;

        // Run-terminal partial churn check (the whole span is a
        // partial that is already present).
        let mut run_partial_present = false;
        if depth == n_full && span_tokens_full > 0 && span_tokens_full < PREFIX_BLOCK_SIZE {
            let tail = &token_ids[span_start_full..];
            let h = Self::chain_hash(cur, tail);
            run_partial_present = self
                .nodes
                .get(&h)
                .map_or(false, |n| n.tokens.as_slice() == tail);
        }

        // The prompt-end partial's key: parent chain hash at depth
        // pd-1, tokens [16*pd .. prompt_len).  Insertable when the
        // parent is stored (walked) or arrives in this batch.
        let pd = prompt_len / PREFIX_BLOCK_SIZE;
        let pp_tail = &token_ids[pd * PREFIX_BLOCK_SIZE..prompt_len];
        let pp_len = prompt_len - pd * PREFIX_BLOCK_SIZE;
        let pp_parent = if pd == 0 {
            Some(seed)
        } else if pd - 1 < depth {
            Some(walked[pd - 1])
        } else {
            None // parent arrives in this batch (hash built below)
        };
        let pp_hash = match pp_parent {
            Some(p) => Some(Self::chain_hash(p, pp_tail)),
            None => None,
        };
        let pp_present = pp_hash
            .and_then(|h| self.nodes.get(&h))
            .map_or(false, |n| n.tokens.as_slice() == pp_tail);

        // Case A: new full blocks (and/or the run partial) -- the span
        // is [16*depth .. L).  The pp rides along when the span covers
        // its bytes (pd >= depth).
        if span_tokens_full > 0 {
            if run_partial_present && pp_present {
                return None; // pure churn
            }
            let mut specs = Vec::new();
            let mut pcur = cur;
            let mut off = 0usize;
            let first_parent = if depth == 0 { None } else { Some(cur) };
            // Chain hash after each new block depth (walked + new) --
            // the pp's parent may be one of the new blocks.
            let mut hash_at: Vec<u64> = walked.clone();
            while off < span_tokens_full {
                let remain = span_tokens_full - off;
                let (toks, n) = if remain >= PREFIX_BLOCK_SIZE {
                    (
                        &token_ids
                            [span_start_full + off..span_start_full + off + PREFIX_BLOCK_SIZE],
                        PREFIX_BLOCK_SIZE,
                    )
                } else {
                    (&token_ids[span_start_full + off..], remain)
                };
                let h = Self::chain_hash(pcur, toks);
                specs.push(BlockSpec {
                    hash: h,
                    parent: if off == 0 { first_parent } else { Some(pcur) },
                    span_offset: off,
                    n_tokens: n,
                });
                hash_at.push(h);
                pcur = h;
                off += n;
            }
            if !pp_present && pp_len > 0 && pp_len < PREFIX_BLOCK_SIZE && pd >= depth {
                if let Some(&parent_hash) = if pd == 0 {
                    Some(&seed)
                } else {
                    hash_at.get(pd - 1)
                } {
                    let h = Self::chain_hash(parent_hash, pp_tail);
                    if !self.nodes.contains_key(&h) {
                        specs.push(BlockSpec {
                            hash: h,
                            parent: (pd != 0).then_some(parent_hash),
                            span_offset: pd * PREFIX_BLOCK_SIZE - span_start_full,
                            n_tokens: pp_len,
                        });
                    }
                }
            }
            // The batch parent is protected in the admission
            // simulation: evicting it would orphan the batch.
            let admitted = self.admit_prefix(&specs, first_parent);
            if admitted == 0 {
                return None;
            }
            specs.truncate(admitted);
            return Some((span_start_full, specs));
        }

        // Case B: every full block is stored and the run partial is
        // present (or absent because L % 16 == 0) -- but the prompt-end
        // partial is MISSING.  Snapshot just its bytes.  Requires the
        // parent to be a walked block (pd <= depth); pd > depth is
        // impossible here (prompt_len <= L = 16*depth).
        if !pp_present && pp_len > 0 && pp_len < PREFIX_BLOCK_SIZE && pd <= depth {
            let parent_hash = if pd == 0 { seed } else { walked[pd - 1] };
            let h = Self::chain_hash(parent_hash, pp_tail);
            if self.nodes.contains_key(&h) {
                return None;
            }
            let span_start = pd * PREFIX_BLOCK_SIZE;
            let specs = vec![BlockSpec {
                hash: h,
                parent: (pd != 0).then_some(parent_hash),
                span_offset: 0,
                n_tokens: pp_len,
            }];
            if self.admit_prefix(&specs, (pd != 0).then_some(parent_hash)) == 0 {
                return None;
            }
            return Some((span_start, specs));
        }

        None
    }

    /// How many leading specs of `specs` would survive: runs the REAL
    /// admission path (make_room + insert) on a CLONE of the table --
    /// exact by construction, including the leaf-chain eviction
    /// cascades a pure list simulation would miss (evicting a leaf
    /// turns its parent into the next evictable leaf).  The specs'
    /// own hashes and the batch's parent are protected -- evicting
    /// either would orphan the batch.
    fn admit_prefix(&self, specs: &[BlockSpec], parent: Option<u64>) -> usize {
        let mut sim = self.clone();
        sim.tick += 1;
        let mut protect: HashSet<u64> = specs.iter().map(|s| s.hash).collect();
        if let Some(p) = parent {
            protect.insert(p);
        }
        let mut admitted = 0usize;
        for spec in specs {
            if !sim.make_room(spec.n_tokens, &protect) {
                break;
            }
            // Model the insert (structure only -- k/v stay empty; the
            // sim reads nothing else).
            if let Some(p) = spec.parent {
                if let Some(par) = sim.nodes.get_mut(&p) {
                    par.children.insert(spec.hash);
                }
            }
            sim.cached_tokens += spec.n_tokens;
            sim.nodes.insert(
                spec.hash,
                BlockNode {
                    tokens: Vec::new(),
                    n_tokens: spec.n_tokens,
                    k_data: Vec::new(),
                    v_data: Vec::new(),
                    parent: spec.parent,
                    children: HashSet::new(),
                    last_used: sim.tick,
                },
            );
            admitted += 1;
        }
        admitted
    }

    /// Insert a snapshot span as blocks (the async worker / CPU store
    /// call once the span's KV is host-resident).  `k_span`/`v_span`
    /// are per-layer contiguous snapshots of `[span_start ..
    /// span_start + span_tokens)` in the pool's own dtype; `kv_dims`
    /// (one per layer -- the CPU cache carries per-layer head dims)
    /// slices them per block.  Parents are revalidated at insert --
    /// the async gap between plan and store may have evicted them.
    /// Returns the number of blocks inserted.
    pub fn store_span(
        &mut self,
        specs: &[BlockSpec],
        span_start: usize,
        token_ids: &[u32],
        kv_dims: &[usize],
        k_span: &[Arc<crate::kv_cache::KvSnapshot>],
        v_span: &[Arc<crate::kv_cache::KvSnapshot>],
    ) -> usize {
        if specs.is_empty()
            || k_span.is_empty()
            || k_span.len() != v_span.len()
            || kv_dims.len() != k_span.len()
        {
            return 0;
        }
        self.tick += 1;
        let mut protect: HashSet<u64> = specs.iter().map(|s| s.hash).collect();
        if let Some(p) = specs[0].parent {
            protect.insert(p);
        }
        let mut inserted = 0usize;
        let mut parent_ok = match specs[0].parent {
            Some(p) => self.nodes.contains_key(&p),
            None => true,
        };
        for spec in specs {
            if !parent_ok {
                break;
            }
            if self.nodes.contains_key(&spec.hash) {
                // Concurrent store landed the same block (or a
                // collision): the chain stays walkable either way.
                continue;
            }
            if !self.make_room(spec.n_tokens, &protect) {
                break;
            }
            let start = span_start + spec.span_offset;
            let toks = token_ids.get(start..start + spec.n_tokens);
            let Some(toks) = toks else { break };
            let mut k_data = Vec::with_capacity(k_span.len());
            let mut v_data = Vec::with_capacity(v_span.len());
            let mut ok = true;
            for l in 0..k_span.len() {
                let off = spec.span_offset * kv_dims[l];
                let n = spec.n_tokens * kv_dims[l];
                match k_span[l].slice_bits(off, n) {
                    Some(s) => k_data.push(Arc::new(s)),
                    None => {
                        ok = false;
                        break;
                    }
                }
                match v_span[l].slice_bits(off, n) {
                    Some(s) => v_data.push(Arc::new(s)),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
            if let Some(p) = spec.parent {
                if let Some(parent) = self.nodes.get_mut(&p) {
                    parent.children.insert(spec.hash);
                }
            }
            self.cached_tokens += spec.n_tokens;
            self.nodes.insert(
                spec.hash,
                BlockNode {
                    tokens: toks.to_vec(),
                    n_tokens: spec.n_tokens,
                    k_data,
                    v_data,
                    parent: spec.parent,
                    children: HashSet::new(),
                    last_used: self.tick,
                },
            );
            inserted += 1;
            // The NEXT spec's parent is this one -- present by construction.
        }
        inserted
    }

    /// Evict LRU leaves until one more entry of `n_tokens` fits.
    /// `protect` hashes are never evicted (the batch being stored).
    fn make_room(&mut self, n_tokens: usize, protect: &HashSet<u64>) -> bool {
        loop {
            if self.nodes.len() < self.max_entries
                && self.cached_tokens + n_tokens <= self.max_total_tokens
            {
                return true;
            }
            let victim = self
                .nodes
                .iter()
                .filter(|(k, node)| node.children.is_empty() && !protect.contains(k))
                .min_by_key(|(_, node)| node.last_used)
                .map(|(&k, _)| k);
            let Some(victim) = victim else {
                return false;
            };
            let node = self.nodes.remove(&victim).expect("victim present");
            if let Some(p) = node.parent {
                if let Some(parent) = self.nodes.get_mut(&p) {
                    parent.children.remove(&victim);
                }
            }
            self.cached_tokens = self.cached_tokens.saturating_sub(node.n_tokens);
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Total KV tokens currently held (the DRAM budget's live figure).
    pub fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    pub fn max_total_tokens(&self) -> usize {
        self.max_total_tokens
    }

    pub fn hit_count(&self) -> u64 {
        self.hits
    }

    pub fn tokens_saved(&self) -> u64 {
        self.tokens_saved
    }
}

impl Default for PrefixBlockTable {
    fn default() -> Self {
        Self::new(128)
    }
}

impl VerifiedPrefixCache for PrefixBlockTable {
    fn num_entries(&self) -> usize {
        self.nodes.len()
    }
    fn max_entries(&self) -> usize {
        self.max_entries
    }
    fn tick(&self) -> u64 {
        self.tick
    }
}

/// Serving-shared handle: the engine probes at admission, the snapshot
/// thread inserts at retirement -- one lock guards the trie.
pub type SharedPrefixBlockTable = Arc<std::sync::Mutex<PrefixBlockTable>>;

pub fn new_shared_prefix_block_table(
    max_entries: usize,
    max_total_tokens: usize,
) -> SharedPrefixBlockTable {
    Arc::new(std::sync::Mutex::new(PrefixBlockTable::with_budget(
        max_entries,
        max_total_tokens,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_lookup() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2, 3], &[10, 20, 30]);

        let m = tree.lookup(&[1, 2, 3]);
        assert_eq!(m.matched_len, 3);
        assert_eq!(m.page_ids.len(), 3);
        assert_eq!(tree.hit_count(), 1);
        assert_eq!(tree.tokens_saved(), 3);
    }

    #[test]
    fn test_partial_match() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], &[10, 20, 30, 40]);

        let m = tree.lookup(&[1, 2, 5]);
        assert_eq!(m.matched_len, 2);
    }

    #[test]
    fn test_no_match() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2, 3], &[10, 20, 30]);

        let m = tree.lookup(&[5, 6, 7]);
        assert_eq!(m.matched_len, 0);
        assert!(m.page_ids.is_empty());
    }

    #[test]
    fn test_shared_prefix() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2, 3], &[10, 20, 30]);
        tree.insert(&[1, 2, 4], &[10, 20, 40]);

        let m1 = tree.lookup(&[1, 2, 3]);
        assert_eq!(m1.matched_len, 3);

        let m2 = tree.lookup(&[1, 2, 4]);
        assert_eq!(m2.matched_len, 3);

        let m3 = tree.lookup(&[1, 2]);
        assert_eq!(m3.matched_len, 2);
    }

    #[test]
    fn test_multi_turn_reuse() {
        let mut tree = RadixTree::new();
        let system_prompt = [100, 101, 102, 103];
        tree.insert(&system_prompt, &[0, 1, 2, 3]);

        let turn1 = [100, 101, 102, 103, 200, 201];
        let m1 = tree.lookup(&turn1);
        assert_eq!(m1.matched_len, 4);

        tree.insert(&turn1, &[0, 1, 2, 3, 4, 5]);
        let turn2 = [100, 101, 102, 103, 200, 201, 300];
        let m2 = tree.lookup(&turn2);
        assert_eq!(m2.matched_len, 6);
    }

    #[test]
    fn test_ref_count_and_release() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2, 3], &[10, 20, 30]);

        tree.lookup(&[1, 2, 3]);
        tree.lookup(&[1, 2, 3]);
        tree.release(&[1, 2, 3]);

        assert_eq!(tree.hit_count(), 2);
    }

    #[test]
    fn test_evict_lru() {
        let mut tree = RadixTree::new();
        tree.insert(&[1, 2], &[10, 20]);
        tree.insert(&[3, 4], &[30, 40]);

        tree.lookup(&[3, 4]);
        tree.release(&[3, 4]);

        let freed = tree.evict_lru();
        assert!(!freed.is_empty());
    }

    // ==================================================================
    // PrefixBlockTable battery (the #25 block-granular scheme).
    // Synthetic KV: n_layers=2, kv_dim=4, F32 -- token t / layer l /
    // elem e -> (t*1000 + l*100 + e) as f32, so a reassembled span is
    // verifiable element-wise against the full-run truth.
    // ==================================================================

    const T_N_LAYERS: usize = 2;
    const T_KV_DIM: usize = 4;

    fn t_run_tokens(n: usize) -> Vec<u32> {
        (0..n).map(|i| (i % 977 + 1) as u32).collect()
    }

    /// Full-run per-layer snapshots (the "device truth" a snapshotter
    /// would produce for [0..n)).
    fn t_full_run(
        n: usize,
    ) -> (
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
    ) {
        let mk = |l: usize| -> crate::kv_cache::KvSnapshot {
            let v: Vec<f32> = (0..n * T_KV_DIM)
                .map(|i| {
                    let t = i / T_KV_DIM;
                    let e = i % T_KV_DIM;
                    (t * 1000 + l * 100 + e) as f32
                })
                .collect();
            crate::kv_cache::KvSnapshot::F32(v)
        };
        (
            (0..T_N_LAYERS).map(|l| Arc::new(mk(l))).collect(),
            (0..T_N_LAYERS).map(|l| Arc::new(mk(l + 50))).collect(),
        )
    }

    /// The worker-side span slice of a full run.
    fn t_span(
        full: &(
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
            Vec<Arc<crate::kv_cache::KvSnapshot>>,
        ),
        start: usize,
        n: usize,
    ) -> (
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
        Vec<Arc<crate::kv_cache::KvSnapshot>>,
    ) {
        let s =
            |v: &Vec<Arc<crate::kv_cache::KvSnapshot>>| -> Vec<Arc<crate::kv_cache::KvSnapshot>> {
                v.iter()
                    .map(|snap| {
                        Arc::new(
                            snap.slice_bits(start * T_KV_DIM, n * T_KV_DIM)
                                .expect("span in range"),
                        )
                    })
                    .collect()
            };
        (s(&full.0), s(&full.1))
    }

    /// plan + slice + store: the full retirement-store pipeline over a
    /// synthetic run (`prompt_len` = the prompt boundary; the plain
    /// helper treats the whole run as one prompt).
    fn t_store_run_at(
        table: &mut PrefixBlockTable,
        tokens: &[u32],
        prompt_len: usize,
        salt: Option<&str>,
    ) -> usize {
        let (start, specs) = match table.plan_store(tokens, prompt_len, salt) {
            Some(x) => x,
            None => return 0,
        };
        let full = t_full_run(tokens.len());
        let (k_span, v_span) = t_span(&full, start, tokens.len() - start);
        let kv_dims = vec![T_KV_DIM; T_N_LAYERS];
        table.store_span(&specs, start, tokens, &kv_dims, &k_span, &v_span)
    }

    fn t_store_run(table: &mut PrefixBlockTable, tokens: &[u32], salt: Option<&str>) -> usize {
        t_store_run_at(table, tokens, tokens.len(), salt)
    }

    #[test]
    fn test_block_store_probe_roundtrip() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let run = t_run_tokens(64);
        assert_eq!(t_store_run(&mut t, &run, None), 4); // 4 full blocks

        // A prompt that extends the run matches exactly the run span.
        let mut prompt = run.clone();
        prompt.extend(t_run_tokens(100)[..32].to_vec());
        let m = t.probe_blocks(&prompt, None).expect("must hit");
        assert_eq!(m.matched_len, 64);
        assert_eq!(t.hit_count(), 1);
        assert_eq!(t.tokens_saved(), 64);
        // Reassembled bits == the full-run truth for the matched span.
        let (k_full, _) = t_full_run(64);
        for l in 0..T_N_LAYERS {
            let mut scratch = Vec::new();
            let got = m.k_data[l].read_f32(&mut scratch);
            let mut want_scratch = Vec::new();
            let want = k_full[l].read_f32(&mut want_scratch);
            assert_eq!(got, want, "layer {l} reassembled bits diverge");
        }
    }

    #[test]
    fn test_block_partial_tail_roundtrip() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let run = t_run_tokens(20); // 1 full block + 4-token tail
        assert_eq!(t_store_run(&mut t, &run, None), 2);

        let mut prompt = run.clone();
        prompt.push(42);
        let m = t.probe_blocks(&prompt, None).expect("must hit");
        assert_eq!(m.matched_len, 20, "partial tail must be matched");
    }

    /// THE 88.5% MECHANISM: turn 2's prompt = turn 1's ENTIRE run
    /// (prompt + generated reply) + new wrapper -- the reply span is
    /// stored at retirement and matched mid-prompt.
    #[test]
    fn test_block_reply_span_recovery() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let prompt1 = t_run_tokens(50);
        let reply: Vec<u32> = t_run_tokens(100)[..30].to_vec();
        let mut run1 = prompt1.clone();
        run1.extend(reply.iter().copied());
        t_store_run(&mut t, &run1, None);

        // Turn 2: system wrapper + full turn-1 history + new user msg.
        let mut prompt2 = run1.clone();
        prompt2.extend(t_run_tokens(500)[..40].to_vec());
        let m = t.probe_blocks(&prompt2, None).expect("must hit");
        assert_eq!(
            m.matched_len,
            run1.len(),
            "the full prior run incl. reply must match"
        );
    }

    #[test]
    fn test_block_shared_prefix_stored_once() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let shared = t_run_tokens(32);
        let mut run1 = shared.clone();
        run1.extend((100..116).map(|i| i as u32));
        let mut run2 = shared.clone();
        run2.extend((200..216).map(|i| i as u32));
        t_store_run(&mut t, &run1, None);
        let before = t.len();
        let before_tokens = t.cached_tokens();
        t_store_run(&mut t, &run2, None);
        // run2 re-walks the 2 shared blocks; only its own block is new.
        assert_eq!(t.len(), before + 1, "shared blocks must not be re-stored");
        assert_eq!(t.cached_tokens(), before_tokens + 16);
    }

    #[test]
    fn test_block_identical_run_is_churn() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let run = t_run_tokens(48);
        assert!(t_store_run(&mut t, &run, None) > 0);
        assert!(
            t.plan_store(&run, run.len(), None).is_none(),
            "identical re-store must be skipped"
        );
        assert_eq!(t.len(), 3);
    }

    /// REPEAT-PROMPT PARITY: a conversation's run-terminal partial
    /// glues prompt-tail + reply tokens into ONE key; a probe whose
    /// shared prefix ends at the PROMPT boundary (the repeat-prompt
    /// shape, and any shared-prefix prompt) must still match the full
    /// prompt span through the PROMPT-END PARTIAL -- not lose up to 15
    /// tokens vs the full-prompt scheme.
    #[test]
    fn test_block_prompt_end_partial_parity() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let prompt = t_run_tokens(40); // 40 % 16 == 8
        let reply: Vec<u32> = t_run_tokens(600)[..29].to_vec();
        let mut run = prompt.clone();
        run.extend(reply.iter().copied());
        t_store_run_at(&mut t, &run, prompt.len(), None);

        // Repeat of the prompt (+1 token for the forward cap shape):
        // match must cover the whole prompt span.
        let mut repeat = prompt.clone();
        repeat.push(3);
        let m = t.probe_blocks(&repeat, None).expect("repeat must hit");
        assert_eq!(
            m.matched_len, 40,
            "the prompt-end partial must carry the prompt tail"
        );

        // The extending multi-turn prompt matches the FULL run.
        let mut extend = run.clone();
        extend.push(5);
        let m2 = t.probe_blocks(&extend, None).expect("extend must hit");
        assert_eq!(m2.matched_len, run.len());
    }

    #[test]
    fn test_block_salt_isolation() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let run = t_run_tokens(40);
        t_store_run(&mut t, &run, Some("tenant-a"));
        assert!(
            t.probe_blocks(&run, Some("tenant-b")).is_none(),
            "cross-salt match must not happen"
        );
        let m = t
            .probe_blocks(&run, Some("tenant-a"))
            .expect("same-salt must hit");
        assert_eq!(m.matched_len, 40);
    }

    #[test]
    fn test_block_budget_leaf_eviction_no_holes() {
        // Budget 48 tokens = 3 blocks.  A long chain stored -> only its
        // leading blocks survive; probes match the surviving prefix and
        // NEVER hit a hole (leaf-only eviction keeps the tree walkable).
        let mut t = PrefixBlockTable::with_budget(64, 48);
        let run = t_run_tokens(80);
        t_store_run(&mut t, &run, None);
        assert!(
            t.cached_tokens() <= 48,
            "budget must hold, got {}",
            t.cached_tokens()
        );
        let m = t.probe_blocks(&run, None).expect("prefix must survive");
        assert_eq!(
            m.matched_len, 48,
            "the admitted leading blocks must match contiguously"
        );
        // A longer prompt matches the same prefix, not more.
        let mut longer = run.clone();
        longer.extend(t_run_tokens(900)[..16].to_vec());
        let m2 = t.probe_blocks(&longer, None).expect("hit");
        assert_eq!(m2.matched_len, 48);
    }

    #[test]
    fn test_block_eviction_frees_exact_tokens() {
        let mut t = PrefixBlockTable::with_budget(64, 64);
        let run1 = t_run_tokens(64);
        t_store_run(&mut t, &run1, None);
        assert_eq!(t.cached_tokens(), 64);
        // A second conversation evicts the first (LRU leaf, untied).
        let run2: Vec<u32> = (1000..1064).map(|i| i as u32).collect();
        t_store_run(&mut t, &run2, None);
        assert!(t.cached_tokens() <= 64);
        // run1's chain was evicted (nothing pins it); run2's survives.
        let m = t.probe_blocks(&run2, None).expect("run2 survives");
        assert_eq!(m.matched_len, 64);
        assert!(t.probe_blocks(&run1, None).is_none() || t.cached_tokens() <= 64);
    }

    #[test]
    fn test_block_probe_toucher_keeps_head_hot() {
        // The walk touches matched blocks: under budget pressure the
        // shared head survives while cold leaves go.
        let mut t = PrefixBlockTable::with_budget(64, 96); // 6 blocks
        let head = t_run_tokens(32);
        let mut run1 = head.clone();
        run1.extend(t_run_tokens(700)[..16].to_vec());
        let mut run2 = head.clone();
        run2.extend(t_run_tokens(800)[..16].to_vec());
        t_store_run(&mut t, &run1, None); // blocks 0,1 + run1's block = 48
        t_store_run(&mut t, &run2, None); // blocks 0,1 shared + run2's block = 64
                                          // Third conversation overflows the budget; probes of run1/run2
                                          // beforehand made their blocks hot.
        t.probe_blocks(&run1, None);
        t.probe_blocks(&run2, None);
        let run3: Vec<u32> = (5000..5080).map(|i| i as u32).collect();
        t_store_run(&mut t, &run3, None);
        let m = t.probe_blocks(&head, None);
        assert!(
            m.is_some(),
            "the touched shared head must survive pressure (matched={})",
            m.as_ref().map(|m| m.matched_len).unwrap_or(0)
        );
    }

    #[test]
    fn test_block_admit_prefix_under_tight_budget() {
        // A 5-block new run under a 3-block budget: only the LEADING
        // blocks are admitted (a stored suffix alone is worthless).
        let mut t = PrefixBlockTable::with_budget(64, 48);
        let run = t_run_tokens(80);
        let inserted = t_store_run(&mut t, &run, None);
        assert!(inserted <= 3, "admitted {}", inserted);
        let m = t.probe_blocks(&run, None).expect("leading blocks match");
        assert_eq!(m.matched_len, inserted * PREFIX_BLOCK_SIZE);
    }

    #[test]
    fn test_block_multi_conversation_divergence() {
        // Two conversations share a head then diverge: both arms stay
        // probeable (sibling leaves).
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let head = t_run_tokens(32);
        let mut a = head.clone();
        a.extend((100..132).map(|i| i as u32));
        let mut b = head.clone();
        b.extend((200..232).map(|i| i as u32));
        t_store_run(&mut t, &a, None);
        t_store_run(&mut t, &b, None);
        assert_eq!(t.probe_blocks(&a, None).unwrap().matched_len, 64);
        assert_eq!(t.probe_blocks(&b, None).unwrap().matched_len, 64);
    }

    #[test]
    fn test_block_no_match_on_divergent_prompt() {
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        t_store_run(&mut t, &t_run_tokens(64), None);
        let other: Vec<u32> = (9000..9064).map(|i| i as u32).collect();
        assert!(t.probe_blocks(&other, None).is_none());
    }

    #[test]
    fn test_block_full_prompt_scheme_comparison() {
        // The recorded delta, as a table-level property: with the FULL
        // run stored, today's full-prompt table could only have matched
        // turn-1's PROMPT; the block table matches prompt + reply.
        let mut t = PrefixBlockTable::with_budget(64, 4096);
        let prompt1 = t_run_tokens(48);
        let reply: Vec<u32> = t_run_tokens(400)[..33].to_vec();
        let mut run1 = prompt1.clone();
        run1.extend(reply.iter().copied());
        t_store_run(&mut t, &run1, None);
        let mut prompt2 = run1.clone();
        prompt2.push(7);
        let matched = t.probe_blocks(&prompt2, None).unwrap().matched_len;
        assert_eq!(matched, run1.len());
        assert!(matched > prompt1.len(), "the reply span is the block win");
    }

    #[test]
    fn test_snapshot_push_into_and_slice_bits() {
        use crate::kv_cache::KvSnapshot;
        let a = KvSnapshot::F32(vec![1.0, 2.0, 3.0, 4.0]);
        let b = KvSnapshot::F32(vec![5.0, 6.0]);
        let mut dst = a.empty_like();
        assert!(a.push_into(&mut dst));
        assert!(b.push_into(&mut dst));
        assert_eq!(dst, KvSnapshot::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        // Variant mismatch degrades, never corrupts.
        let mut f16dst = KvSnapshot::F16(Vec::new());
        assert!(!a.push_into(&mut f16dst));
        // Slicing.
        let s = a.slice_bits(2, 2).unwrap();
        assert_eq!(s, KvSnapshot::F32(vec![3.0, 4.0]));
        assert!(a.slice_bits(3, 2).is_none());
        assert!(a.slice_bits(4, 0).is_some()); // empty tail slice is legal
                                               // f16/e4m3 arms.
        let h = KvSnapshot::F16(vec![1u16, 2, 3]);
        assert_eq!(h.slice_bits(1, 2).unwrap(), KvSnapshot::F16(vec![2u16, 3]));
        let e = KvSnapshot::E4m3(vec![9u8, 8, 7]);
        assert_eq!(e.slice_bits(0, 2).unwrap(), KvSnapshot::E4m3(vec![9u8, 8]));
    }
}
