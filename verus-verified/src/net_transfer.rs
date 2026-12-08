//! Verus-verified network KV transfer (p24) -- PageAssembler conservation,
//! unbounded proofs over the linear-scan model.
//!
//! Mirrors engine/src/net_transfer.rs `PageAssembler`: storage is a
//! linear-scan sequence of arrived page ids (one encoding nat per page,
//! `enc(layer, block) = layer * blocks_per_layer + block`), membership is
//! the recursive front-to-back scan (`PageAssembler::find`), and insertion
//! dedups by that scan. Proves for ALL inputs:
//! - `pages.len() <= expected` (no double-count; pigeonhole over the
//!   bounded id domain)
//! - `hydrated <==> complete` (every expected page arrived)
//! - a duplicate never increments the arrived count
//! - a new valid page always increments it by exactly one (progress)

use vstd::prelude::*;
use vstd::seq::Seq;
use vstd::set::{self, Set};

verus! {

#[derive(PartialEq, Eq)]
pub struct PageId {
    pub layer: nat,
    pub block: nat,
}

pub struct PageAssemblerState {
    pub num_layers: nat,
    pub blocks_per_layer: nat,
    /// Round 20: extra state pages (qwen4 QSA/GDN) counted toward
    /// hydration exactly like KV pages — the same insert/dedup path,
    /// an additive term in `expected`.
    pub state_pages: nat,
    pub pages: Seq<nat>,
    pub duplicates: nat,
}

pub open spec fn expected(asm: &PageAssemblerState) -> nat {
    asm.num_layers * asm.blocks_per_layer + asm.state_pages
}

pub open spec fn enc(id: PageId, blocks_per_layer: nat) -> nat {
    id.layer * blocks_per_layer + id.block
}

pub open spec fn valid_id(asm: &PageAssemblerState, id: PageId) -> bool {
    id.layer < asm.num_layers && id.block < asm.blocks_per_layer
}

// The linear scan, mirroring PageAssembler::find: front-to-back over the
// arrived sequence starting at index i.
pub open spec fn scan_contains(pages: Seq<nat>, e: nat, i: nat) -> bool
    decreases pages.len() - i,
{
    if i >= pages.len() {
        false
    } else if pages[i as int] == e {
        true
    } else {
        scan_contains(pages, e, (i + 1) as nat)
    }
}

pub open spec fn contains(pages: Seq<nat>, e: nat) -> bool {
    scan_contains(pages, e, 0)
}

// The set of arrived ids, built recursively over the sequence (empty/insert
// only -- this vstd's Set::new is an Option and not constructible here).
pub open spec fn seq_set(pages: Seq<nat>, i: nat) -> Set<nat>
    decreases pages.len() - i,
{
    if i >= pages.len() {
        Set::empty()
    } else {
        seq_set(pages, (i + 1) as nat).insert(pages[i as int])
    }
}

pub open spec fn arrived_set(pages: Seq<nat>) -> Set<nat> {
    seq_set(pages, 0)
}

pub open spec fn hydrated(asm: &PageAssemblerState) -> bool {
    asm.pages.len() == expected(asm)
}

pub open spec fn complete(asm: &PageAssemblerState) -> bool {
    forall |e: nat| e < expected(asm) ==> contains(asm.pages, e)
}

pub open spec fn inv(asm: &PageAssemblerState) -> bool {
    &&& forall |i: int| 0 <= i < asm.pages.len() ==> asm.pages[i] < expected(asm)
    &&& forall |i: int, j: int| 0 <= i < j < asm.pages.len() ==> asm.pages[i] != asm.pages[j]
}

pub open spec fn insert_spec(asm: PageAssemblerState, id: PageId) -> PageAssemblerState {
    let e = enc(id, asm.blocks_per_layer);
    if contains(asm.pages, e) {
        PageAssemblerState { duplicates: asm.duplicates + 1, ..asm }
    } else {
        PageAssemblerState { pages: asm.pages.push(e), ..asm }
    }
}

// ============================================================================
// Scan characterization: the recursive scan agrees with existential
// membership -- this localizes all recursion reasoning to one lemma.
// ============================================================================

proof fn scan_agrees(pages: Seq<nat>, e: nat, i: nat)
    requires i <= pages.len(),
    ensures scan_contains(pages, e, i)
        <==> exists |k: int| i <= k < pages.len() && pages[k as int] == e,
    decreases pages.len() - i,
{
    if i >= pages.len() {
        assert(scan_contains(pages, e, i) == false);
    } else if pages[i as int] == e {
        assert(scan_contains(pages, e, i) == true);
        assert(i <= i < pages.len() && pages[i as int] == e);
    } else {
        assert(scan_contains(pages, e, i) == scan_contains(pages, e, (i + 1) as nat));
        scan_agrees(pages, e, (i + 1) as nat);
    }
}

proof fn contains_char(pages: Seq<nat>, e: nat)
    ensures contains(pages, e) <==> exists |k: int| 0 <= k < pages.len() && pages[k as int] == e,
{
    scan_agrees(pages, e, 0);
}

// The scan finds an element that is present at a known index.
proof fn scan_finds(pages: Seq<nat>, k: nat)
    requires k < pages.len(),
    ensures contains(pages, pages[k as int]),
{
    contains_char(pages, pages[k as int]);
    assert(k >= 0 && k < pages.len() && pages[k as int] == pages[k as int]);
}

// ============================================================================
// Set-level facts over the arrived sequence
// ============================================================================

proof fn seq_set_membership(pages: Seq<nat>, x: nat, i: nat)
    requires i <= pages.len(),
    ensures seq_set(pages, i).contains(x)
        <==> exists |k: int| i <= k < pages.len() && pages[k as int] == x,
    decreases pages.len() - i,
{
    if i >= pages.len() {
        set::lemma_set_empty(0nat);
    } else {
        seq_set_membership(pages, x, (i + 1) as nat);
        if pages[i as int] == x {
            assert(i <= i < pages.len() && pages[i as int] == x);
        }
    }
}

proof fn arrived_set_membership(pages: Seq<nat>, x: nat)
    ensures arrived_set(pages).contains(x) <==> contains(pages, x),
{
    seq_set_membership(pages, x, 0);
    contains_char(pages, x);
}

// A pairwise-distinct sequence has exactly one set element per sequence
// element -- this is what ties the linear-scan storage cardinality to the
// set cardinality used by the counting lemmas below.
proof fn seq_set_len_distinct(pages: Seq<nat>, i: nat)
    requires
        i <= pages.len(),
        forall |j: int, k: int| i <= j < k < pages.len() ==> pages[j] != pages[k],
    ensures seq_set(pages, i).len() == (pages.len() - i) as nat,
    decreases pages.len() - i,
{
    if i >= pages.len() {
        set::lemma_set_empty(0nat);
    } else {
        seq_set_len_distinct(pages, (i + 1) as nat);
        assert(seq_set(pages, i) == seq_set(pages, (i + 1) as nat).insert(pages[i as int]));
        seq_set_membership(pages, pages[i as int], (i + 1) as nat);
        assert(!seq_set(pages, (i + 1) as nat).contains(pages[i as int]));
        set::lemma_set_insert_len(seq_set(pages, (i + 1) as nat), pages[i as int]);
    }
}

// ============================================================================
// Pigeonhole counting over the bounded id domain
// ============================================================================

proof fn bounded_set_len(s: Set<nat>, bound: nat)
    requires forall |e: nat| #[trigger] s.contains(e) ==> e < bound,
    ensures s.len() <= bound,
    decreases bound,
{
    if bound == 0 {
        if s.len() != 0 {
            set::lemma_set_choose_len(s);
            assert(s.contains(s.choose()) && s.choose() < 0);
            assert(false);
        }
    } else {
        let b1 = (bound - 1) as nat;
        let s2 = s.remove(b1);
        assert forall |e: nat| s2.contains(e) implies e < b1 by {
            if s2.contains(e) {
                if e == b1 {
                    set::lemma_set_remove_same(s, b1);
                    assert(false);
                } else {
                    set::lemma_set_remove_different(s, e, b1);
                    assert(s.contains(e));
                }
            }
        };
        bounded_set_len(s2, b1);
        set::lemma_set_remove_len(s, b1);
        assert(s.len() <= s2.len() + 1);
    }
}

proof fn full_domain_len(s: Set<nat>, bound: nat)
    requires forall |e: nat| #[trigger] s.contains(e) <== e < bound,
    ensures bound <= s.len(),
    decreases bound,
{
    if bound == 0 {
    } else {
        let b1 = (bound - 1) as nat;
        let s2 = s.remove(b1);
        assert forall |e: nat| e < b1 implies s2.contains(e) by {
            set::lemma_set_remove_different(s, e, b1);
        };
        full_domain_len(s2, b1);
        set::lemma_set_remove_len(s, b1);
        assert(s.contains(b1));
        assert(s.len() == s2.len() + 1);
    }
}

// ============================================================================
// Insert lemmas
// ============================================================================

proof fn valid_enc_bounded(asm: &PageAssemblerState, id: PageId)
    requires valid_id(asm, id),
    ensures enc(id, asm.blocks_per_layer) < expected(asm),
{
    let l = id.layer as int;
    let b = id.block as int;
    let nl = asm.num_layers as int;
    let bpl = asm.blocks_per_layer as int;
    assert(l <= nl - 1 && b <= bpl - 1);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(bpl, (nl - 1), 1);
    assert((nl - 1 + 1) * bpl == (nl - 1) * bpl + 1 * bpl);
    assert(nl * bpl == (nl - 1) * bpl + bpl);
    vstd::arithmetic::mul::lemma_mul_inequality(l, (nl - 1), bpl);
    assert(l * bpl + b <= (nl - 1) * bpl + (bpl - 1));
    assert(l * bpl + b < nl * bpl);
}

proof fn new_is_inv(asm: PageAssemblerState)
    requires asm.pages.len() == 0,
    ensures inv(&asm),
{
}

proof fn insert_preserves_inv(asm: PageAssemblerState, id: PageId)
    requires
        inv(&asm),
        valid_id(&asm, id),
    ensures inv(&insert_spec(asm, id)),
{
    let e = enc(id, asm.blocks_per_layer);
    if contains(asm.pages, e) {
        assert(insert_spec(asm, id).pages == asm.pages);
    } else {
        let new = insert_spec(asm, id);
        assert(new.pages == asm.pages.push(e));
        assert(new.pages.len() == asm.pages.len() + 1);
        valid_enc_bounded(&asm, id);
        assert forall |i: int| 0 <= i < new.pages.len() implies new.pages[i] < expected(&new) by {
            if i < asm.pages.len() {
                assert(new.pages[i] == asm.pages[i]);
            } else {
                assert(i == asm.pages.len());
                assert(new.pages[i] == e);
            }
        };
        assert forall |i: int, j: int| 0 <= i < j < new.pages.len()
            implies new.pages[i] != new.pages[j] by {
            if j < asm.pages.len() {
            } else {
                assert(j == asm.pages.len());
                assert(new.pages[j] == e);
                if new.pages[i] == e {
                    scan_finds(asm.pages, i as nat);
                    assert(contains(asm.pages, e));
                    assert(false);
                }
            }
        };
    }
}

// ============================================================================
// The three conservation laws
// ============================================================================

proof fn no_double_count(asm: PageAssemblerState)
    requires inv(&asm),
    ensures asm.pages.len() <= expected(&asm),
{
    assert forall |e: nat| arrived_set(asm.pages).contains(e) implies e < expected(&asm) by {
        arrived_set_membership(asm.pages, e);
        contains_char(asm.pages, e);
    };
    bounded_set_len(arrived_set(asm.pages), expected(&asm));
    seq_set_len_distinct(asm.pages, 0);
}

proof fn duplicates_never_increment_arrived(asm: PageAssemblerState, id: PageId)
    requires
        inv(&asm),
        contains(asm.pages, enc(id, asm.blocks_per_layer)),
    ensures
        insert_spec(asm, id).pages == asm.pages,
        insert_spec(asm, id).duplicates == asm.duplicates + 1,
        arrived_set(insert_spec(asm, id).pages) == arrived_set(asm.pages),
{
}

proof fn insert_new_increments_arrived(asm: PageAssemblerState, id: PageId)
    requires
        inv(&asm),
        valid_id(&asm, id),
        !contains(asm.pages, enc(id, asm.blocks_per_layer)),
    ensures insert_spec(asm, id).pages.len() == asm.pages.len() + 1,
{
}

proof fn hydrated_iff_complete(asm: PageAssemblerState)
    requires inv(&asm),
    ensures hydrated(&asm) <==> complete(&asm),
{
    no_double_count(asm);
    seq_set_len_distinct(asm.pages, 0);
    if complete(&asm) {
        assert forall |e: nat| arrived_set(asm.pages).contains(e) implies e < expected(&asm) by {
            arrived_set_membership(asm.pages, e);
            contains_char(asm.pages, e);
        };
        assert forall |e: nat| e < expected(&asm) implies arrived_set(asm.pages).contains(e) by {
            arrived_set_membership(asm.pages, e);
        };
        full_domain_len(arrived_set(asm.pages), expected(&asm));
    }
    if hydrated(&asm) && !complete(&asm) {
        assert(exists |e: nat| e < expected(&asm) && !contains(asm.pages, e));
        let e0 = choose |e: nat| e < expected(&asm) && !contains(asm.pages, e);
        let s = arrived_set(asm.pages).insert(e0);
        assert forall |x: nat| s.contains(x) implies x < expected(&asm) by {
            if x == e0 {
            } else {
                set::lemma_set_insert_different(arrived_set(asm.pages), x, e0);
                arrived_set_membership(asm.pages, x);
                contains_char(asm.pages, x);
            }
        };
        set::lemma_set_insert_len(arrived_set(asm.pages), e0);
        arrived_set_membership(asm.pages, e0);
        bounded_set_len(s, expected(&asm));
        assert(s.len() == asm.pages.len() + 1 == expected(&asm) + 1);
        assert(false);
    }
}

// round 16 (sender reconnect): the receiver's ack word is packed as
// (epoch_gen << 32) | last_applied_in_epoch. The strict lexicographic
// monotonicity is what makes the reconnect protocol sound:
// - a reconnecting sender (new epoch gen G) waits for pack(G, 0)
//   before its first flush, which NO word of the dead epoch G-1 can
//   ever satisfy (so a stale ack word cannot license writing into a
//   slot the receiver has not consumed for the new epoch);
// - flush >= 3 backpressure keeps its exact per-epoch meaning, since
//   within an epoch the applied seq is strictly monotone.
// Mirrored inline next to the packing code in
// engine/src/net_transfer.rs (pack_ack_word).
pub open spec fn ack_word(gen: nat, applied: nat) -> nat
    recommends gen <= 0xFFFF_FFFF, applied <= 0xFFFF_FFFF
{
    gen * 0x1_0000_0000 + applied
}

proof fn ack_word_newer_epoch_dominates(g: nat, a: nat)
    requires g < 0xFFFF_FFFF, a <= 0xFFFF_FFFF,
    ensures ack_word(g, a) < ack_word(g + 1, 0),
{
}

proof fn ack_word_applied_strictly_monotone(g: nat, a: nat, b: nat)
    requires a < b,
    ensures ack_word(g, a) < ack_word(g, b),
{
}

proof fn ack_word_epoch_zero_is_legacy_seq(applied: nat)
    requires applied <= 0xFFFF_FFFF,
    ensures ack_word(0, applied) == applied,
{
}

fn main() {}

} // verus!
