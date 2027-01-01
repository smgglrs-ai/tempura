//! GPU KV page-run allocator (p20 step 4b) -- pure integer logic, ungated
//! so `cargo kani` (featureless) can verify it.
//!
//! A [`PageRunAllocator`] hands out CONTIGUOUS runs of pages from a fixed
//! page universe.  Sequences hold runs, so a sequence's block table is
//! affine (`base_page + i`) and every reader that assumes contiguity
//! works from a base-shifted pointer -- no kernel/PTX changes.  Full
//! per-page fragmentation (non-contiguous runs) is deliberately NOT
//! supported here; that would require table-aware decode kernels (see
//! the p20 notes in AGENTS.md).
//!
//! VERIFICATION-FRIENDLY DESIGN (the 2026-11-12 lesson, same class as
//! the moe.rs route() precedent): the free list is a FIXED-CAPACITY
//! array manipulated only via in-place edits and swap-remove -- no
//! sorted-order shifting (Vec insert/remove memmove made CBMC OOM/heap-
//! corrupt at 20+ GB even on a 125 GB host).  Consequences:
//! - the list is UNSORTED; `alloc` is any-fit (scan order), which is
//!   equivalent for run allocation;
//! - `free` coalesces by repeated merge scans until no adjacent pair
//!   remains (maximal coalescing -- the Verus-modeled invariant).
//!
//! Invariants (Kani-verified below):
//! - runs are within `[0, total_pages)` and non-empty
//! - free runs are pairwise disjoint and non-adjacent (maximal
//!   coalescing)
//! - conservation: free pages + allocated pages == total_pages

/// Maximum free-list entries.  Entries are bounded by live allocated
/// runs + 1 (each `free` coalesces before taking a new slot); a pool
/// serving more concurrently-fragmented runs than this panics with a
/// clear message.  128 is far beyond any realistic serving topology.
pub const MAX_FREE_RUNS: usize = 128;

/// A contiguous run of pages: `[start, start + pages)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub start: usize,
    pub pages: usize,
}

/// Any-fit run allocator with coalescing free, over `total_pages`.
#[derive(Debug, Clone)]
pub struct PageRunAllocator {
    free: [Run; MAX_FREE_RUNS],
    free_len: usize,
    total_pages: usize,
    /// Pages currently allocated (for conservation checks).
    allocated: usize,
}

impl PageRunAllocator {
    /// New allocator with the whole universe free.
    pub fn new(total_pages: usize) -> Self {
        let mut free = [Run { start: 0, pages: 0 }; MAX_FREE_RUNS];
        free[0] = Run {
            start: 0,
            pages: total_pages,
        };
        Self {
            free,
            free_len: usize::from(total_pages > 0),
            total_pages,
            allocated: 0,
        }
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn free_pages(&self) -> usize {
        // Plain indexed loop (verification-friendly: iterator-adapter
        // folds over runtime-length slices make CBMC explode).
        let mut sum = 0usize;
        let mut i = 0;
        while i < self.free_len {
            sum += self.free[i].pages;
            i += 1;
        }
        sum
    }

    pub fn allocated_pages(&self) -> usize {
        self.allocated
    }

    /// Allocate a contiguous run of `pages` pages (BEST-FIT: the
    /// smallest free run that fits, earliest-scanned on ties -- prefers
    /// holes over the big tail run).  Returns `None` if no free run
    /// fits.  Consumed runs are removed with swap-remove; a partially
    /// consumed run shrinks in place.
    pub fn alloc(&mut self, pages: usize) -> Option<Run> {
        if pages == 0 {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut i = 0;
        while i < self.free_len {
            if self.free[i].pages >= pages
                && best.is_none_or(|b| self.free[i].pages < self.free[b].pages)
            {
                best = Some(i);
            }
            i += 1;
        }
        let idx = best?;
        let run = Run {
            start: self.free[idx].start,
            pages,
        };
        let remainder = self.free[idx].pages - pages;
        if remainder == 0 {
            // Swap-remove (the list is unsorted).
            self.free[idx] = self.free[self.free_len - 1];
            self.free_len -= 1;
        } else {
            self.free[idx] = Run {
                start: self.free[idx].start + pages,
                pages: remainder,
            };
        }
        self.allocated += pages;
        Some(run)
    }

    /// Allocate a contiguous run of `pages` pages from the LARGEST free
    /// run (ties: earliest scanned).  Worst-fit placement for the
    /// serving pool: it keeps small holes available for small runs and
    /// leaves large remainders contiguous, where best-fit shards the
    /// big tail run into unusable slivers (the 2026-12-08d thrash:
    /// 82 pages free, largest contiguous run 48).
    pub fn alloc_from_largest(&mut self, pages: usize) -> Option<Run> {
        if pages == 0 {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut i = 0;
        while i < self.free_len {
            if self.free[i].pages >= pages
                && best.is_none_or(|b| self.free[i].pages > self.free[b].pages)
            {
                best = Some(i);
            }
            i += 1;
        }
        let idx = best?;
        let run = Run {
            start: self.free[idx].start,
            pages,
        };
        let remainder = self.free[idx].pages - pages;
        if remainder == 0 {
            self.free[idx] = self.free[self.free_len - 1];
            self.free_len -= 1;
        } else {
            self.free[idx] = Run {
                start: self.free[idx].start + pages,
                pages: remainder,
            };
        }
        self.allocated += pages;
        Some(run)
    }

    /// Free a previously allocated run, coalescing with adjacent free
    /// runs until none remain adjacent (maximal coalescing).
    pub fn free(&mut self, mut run: Run) {
        if run.pages == 0 || run.start + run.pages > self.total_pages {
            return;
        }
        self.allocated -= run.pages;

        // Absorb every free run adjacent to `run` (swap-removing each
        // from the list), extending `run`, until nothing is adjacent.
        // Then append the fully coalesced run once.
        loop {
            let mut absorbed: Option<usize> = None;
            let mut i = 0;
            while i < self.free_len {
                // free[i] ends exactly where run starts.
                if self.free[i].start + self.free[i].pages == run.start {
                    run = Run {
                        start: self.free[i].start,
                        pages: self.free[i].pages + run.pages,
                    };
                    absorbed = Some(i);
                    break;
                }
                // free[i] starts exactly where run ends.
                if self.free[i].start == run.start + run.pages {
                    run = Run {
                        start: run.start,
                        pages: run.pages + self.free[i].pages,
                    };
                    absorbed = Some(i);
                    break;
                }
                i += 1;
            }
            match absorbed {
                Some(i) => {
                    self.free[i] = self.free[self.free_len - 1];
                    self.free_len -= 1;
                }
                None => break,
            }
        }

        assert!(
            self.free_len < MAX_FREE_RUNS,
            "PageRunAllocator free-list overflow: more than {MAX_FREE_RUNS} \
             concurrently fragmented runs"
        );
        self.free[self.free_len] = run;
        self.free_len += 1;
    }

    /// Allocate a contiguous run of EXACTLY `pages` pages starting at
    /// `start` (the compaction path's destination: the plan computed the
    /// exact relocation target and the engine must take precisely that
    /// run, not any-fit's choice).  Returns `None` when [start,
    /// start+pages) is not inside a single free run.  Consumed runs
    /// shrink in place or swap-remove, exactly like `alloc`.
    pub fn alloc_exact_at(&mut self, start: usize, pages: usize) -> Option<Run> {
        if pages == 0 || start + pages > self.total_pages {
            return None;
        }
        let mut i = 0;
        while i < self.free_len {
            let f = self.free[i];
            if f.start <= start && f.start + f.pages >= start + pages {
                // Carve [start, start+pages) out of this free run.  Both
                // sides of the carve may be non-empty (a mid-run
                // destination) -- split into (left, right) and keep both.
                let left = Run {
                    start: f.start,
                    pages: start - f.start,
                };
                let right = Run {
                    start: start + pages,
                    pages: f.start + f.pages - (start + pages),
                };
                // Swap-remove the carved run, then re-add the remainders.
                // A mid-run carve needs BOTH sides back: assert room for
                // two entries (the list lost one slot to the swap-remove
                // and gains up to two).
                self.free[i] = self.free[self.free_len - 1];
                self.free_len -= 1;
                assert!(
                    left.pages == 0 || right.pages == 0 || self.free_len + 1 < MAX_FREE_RUNS,
                    "PageRunAllocator free-list overflow: mid-run carve with no free slot"
                );
                if left.pages > 0 {
                    self.free[self.free_len] = left;
                    self.free_len += 1;
                }
                if right.pages > 0 {
                    self.free[self.free_len] = right;
                    self.free_len += 1;
                }
                self.allocated += pages;
                return Some(Run { start, pages });
            }
            i += 1;
        }
        None
    }

    /// Plan a SINGLE-VICTIM compaction that makes a `need`-page
    /// contiguous allocation possible where the free-page count already
    /// suffices (the deferral signature the 2026-12-08d livelocks
    /// logged: "need 320 pages, 368 free" with no contiguous 320).
    ///
    /// The plan relocates ONE live run (the victim) into a hole that
    /// already fits it, so the pages it vacates coalesce with adjacent
    /// free space.  Returns `(victim, target)` -- the victim's CURRENT
    /// run and the EXACT destination run (allocate it with
    /// [`Self::alloc_exact_at`], copy the live KV stream-ordered, then
    /// `free(victim)`).
    ///
    /// Policy (matches tla/BatchScheduler.tla's Compact action):
    /// - victims are tried SMALLEST FIRST -- the cheapest live KV to
    ///   copy (smallest relocatable set);
    /// - destinations are tried smallest-fitting first and the FIRST
    ///   plan that delivers the promise wins;
    /// - the move must be a STRICT improvement: the post-move free list
    ///   must offer a `need`-page run (the anti-churn filter -- a
    ///   non-improving move cannot match the TLA+ guard
    ///   LargestFreeRun' > LargestFreeRun and would ping-pong).
    ///
    /// Pure: evaluates each candidate on a CLONE, never mutates.
    /// VERIFICATION-FRIENDLY (the 2026-11-12 lesson + this round's
    /// Kani run): NO Vec::sort -- CBMC cannot unwind slice::sort's
    /// median3_rec recursion (the first harness attempt hung in it);
    /// the victim and destination orders are plain selection loops
    /// over the fixed-capacity arrays.
    pub fn plan_compaction(&self, live: &[Run], need: usize) -> Option<(Run, Run)> {
        if need == 0 || need > self.total_pages {
            return None;
        }
        let n = live.len();
        if n == 0 {
            return None;
        }
        // Smallest-untried-victim selection (O(n^2) over the tiny live
        // set, no sort, index-marked instead of reordered).
        let mut tried = vec![false; n];
        for _ in 0..n {
            let mut next = usize::MAX;
            let mut next_pages = usize::MAX;
            let mut i = 0;
            while i < n {
                if !tried[i] && live[i].pages > 0 && live[i].pages < next_pages {
                    next = i;
                    next_pages = live[i].pages;
                }
                i += 1;
            }
            if next == usize::MAX {
                break;
            }
            tried[next] = true;
            let victim = live[next];
            // Destination candidates: current free runs fitting the
            // whole victim; SMALLEST-FITTING FIRST (selection again --
            // fill a hole that would otherwise stay a sliver, leaving
            // big runs whole for the growth that triggered this).  ALL
            // fitting holes are tried in that order until a plan
            // delivers the promise.
            let mut dest_tried = vec![false; self.free_len];
            for _ in 0..self.free_len {
                let mut dest = None;
                let mut dest_pages = usize::MAX;
                let mut dest_idx = usize::MAX;
                let mut j = 0;
                while j < self.free_len {
                    let f = self.free[j];
                    if !dest_tried[j] && f.pages >= victim.pages && f.pages < dest_pages {
                        dest = Some(f);
                        dest_pages = f.pages;
                        dest_idx = j;
                    }
                    j += 1;
                }
                if dest_idx == usize::MAX {
                    break;
                }
                dest_tried[dest_idx] = true;
                let d = dest.unwrap();
                let mut sim = self.clone();
                if sim.alloc_exact_at(d.start, victim.pages).is_none() {
                    continue;
                }
                sim.free(victim);
                if sim.largest_free_run() >= need {
                    return Some((
                        victim,
                        Run {
                            start: d.start,
                            pages: victim.pages,
                        },
                    ));
                }
            }
        }
        None
    }

    /// Free-list state (for tests/verification).
    pub fn free_runs(&self) -> &[Run] {
        &self.free[..self.free_len]
    }

    /// Largest CONTIGUOUS free run (pages).  `free_pages()` counts pages;
    /// this is what an allocation can actually use -- the two diverge
    /// under fragmentation, and every pool-pressure decision that gates
    /// an allocation must use THIS one (the 2026-12-08d livelocks: the
    /// admission gate passed on `free_pages` while the contiguous alloc
    /// failed, spinning admit/requeue forever).
    pub fn largest_free_run(&self) -> usize {
        let mut largest = 0usize;
        let mut i = 0;
        while i < self.free_len {
            if self.free[i].pages > largest {
                largest = self.free[i].pages;
            }
            i += 1;
        }
        largest
    }

    /// Extend the run `[start, start + pages)` to `target_pages` pages IN
    /// PLACE if the pages immediately after it are free (growth without
    /// reallocation -- keeps baked CUDA-graph pointers stable).  Returns
    /// `true` on success (including the trivial already-big-enough case).
    pub fn try_extend(&mut self, start: usize, pages: usize, target_pages: usize) -> bool {
        if target_pages <= pages {
            return true;
        }
        let extra = target_pages - pages;
        let end = start + pages;
        let mut i = 0;
        while i < self.free_len {
            if self.free[i].start == end && self.free[i].pages >= extra {
                // Absorb `extra` pages from the front of this free run.
                let remainder = self.free[i].pages - extra;
                if remainder == 0 {
                    self.free[i] = self.free[self.free_len - 1];
                    self.free_len -= 1;
                } else {
                    self.free[i] = Run {
                        start: end + extra,
                        pages: remainder,
                    };
                }
                self.allocated += extra;
                return true;
            }
            i += 1;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_sequential_then_free_coalesces() {
        let mut a = PageRunAllocator::new(64);
        let r0 = a.alloc(16).unwrap();
        let r1 = a.alloc(16).unwrap();
        let r2 = a.alloc(16).unwrap();
        assert_eq!(r0.start, 0);
        assert_eq!(r1.start, 16);
        assert_eq!(r2.start, 32);
        assert_eq!(a.free_pages(), 16);

        // Free r1: hole at [16, 32).
        a.free(r1);
        assert_eq!(a.free_runs().len(), 2);

        // A 16-page alloc fits either the hole or the (equally sized)
        // tail run -- best-fit ties break to the earliest scanned.
        let r3 = a.alloc(16).unwrap();
        assert_eq!(r3.pages, 16);
        assert!(r3.start == 16 || r3.start == 48, "r3={r3:?}");

        // Free everything -> one coalesced run covering the universe.
        a.free(r0);
        a.free(r2);
        a.free(r3);
        assert_eq!(a.free_runs().len(), 1);
        assert_eq!(a.free_runs()[0].start, 0);
        assert_eq!(a.free_runs()[0].pages, 64);
        assert_eq!(a.allocated_pages(), 0);
    }

    #[test]
    fn triple_fragmentation_coalesces() {
        let mut a = PageRunAllocator::new(48);
        let r0 = a.alloc(16).unwrap();
        let r1 = a.alloc(16).unwrap();
        let r2 = a.alloc(16).unwrap();
        // Free r0 and r2 (r1 keeps [16,32) live): two holes.
        a.free(r0);
        a.free(r2);
        assert_eq!(a.free_runs().len(), 2);
        // Free r1: everything must coalesce back to one run.
        a.free(r1);
        assert_eq!(a.free_runs().len(), 1);
        assert_eq!(a.free_runs()[0].pages, 48);
    }

    #[test]
    fn oversize_alloc_fails() {
        let mut a = PageRunAllocator::new(10);
        assert!(a.alloc(11).is_none());
        assert_eq!(a.free_pages(), 10);
    }

    #[test]
    fn largest_free_run_tracks_fragmentation() {
        // The 2026-12-08d livelock signature: free-page COUNT is large
        // while the largest CONTIGUOUS run is small -- a count-based
        // gate passes where an allocation cannot succeed.
        let mut a = PageRunAllocator::new(64);
        // Allocate 4 x 16, then free the even ones: two 16-page holes
        // plus nothing else (odd ones hold [16,32) and [48,64)).
        let r0 = a.alloc(16).unwrap();
        let r1 = a.alloc(16).unwrap();
        let r2 = a.alloc(16).unwrap();
        let r3 = a.alloc(16).unwrap();
        a.free(r0);
        a.free(r2);
        assert_eq!(a.free_pages(), 32);
        assert_eq!(a.largest_free_run(), 16, "two scattered 16-page holes");
        // A 32-page alloc fails despite 32 free pages.
        assert!(a.alloc(32).is_none());
        // Free r1: [0,32) and [32,48) coalesce -> one 48-page run.
        a.free(r1);
        assert_eq!(a.free_pages(), 48);
        assert_eq!(a.largest_free_run(), 48);
        // Free r3: the whole universe coalesces.
        a.free(r3);
        assert_eq!(a.largest_free_run(), 64);
        assert_eq!(a.free_pages(), 64);
    }

    #[test]
    fn largest_free_run_empty_and_full() {
        let mut a = PageRunAllocator::new(8);
        assert_eq!(a.largest_free_run(), 8);
        let r = a.alloc(8).unwrap();
        assert_eq!(a.largest_free_run(), 0);
        assert_eq!(a.free_pages(), 0);
        a.free(r);
        assert_eq!(a.largest_free_run(), 8);
    }

    #[test]
    fn alloc_from_largest_preserves_small_holes() {
        // Worst-fit serving placement: a small run is carved from the
        // LARGEST free run, leaving the small holes intact for small
        // allocations -- best-fit would shard the big tail run.
        let mut a = PageRunAllocator::new(64);
        let r0 = a.alloc(16).unwrap(); // [0,16)
        let r1 = a.alloc(16).unwrap(); // [16,32)
        let r2 = a.alloc(16).unwrap(); // [32,48)
        a.free(r0); // hole [0,16)
        a.free(r2); // hole [32,48); tail [48,64) free
                    // 8 pages from the largest run: the tail (16) ties with the
                    // holes; from_largest picks a 16-page run (any tie) -- carve 8.
        let r3 = a.alloc_from_largest(8).unwrap();
        assert_eq!(r3.pages, 8);
        // The other 16-page runs remain whole: a 16-page allocation
        // still succeeds (best-fit would also, but from_largest must
        // not have consumed a hole without leaving 16 contiguous).
        let r4 = a.alloc(16).unwrap();
        assert_eq!(r4.pages, 16);
        a.free(r1);
        a.free(r3);
        a.free(r4);
        assert_eq!(a.largest_free_run(), 64);
        assert_eq!(a.free_pages(), 64);
    }

    #[test]
    fn try_extend_in_place_when_adjacent_free() {
        let mut a = PageRunAllocator::new(32);
        let r0 = a.alloc(8).unwrap(); // [0,8)
        let r1 = a.alloc(8).unwrap(); // [8,16) blocks extension
        assert!(!a.try_extend(r0.start, r0.pages, 12));
        // Free the blocker: extension now succeeds in place.
        a.free(r1);
        assert!(a.try_extend(r0.start, r0.pages, 12));
        assert_eq!(a.allocated_pages(), 12);
        assert_eq!(a.free_pages(), 20);
        // The extended run [0,12) stays allocated.  Freeing r1 coalesced
        // with the tail into one [8,32) run; the extension consumed
        // [8,12), so a fresh 16-page alloc lands at [12,28) -- disjoint.
        let r2 = a.alloc(16).unwrap();
        assert_eq!(r2.start, 12);
        assert_eq!(a.free_pages(), 4);
    }

    #[test]
    fn alloc_exact_at_carves_mid_run() {
        let mut a = PageRunAllocator::new(32);
        // Free universe [0,32).  Carve [8,16) out of the middle.
        let r = a.alloc_exact_at(8, 8).unwrap();
        assert_eq!(r, Run { start: 8, pages: 8 });
        assert_eq!(a.free_pages(), 24);
        assert_eq!(a.allocated_pages(), 8);
        // Two remainders: [0,8) and [16,32) -- both intact and usable.
        let r2 = a.alloc_exact_at(16, 16).unwrap();
        assert_eq!(
            r2,
            Run {
                start: 16,
                pages: 16
            }
        );
        // Rejected: not inside a single free run (crosses the [8,16) run).
        assert!(a.alloc_exact_at(4, 8).is_none());
        // Out of bounds.
        assert!(a.alloc_exact_at(28, 8).is_none());
        assert!(a.alloc_exact_at(0, 0).is_none());
        // Conservation held through the carves.
        assert!(a.alloc_exact_at(0, 8).is_some());
        assert_eq!(a.allocated_pages(), 32);
        assert_eq!(a.free_pages(), 0);
    }

    #[test]
    fn plan_compaction_smallest_victim_coalesces() {
        // The 2026-12-08d signature, generalized: two live runs with
        // two free holes, enough TOTAL free pages (32) but no
        // contiguous 32 -- the deferral state.  Moving the SMALL
        // victim (8 pages) into the tail hole coalesces its vacated
        // [24,32) with the [0,24) hole into a 32-page run.
        let mut a = PageRunAllocator::new(64);
        let victim = a.alloc_exact_at(24, 8).unwrap(); // [24,32) live
        let blocker = a.alloc_exact_at(32, 24).unwrap(); // [32,56) live
                                                         // Free: [0,24) (24 pages) + [56,64) (8 pages) = 32 total,
                                                         // largest contiguous 24.
        assert_eq!(a.free_pages(), 32);
        assert_eq!(a.largest_free_run(), 24);
        assert!(a.alloc(32).is_none(), "count suffices, contiguity does not");
        let live = [victim, blocker];
        let (v, target) = a.plan_compaction(&live, 32).expect("plan exists");
        assert_eq!(v, victim, "smallest relocatable set first");
        assert_eq!(
            target,
            Run {
                start: 56,
                pages: 8
            },
            "smallest-fitting hole"
        );
        // Execute the plan: take the exact target, free the victim.
        assert_eq!(
            a.alloc_exact_at(target.start, target.pages).unwrap(),
            target
        );
        a.free(v);
        assert_eq!(a.free_pages(), 32, "conservation: pages moved, not created");
        assert_eq!(a.largest_free_run(), 32, "coalesced run fits the need");
        assert!(
            a.alloc(32).is_some(),
            "the unblocking condition the plan promised"
        );
    }

    #[test]
    fn plan_compaction_prefers_smallest_victim() {
        // Same signature with a 4-page and an 8-page live run: the
        // 4-page run is the cheaper copy AND moving it suffices, so the
        // plan must pick it even though relocating the bigger run
        // would also coalesce.
        let mut a = PageRunAllocator::new(48);
        let small = a.alloc_exact_at(20, 4).unwrap(); // [20,24) live
        let mid = a.alloc_exact_at(24, 8).unwrap(); // [24,32) live
                                                    // Free: [0,20) (20) + [32,48) (16) = 36 total, largest 20.
        assert_eq!(a.free_pages(), 36);
        assert_eq!(a.largest_free_run(), 20);
        assert!(a.alloc(24).is_none());
        let live = [small, mid];
        let (v, target) = a.plan_compaction(&live, 24).expect("plan exists");
        assert_eq!(v, small, "smallest relocatable set first (cheapest copy)");
        assert_eq!(target.pages, 4);
        // Vacated [20,24) coalesces with the [0,20) hole -> [0,24).
        assert_eq!(
            a.alloc_exact_at(target.start, target.pages).unwrap(),
            target
        );
        a.free(v);
        assert!(a.largest_free_run() >= 24);
        assert!(a.alloc(24).is_some());
    }

    #[test]
    fn plan_compaction_none_when_no_move_helps() {
        // Slivers smaller than every live run: no destination fits any
        // victim, so no single relocation can coalesce -- the plan
        // honestly returns None (the engine defers; the TLA+ model's
        // FailWaiting edge covers exactly this state).
        let mut a = PageRunAllocator::new(16);
        let r0 = a.alloc(4).unwrap(); // [0,4)
        let r1 = a.alloc(4).unwrap(); // [4,8)
        let r2 = a.alloc(4).unwrap(); // [8,12)
        let r3 = a.alloc(4).unwrap(); // [12,16)
                                      // Re-carve 1-page holes between the live runs: take page 4 back
                                      // from r1, page 8 from r2, page 12 from r3... simpler: free r1
                                      // and re-alloc its sub-runs, leaving 1-page slivers.
        a.free(r1);
        let x = a.alloc_exact_at(4, 3).unwrap(); // [4,7)
        a.free(r3);
        let y = a.alloc_exact_at(12, 3).unwrap(); // [12,15)
                                                  // Free: [7,8) (1 page) + [15,16) (1 page) = 2 pages... need a
                                                  // count-sufficient signature: use need 1?  need is one page --
                                                  // has a run.  Use the sliver geometry instead: free pages are
                                                  // exactly [7,8) and [15,16); need 2 with count 2 but largest 1.
        assert_eq!(a.free_pages(), 2);
        assert_eq!(a.largest_free_run(), 1);
        assert!(a.alloc(2).is_none(), "count suffices, contiguity does not");
        let live = [r0, x, r2, y];
        // Every live run is 3-4 pages; both free runs are 1 page -- no
        // destination exists at all.
        assert_eq!(a.plan_compaction(&live, 2), None);
        // A need a sliver-pair CAN serve via a move: relocate the 1-page
        // "run" x's neighbor?  Single-victim plans with a fitting
        // destination: none (all victims > 1 page).  None is the answer.
        assert_eq!(a.plan_compaction(&live, 1), None);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Free runs are pairwise disjoint, non-adjacent, in bounds, and
    /// non-empty.
    fn well_formed(a: &PageRunAllocator) -> bool {
        let n = a.free_len;
        let mut i = 0;
        while i < n {
            if a.free[i].pages == 0 || a.free[i].start + a.free[i].pages > a.total_pages() {
                return false;
            }
            let mut j = i + 1;
            while j < n {
                let (x, y) = (a.free[i], a.free[j]);
                let (lo, hi) = if x.start <= y.start { (x, y) } else { (y, x) };
                // Disjoint AND non-adjacent (maximal coalescing).
                if lo.start + lo.pages >= hi.start {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        true
    }

    /// Provable bound on the free-list length for the harness's concrete
    /// operation sequences (each `free` grows the list by at most one
    /// slot; the harness performs at most two).  Asserting this BEFORE
    /// each loop-bearing call lets CBMC bound the loop unwinding --
    /// without it, `free_len` is structurally <= MAX_FREE_RUNS (128) and
    /// every loop over it fails the unwind(20) bound.
    fn bounded(a: &PageRunAllocator) {
        assert!(a.free_len <= 8);
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn alloc_free_conservation_and_well_formed() {
        // Concrete universe (per the symbolic-length lesson); symbolic
        // request sizes exercise the best-fit/split/coalesce paths.  The
        // free list is a fixed-capacity array with swap-remove only --
        // no memmove loops for CBMC to explode on.
        let total: usize = 16;
        let mut a = PageRunAllocator::new(total);
        bounded(&a);
        assert!(well_formed(&a));
        assert!(a.free_pages() + a.allocated_pages() == total);

        let want1: usize = kani::any();
        kani::assume(want1 >= 1 && want1 <= total);
        let r1 = a.alloc(want1);
        assert!(r1.is_some());
        let r1 = r1.unwrap();
        assert!(r1.start + r1.pages <= total);
        bounded(&a);
        assert!(well_formed(&a));
        assert!(a.free_pages() + a.allocated_pages() == total);

        let want2: usize = kani::any();
        kani::assume(want2 >= 1 && want2 <= total);
        let r2 = a.alloc(want2);
        if let Some(r2) = r2 {
            // Distinct allocated runs never overlap.
            let (lo, hi) = if r1.start <= r2.start {
                (r1, r2)
            } else {
                (r2, r1)
            };
            assert!(lo.start + lo.pages <= hi.start);
            bounded(&a);
            assert!(well_formed(&a));
            assert!(a.free_pages() + a.allocated_pages() == total);
            a.free(r2);
            bounded(&a);
            assert!(well_formed(&a));
            assert!(a.free_pages() + a.allocated_pages() == total);
        }
        a.free(r1);
        bounded(&a);
        assert!(well_formed(&a));
        assert!(a.free_pages() + a.allocated_pages() == total);
        // After freeing everything the universe is one run again.
        assert!(a.free_runs().len() == 1);
        assert!(a.free_runs()[0].start == 0);
        assert!(a.free_runs()[0].pages == total);
    }

    /// The contiguity gate's core bound: the largest contiguous free
    /// run never exceeds the free-page count nor the universe, and an
    /// allocation of `largest_free_run()` pages always succeeds (the
    /// 2026-12-08d livelocks were exactly a gate that assumed the
    /// count implied allocability).
    #[kani::proof]
    #[kani::unwind(20)]
    fn largest_free_run_bounded_and_allocable() {
        let total: usize = 16;
        let mut a = PageRunAllocator::new(total);
        let want1: usize = kani::any();
        kani::assume(want1 >= 1 && want1 <= total);
        let r1 = a.alloc(want1).unwrap();
        let want2: usize = kani::any();
        kani::assume(want2 >= 1 && want2 <= total);
        if let Some(r2) = a.alloc(want2) {
            a.free(r2);
        }
        bounded(&a);
        assert!(well_formed(&a));
        assert!(a.largest_free_run() <= a.free_pages());
        assert!(a.largest_free_run() <= total);
        // Best-fit can always satisfy the largest run's size.
        let largest = a.largest_free_run();
        if largest > 0 {
            let r = a.alloc(largest).expect("largest run is allocatable");
            assert_eq!(r.pages, largest);
            assert!(a.largest_free_run() <= largest);
            a.free(r);
        }
        a.free(r1);
        assert_eq!(a.largest_free_run(), total);
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn free_rejected_out_of_bounds() {
        let mut a = PageRunAllocator::new(8);
        bounded(&a);
        let r = a.alloc(4).unwrap();
        a.free(Run {
            start: 4,
            pages: 100,
        });
        // The bogus free must not have corrupted state.
        bounded(&a);
        assert!(a.free_pages() + a.allocated_pages() == 8);
        assert!(well_formed(&a));
    }

    /// alloc_exact_at: any returned run is the exact requested geometry,
    /// in bounds, and conservation + well-formedness hold regardless of
    /// the (possibly rejected) request.
    #[kani::proof]
    #[kani::unwind(12)]
    fn alloc_exact_at_bounds_and_conservation() {
        let total: usize = 16;
        let mut a = PageRunAllocator::new(total);
        bounded(&a);
        let s: usize = kani::any();
        let n: usize = kani::any();
        kani::assume(n >= 1 && n <= total);
        kani::assume(s <= total);
        if let Some(r) = a.alloc_exact_at(s, n) {
            assert!(r.start == s && r.pages == n);
            assert!(s + n <= total);
        }
        bounded(&a);
        assert!(well_formed(&a));
        assert!(a.free_pages() + a.allocated_pages() == total);
    }

    /// plan_compaction: whatever plan comes back is EXECUTABLE (the
    /// exact target allocates), CONSERVING (free-page count unchanged
    /// by the move), keeps the allocator well-formed, and delivers its
    /// promise (a `need`-page contiguous run exists after the victim's
    /// pages are freed).  Concrete fragmented layout, symbolic need --
    /// the free-list geometry stays within the `bounded` unwinding
    /// budget (the 2026-11-12 lesson).
    #[kani::proof]
    #[kani::unwind(12)]
    fn plan_compaction_executable_and_conserving() {
        let mut a = PageRunAllocator::new(16);
        let v = a.alloc_exact_at(4, 4).unwrap(); // live victim [4,8)
        let _blocker = a.alloc_exact_at(8, 4).unwrap(); // live [8,12)
                                                        // Free space: [0,4) and [12,16) -- 8 pages, largest run 4.
        bounded(&a);
        let need: usize = kani::any();
        kani::assume(need >= 1 && need <= 16);
        if let Some((victim, target)) = a.plan_compaction(&[v], need) {
            assert_eq!(victim, v, "the only live run");
            assert_eq!(target.pages, v.pages, "destination holds the whole run");
            let free_before = a.free_pages();
            let got = a.alloc_exact_at(target.start, target.pages);
            assert!(got.is_some(), "the plan's target is allocatable");
            assert_eq!(got.unwrap(), target);
            a.free(victim);
            assert!(a.free_pages() == free_before, "page conservation");
            assert!(
                a.largest_free_run() >= need,
                "the plan's coalescing promise"
            );
            bounded(&a);
            assert!(well_formed(&a));
            assert!(a.free_pages() + a.allocated_pages() == 16);
        }
    }
}
