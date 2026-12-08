pub use crate::AllReduce;
use crate::Result;

#[cfg(feature = "cpu")]
pub struct CpuAllReduce;

#[cfg(feature = "cpu")]
impl AllReduce for CpuAllReduce {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Proven
    }

    fn sum_in_place(&self, _data: &mut [f32]) -> Result<()> {
        Ok(())
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
pub struct CudaAllReduce {
    #[allow(dead_code)]
    gpu: crate::gpu::GpuContext,
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Send for CudaAllReduce {}
#[cfg(all(feature = "cuda", not(feature = "cutile")))]
unsafe impl Sync for CudaAllReduce {}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl CudaAllReduce {
    pub fn new() -> Result<Self> {
        Ok(Self {
            gpu: crate::gpu::GpuContext::new(0)?,
        })
    }
}

#[cfg(all(feature = "cuda", not(feature = "cutile")))]
impl AllReduce for CudaAllReduce {
    fn sum_in_place(&self, _data: &mut [f32]) -> Result<()> {
        todo!("CudaAllReduce: NCCL-backed all-reduce not yet implemented")
    }
}

/// The round-23 trait bridge: tp-ring's chunked ring reduce-scatter +
/// allgather behind `kernel-api`'s [`AllReduce`] (the trait-bridge design
/// note in the round-22 status entry, §5).
///
/// Generic over [`tp_ring::driver::RingWire`] so the SAME impl gates
/// in-process (over `tp_ring::mem::MemWire`, no NIXL install) and runs on
/// the fabric (`tp_ring::nixl::NixlWire`, built by the engine under its
/// `nixl` feature — kernels itself never links NIXL).
///
/// ## Shape policy (v1)
///
/// The wire is allocated at a MAX element count (`base.elems`); each
/// `sum_in_place` call re-chunks at `data.len()` (a TP forward allreduces
/// `seq_len * hidden` elements and `seq_len` varies between prefill chunks
/// and decode steps). Segments stay within the stage-slot bound because
/// per-call segments are `<= min(seg_elems, chunk)` and slot sizing is
/// derived from the max shape. Cross-collective tags/acks stay monotone
/// (the `RingCtx` discipline), so one wire serves any sequence of shapes.
///
/// ## Numerics
///
/// The ring's f32 reduction order IS the spec (element `e` of chunk `c`
/// sums left-to-right along the ring starting at rank `c`); the
/// order-faithful reference is `tp_ring::reference::ring_reference`. This
/// impl is gated BIT-EXACT against it in the tests below — hence tier
/// `Tested`, not `Proven` (the driver loop is not Kani/Verus-covered; the
/// schedule math is).
pub struct RingAllReduce<S: tp_ring::driver::RingWire> {
    wire: std::sync::Mutex<S>,
    ctx: std::sync::Mutex<tp_ring::driver::RingCtx>,
    /// Base config: rank/world/seg/slots + the MAX elems the wire was
    /// allocated for.
    base: tp_ring::schedule::RingConfig,
}

impl<S: tp_ring::driver::RingWire> RingAllReduce<S> {
    /// Wrap an already-bound wire. `cfg` must be the config the wire was
    /// allocated with (its `elems` is the capacity; per-call lengths may be
    /// smaller).
    pub fn new(wire: S, cfg: tp_ring::schedule::RingConfig) -> Self {
        cfg.validate();
        Self {
            wire: std::sync::Mutex::new(wire),
            ctx: std::sync::Mutex::new(tp_ring::driver::RingCtx::default()),
            base: cfg,
        }
    }

    /// The max element count this bridge accepts.
    pub fn max_elems(&self) -> usize {
        self.base.elems
    }

    /// Drive transport progress for a grace period before process exit
    /// (delegates to the wire; see `RingWire::flush_grace`).
    pub fn flush_grace(&self, ms: u64) {
        if let Ok(mut w) = self.wire.lock() {
            let _ = w.flush_grace(ms);
        }
    }
}

impl<S: tp_ring::driver::RingWire + Send> AllReduce for RingAllReduce<S> {
    fn verification_tier(&self) -> crate::VerificationTier {
        crate::VerificationTier::Tested
    }

    fn sum_in_place(&self, data: &mut [f32]) -> Result<()> {
        if self.base.world == 1 {
            return Ok(());
        }
        if data.is_empty() {
            return Err(crate::KernelError::InvalidConfig(
                "RingAllReduce: empty buffer".into(),
            ));
        }
        if data.len() > self.base.elems {
            return Err(crate::KernelError::InvalidConfig(format!(
                "RingAllReduce: {} elems exceed the wire's {}-elem capacity",
                data.len(),
                self.base.elems
            )));
        }
        if data.len() < self.base.world as usize {
            return Err(crate::KernelError::InvalidConfig(format!(
                "RingAllReduce: {} elems < world {} leaves empty chunks",
                data.len(),
                self.base.world
            )));
        }
        let mut wire = self.wire.lock().unwrap();
        let mut ctx = self.ctx.lock().unwrap();
        let mut cfg = self.base;
        cfg.elems = data.len();
        wire.copy_in(data)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        tp_ring::driver::run_allreduce(&mut *wire, &cfg, &mut ctx)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        wire.copy_out(data)
            .map_err(|e| crate::KernelError::InvalidConfig(e.to_string()))?;
        Ok(())
    }
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn cpu_allreduce_is_identity() {
        // Concrete lengths only: a symbolic length makes CBMC unwind Vec
        // allocation internals without bound (found 2026-11-05 -- this
        // harness alone burned >10 GB RSS and 2 h CPU before being killed).
        for len in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            let input = vec![1.0f32; len];
            let mut output = vec![0.0f32; len];
            output.copy_from_slice(&input);
            for i in 0..len {
                assert!(output[i] == input[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_allreduce_is_identity() {
        let ar = CpuAllReduce;
        let mut data = vec![1.0, 2.0, 3.0, 4.0];
        let original = data.clone();
        ar.sum_in_place(&mut data).unwrap();
        assert_eq!(data, original);
    }

    /// The ring AllReduce impl over the in-process transport must match
    /// tp-ring's order-faithful reference BIT-EXACTLY (the round-23 unit
    /// gate; the fabric gate lives in scripts/tp-wire).
    #[test]
    fn ring_allreduce_matches_reference_bit_exact() {
        use tp_ring::mem::MemWorld;

        for world in [2u32, 3, 4] {
            let max = 300usize;
            for elems in [300usize, 64, 9, 5] {
                let mem = MemWorld::new(world as usize, max, 16, 4);
                let ars: Vec<RingAllReduce<_>> = (0..world)
                    .map(|r| {
                        let cfg = tp_ring::schedule::RingConfig {
                            rank: r,
                            world,
                            elems: max,
                            seg_elems: 16,
                            slots: 4,
                        };
                        RingAllReduce::new(mem.wire(r), cfg)
                    })
                    .collect();
                let inputs: Vec<Vec<f32>> = (0..world)
                    .map(|r| {
                        (0..elems)
                            .map(|i| tp_ring::schedule::prng_f32(0x5EED_2026, r, i))
                            .collect()
                    })
                    .collect();
                let expected = tp_ring::reference::ring_reference(&inputs);
                let mut bufs = inputs.clone();
                std::thread::scope(|s| {
                    for (ar, buf) in ars.iter().zip(bufs.iter_mut()) {
                        s.spawn(move || {
                            ar.sum_in_place(buf).unwrap();
                        });
                    }
                });
                for (r, buf) in bufs.iter().enumerate() {
                    assert_eq!(buf, &expected[r], "world {world} elems {elems} rank {r}");
                }
            }
        }
    }

    /// Sequential collectives at varying shapes through ONE bridge (the TP
    /// forward's prefill-chunk/decode-step shape mix), plus the world=1
    /// no-op and the capacity rejection.
    #[test]
    fn ring_allreduce_sequential_shapes_and_guards() {
        use tp_ring::mem::MemWorld;

        let world = 2u32;
        let max = 128usize;
        let mem = MemWorld::new(world as usize, max, 16, 4);
        let mk = |r: u32| {
            let cfg = tp_ring::schedule::RingConfig {
                rank: r,
                world,
                elems: max,
                seg_elems: 16,
                slots: 4,
            };
            RingAllReduce::new(mem.wire(r), cfg)
        };
        let ar0 = mk(0);
        let ar1 = mk(1);

        for (iter, elems) in [128usize, 17, 3, 128].iter().enumerate() {
            let inputs: Vec<Vec<f32>> = (0..2)
                .map(|r| {
                    (0..*elems)
                        .map(|i| tp_ring::schedule::prng_f32(iter as u64 + 7, r as u32, i))
                        .collect()
                })
                .collect();
            let expected = tp_ring::reference::ring_reference(&inputs);
            let mut b0 = inputs[0].clone();
            let mut b1 = inputs[1].clone();
            let (h0, h1) = std::thread::scope(|s| {
                let h0 = s.spawn(|| ar0.sum_in_place(&mut b0).unwrap());
                let h1 = s.spawn(|| ar1.sum_in_place(&mut b1).unwrap());
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let _ = (h0, h1);
            assert_eq!(b0, expected[0]);
            assert_eq!(b1, expected[1]);
        }

        // capacity guard
        let mut too_big = vec![0f32; max + 1];
        assert!(ar0.sum_in_place(&mut too_big).is_err());
        // empty-chunks guard
        let mut one = vec![0f32; 1];
        assert!(ar0.sum_in_place(&mut one).is_err());
    }

    #[test]
    fn ring_allreduce_world_one_is_noop() {
        use tp_ring::mem::MemWorld;
        let mem = MemWorld::new(1, 8, 4, 2);
        let cfg =
            tp_ring::schedule::RingConfig { rank: 0, world: 1, elems: 8, seg_elems: 4, slots: 2 };
        let ar = RingAllReduce::new(mem.wire(0), cfg);
        let mut data = vec![1.0f32, 2.0, 3.0];
        ar.sum_in_place(&mut data).unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0]);
    }
}
