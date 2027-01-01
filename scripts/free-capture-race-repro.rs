//! Reproducer: deferred cuMemFreeAsync (background retirement thread) racing
//! stream-capture teardown (cuStreamEndCapture) on the same stream crashes
//! inside libcuda with a NULL/garbage internal deref (RELAXED capture mode).
//!
//! Observed: SIGSEGV at libcuda+0x4ab6b8 (`mov 0x120(%rax),%rdi` with rax=0)
//! on the "cuda-resource-retirement" thread while the main thread is inside
//! cuStreamEndCapture / cuStreamSynchronize. Run in a loop; crashes within
//! seconds-to-minutes.

use cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;

fn main() {
    let ctx = cuda_core::Context::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let mode = cuda_core::sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
    let mut rounds = 0u64;
    loop {
        rounds += 1;
        // Build a retirement backlog: stream-ordered allocations whose Drop
        // defers cuMemFreeAsync to the background retirement thread.
        let bufs: Vec<_> = (0..128)
            .map(|_| {
                let ptr =
                    unsafe { cuda_core::memory::malloc_async(stream.cu_stream(), 4096).unwrap() };
                unsafe {
                    cuda_core::RawDeviceBuffer::from_raw_parts_async(ptr, 4096, stream.clone())
                }
            })
            .collect();
        drop(bufs);
        // Do NOT sync first: the retirement thread's frees must land while
        // the capture loop below is running.
        let mut captured = 0u32;
        for _ in 0..64 {
            unsafe { stream.begin_capture(mode).expect("begin_capture") };
            unsafe { stream.end_capture().expect("end_capture") };
            captured += 1;
        }
        stream.synchronize().unwrap();
        // Give the retirement thread room to drain its backlog: without
        // this the allocation rate outpaces deferred frees that are stuck
        // retrying through capture windows (v1 retry behavior), and the
        // repro OOMs instead of exercising the race.
        std::thread::sleep(std::time::Duration::from_millis(10));
        if rounds % 10 == 0 {
            eprintln!("round {rounds} ok ({captured} captures)");
        }
    }
}
