// Minimal repro: does get_local_md fail after creating a POSIX backend?
use nixl_sys::*;

fn main() {
    let agent = Agent::new("repro").unwrap();
    println!("agent ok");
    let md0 = agent.get_local_md().unwrap();
    println!("md before backend: {} bytes", md0.len());
    let (_mems, params) = agent.get_plugin_params("POSIX").unwrap();
    let _backend = agent.create_backend("POSIX", &params).unwrap();
    println!("backend ok");
    match agent.get_local_md() {
        Ok(md) => println!("md after backend: {} bytes", md.len()),
        Err(e) => println!("md after backend FAILED: {e:?}"),
    }
    let mut buf: Vec<u8> = vec![0; 4096];
    // register a DramBuffer-like region
    #[derive(Debug)]
    struct V(Vec<u8>);
    impl MemoryRegion for V {
        fn size(&self) -> usize { self.0.len() }
        unsafe fn as_ptr(&self) -> *const u8 { self.0.as_ptr() }
    }
    impl NixlDescriptor for V {
        fn mem_type(&self) -> MemType { MemType::Dram }
        fn device_id(&self) -> u64 { 0 }
    }
    let mut v = V(std::mem::take(&mut buf));
    let _h = agent.register_memory(&v, None).unwrap();
    println!("registered ok");
    match agent.get_local_md() {
        Ok(md) => println!("md after register: {} bytes", md.len()),
        Err(e) => println!("md after register FAILED: {e:?}"),
    }
    let _ = &mut v;
}
