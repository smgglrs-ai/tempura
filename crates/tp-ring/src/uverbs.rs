//! The pure-Rust uverbs transport (feature `uverbs`) — the tp-uverbs SPIKE.
//!
//! Speaks the /dev/infiniband/uverbs* kernel ABI DIRECTLY: no libibverbs, no
//! UCX, no NIXL. The kernel mlx5 driver + firmware remain trusted
//! infrastructure (the CUDA-driver tier). Validated against the libibverbs
//! oracle (`oracle/uverbs-oracle.c`, the strace discipline) and transcribed
//! 1:1 from pinned sources:
//!
//! - `oracle/ib_user_verbs.h` — write-ABI core structs (kernel uapi, md5
//!   f063d32616e5bfdffc1fe69f6e61efef) + the word protocol, transcribed from
//!   kernel v6.12 uverbs_main.c ib_uverbs_write/verify_hdr (the GB10s run
//!   6.12.0-264.el10_3; rdma-core itself has moved to the ioctl ABI — the
//!   oracle's strace shows RDMA_VERBS_IOCTL, so the kernel source, not the
//!   oracle, is the ground truth here): `hdr.in_words * 4` MUST equal the
//!   FULL write() length INCLUDING the 8-byte hdr (else EINVAL); core req
//!   follows the hdr, UHW in follows the core req; the core resp is copied
//!   to the req's `response` user pointer, the UHW resp follows it
//!   (driver_udata.outbuf = response + resp_size); out_words*4 >= resp_size
//!   (else ENOSPC); command dispatch is uapi_get_method against the
//!   consecutive-from-zero enum ib_uverbs_write_cmds.
//! - `oracle/mlx5-abi.h` — mlx5 UHW structs + the fixed-offset mmap command
//!   enum (kernel uapi, md5 62b1409c523ff8d0481ed35068d5b874).
//! - kernel drivers/infiniband/hw/mlx5/{main.c,cq.c,qp.c} — UHW validation,
//!   static-bfreg allocation (allocate_uars), sys_pages[0] as the CQ arm
//!   UAR, bfregn_to_uar_index.
//! - rdma-core providers/mlx5 (232c5b5): mlx5.h (bf table walk, dbrec
//!   indices, MLX5_NON_FP_BFREGS_PER_UAR=12, MLX5_BF_OFFSET=0x800),
//!   mlx5dv.h (CQE64 layout: imm@0x24, byte_cnt@0x2c, qpn@0x38,
//!   wqe_counter@0x3c, op_own@0x3f; opcode enum REQ=0/RESP_WR_IMM=1/
//!   RESP_SEND=2/3/4/REQ_ERR=13/RESP_ERR=14; MLX5_CQ_DOORBELL=0x20),
//!   qp.c + mlx5_post_send_body.h (WQE build + doorbell ring),
//!   cq.c (poll cqe + arm), kernel include/linux/mlx5/qp.h (ctrl/raddr/
//!   data segments; MLX5_SEND_WQE_BB=64).
//!
//! HARD ABI FACT (the spike's load-bearing discovery, kernel
//! uverbs_uapi.c uapi_create_write + core/device.c ib_dev->uverbs_cmd_mask):
//! the data-path write verbs (POST_SEND/POST_RECV/POLL_CQ/REQ_NOTIFY_CQ)
//! are DISABLED for every driver — the write ABI is the CONTROL plane only.
//! The data plane is userspace exactly like libibverbs: we allocate the WQ/
//! CQ buffers + db records (the kernel pins them via the UHW buf_addr/
//! db_addr at CREATE time), mmap the static UAR sys page for doorbells,
//! build WQEs, parse CQEs. ZERO syscalls per post/poll — strictly less
//! per-operation overhead than the UCX progress machinery.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::atomic::{fence, Ordering};

use crate::driver::RingError;

// ---------------------------------------------------------------------------
// Kernel write-ABI structs (oracle/ib_user_verbs.h).
// ---------------------------------------------------------------------------

const CMD_THRESHOLD: u32 = 50;

#[repr(C)]
#[derive(Clone, Copy)]
struct CmdHdr {
    command: u32,
    in_words: u16,
    out_words: u16,
}

// enum ib_uverbs_write_cmds (ib_user_verbs.h) — consecutively from 0. The
// write() dispatch is uapi_get_method(uapi, hdr.command) against exactly
// these values; any other number returns ENOSYS before validation runs.
const CMD_GET_CONTEXT: u32 = 0;
const CMD_QUERY_PORT: u32 = 2;
const CMD_ALLOC_PD: u32 = 3;
#[allow(dead_code)]
const CMD_DEALLOC_PD: u32 = 4;
const CMD_REG_MR: u32 = 9;
#[allow(dead_code)]
const CMD_DEREG_MR: u32 = 13;
const CMD_CREATE_COMP_CHANNEL: u32 = 17;
const CMD_CREATE_CQ: u32 = 18;
#[allow(dead_code)]
const CMD_DESTROY_CQ: u32 = 20;
const CMD_CREATE_QP: u32 = 24;
const CMD_MODIFY_QP: u32 = 26;
const CMD_DESTROY_QP: u32 = 27;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GetContextResp {
    async_fd: u32,
    num_comp_vectors: u32,
}

#[repr(C)]
#[derive(Default)]
struct QueryPort {
    response: u64,
    port_num: u8,
    reserved: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QueryPortResp {
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub gid_tbl_len: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub state: u8,
    pub max_mtu: u8,
    pub active_mtu: u8,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Default)]
struct RegMr {
    response: u64,
    start: u64,
    length: u64,
    hca_va: u64,
    pd_handle: u32,
    access_flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RegMrResp {
    mr_handle: u32,
    lkey: u32,
    rkey: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct QpDest {
    dgid: [u8; 16],
    flow_label: u32,
    dlid: u16,
    reserved: u16,
    sgid_index: u8,
    hop_limit: u8,
    traffic_class: u8,
    sl: u8,
    src_path_bits: u8,
    static_rate: u8,
    is_global: u8,
    port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ModifyQp {
    dest: QpDest,
    alt_dest: QpDest,
    qp_handle: u32,
    attr_mask: u32,
    qkey: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: u32,
    pkey_index: u16,
    alt_pkey_index: u16,
    qp_state: u8,
    cur_qp_state: u8,
    path_mtu: u8,
    path_mig_state: u8,
    en_sqd_async_notify: u8,
    max_rd_atomic: u8,
    max_dest_rd_atomic: u8,
    min_rnr_timer: u8,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    alt_port_num: u8,
    alt_timeout: u8,
    reserved: [u8; 2],
}

// attr-mask bits: kernel enum ib_qp_attr_mask (include/rdma/ib_verbs.h) —
// the write handler (uverbs_cmd.c modify_qp) reads cmd.base.attr_mask against
// EXACTLY these bits (mask & ~IB_QP_ATTR_STANDARD_BITS=GENMASK(20,0) →
// EOPNOTSUPP, the observed failure when a hallucinated enum sent PORT=1<<24).
// NOTE these are NOT the userspace IBV_QP_* bits past bit 13 (kernel has
// ALT_PATH at 14; MIN_RNR_TIMER at 15; SQ_PSN 16; MAX_DEST 17; DEST_QPN 20).
const QP_STATE: u32 = 1 << 0;
#[allow(dead_code)]
const QP_CUR_STATE: u32 = 1 << 1;
#[allow(dead_code)]
const QP_EN_SQD_ASYNC_NOTIFY: u32 = 1 << 2;
const QP_ACCESS_FLAGS: u32 = 1 << 3;
const QP_PKEY_INDEX: u32 = 1 << 4;
const QP_PORT: u32 = 1 << 5;
#[allow(dead_code)]
const QP_QKEY: u32 = 1 << 6;
const QP_AV: u32 = 1 << 7;
const QP_PATH_MTU: u32 = 1 << 8;
const QP_TIMEOUT: u32 = 1 << 9;
const QP_RETRY_CNT: u32 = 1 << 10;
const QP_RNR_RETRY: u32 = 1 << 11;
const QP_RQ_PSN: u32 = 1 << 12;
const QP_MAX_QP_RD_ATOMIC: u32 = 1 << 13;
#[allow(dead_code)]
const QP_ALT_PATH: u32 = 1 << 14;
const QP_MIN_RNR_TIMER: u32 = 1 << 15;
const QP_SQ_PSN: u32 = 1 << 16;
const QP_MAX_DEST_RD_ATOMIC: u32 = 1 << 17;
#[allow(dead_code)]
const QP_PATH_MIG_STATE: u32 = 1 << 18; // unused in our transitions
const QP_DEST_QPN: u32 = 1 << 20;

const QPS_INIT: u8 = 1;
const QPS_RTR: u8 = 2;
const QPS_RTS: u8 = 3;
const QPT_RC: u8 = 2;

pub const ACCESS_LOCAL_WRITE: u32 = 1 << 0;
pub const ACCESS_REMOTE_WRITE: u32 = 1 << 1;

/// one completion-channel event (struct ib_uverbs_comp_event_desc)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CompEventDesc {
    cq_handle: u64,
}

// ---------------------------------------------------------------------------
// mlx5 UHW structs (oracle/mlx5-abi.h).
// ---------------------------------------------------------------------------

// struct mlx5_ib_alloc_ucontext_req_v2 (oracle/mlx5-abi.h). The kernel picks
// its behavior from the UHW inlen: 8 bytes = v1 (every QP would share the
// non-blue-flame bfreg 0 — kernel alloc_bfreg's ver<2 fallback), >= 16 = v2
// (per-QP exclusive high-class bfregs via alloc_high_class_bfreg: the range
// [1 + med_count, max_bfregs) where med_count = aligned_total - LL - 1).
// min_req_v2 = offsetof(max_cqe_version) = 16; the full struct is 32 and the
// kernel copies min(inlen, 32).
//  - lib_caps MUST be MLX5_LIB_CAP_4K_UAR (and NOT DYN_UAR): the resp's
//    num_uars_per_page follows the DEVICE's uar_4k cap (16 on GB10 — 64K
//    host page, 4K UARs) regardless of the lib request, while the kernel's
//    bfreg layout follows the LIB flag — without 4K_UAR the two sides
//    disagree on bfregs_per_sys_page (12 vs 192) and every bfreg window
//    decodes to the wrong MMIO address. DYN_UAR would make uar_mmap EINVAL on
//    a read-only dynamic table.
//  - max_cqe_version MUST stay 0: our CQE parsing is the V0 64-byte layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct Mlx5AllocUcontextReq {
    total_num_bfregs: u32,
    num_low_latency_bfregs: u32,
    flags: u32,
    comp_mask: u32,
    max_cqe_version: u8,
    reserved0: u8,
    reserved1: u16,
    reserved2: u32,
    lib_caps: u64,
}

// the kernel writes the core get_context resp at the response pointer and
// the mlx5 alloc_ucontext UHW resp right after it (driver_udata.outbuf =
// response + sizeof(ib_uverbs_get_context_resp)) — ONE combined cell so no
// copy ever reads past the destination.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GetContextFullResp {
    core: GetContextResp,
    uhw: Mlx5AllocUcontextResp,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Mlx5AllocUcontextResp {
    pub qp_tab_size: u32,
    pub bf_reg_size: u32,
    pub tot_bfregs: u32,
    pub cache_line_size: u32,
    pub max_sq_desc_sz: u16,
    pub max_rq_desc_sz: u16,
    pub max_send_wqebb: u32,
    pub max_recv_wr: u32,
    pub max_srq_recv_wr: u32,
    pub num_ports: u16,
    pub flow_action_flags: u16,
    pub comp_mask: u32,
    pub response_length: u32,
    pub cqe_version: u8,
    pub cmds_supp_uhw: u8,
    pub eth_min_inline: u8,
    pub clock_info_versions: u8,
    pub hca_core_clock_offset: u64,
    pub log_uar_size: u32,
    pub num_uars_per_page: u32,
    pub num_dyn_bfregs: u32,
    pub dump_fill_mkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mlx5IbCreateCq {
    buf_addr: u64,
    db_addr: u64,
    cqe_size: u32,
    cqe_comp_en: u8,
    cqe_comp_res_format: u8,
    flags: u16,
    uar_page_index: u16,
    reserved0: u16,
    reserved1: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mlx5IbCreateCqResp {
    cqn: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mlx5IbCreateQp {
    buf_addr: u64,
    db_addr: u64,
    sq_wqe_count: u32,
    rq_wqe_count: u32,
    rq_wqe_shift: u32,
    flags: u32,
    uidx: u32,
    bfreg_index: u32,
    sq_buf_addr: u64,
    ece_options: u32,
    dci_streams_log_num_concurrent: u8,
    dci_streams_log_num_errored: u8,
    reserved: u16,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mlx5IbCreateQpResp {
    bfreg_index: u32,
}

// enum mlx5_lib_caps (mlx5-abi.h): 4K_UAR keeps the kernel's bfreg layout
// equal to the resp-reported uars-per-page (what rdma-core always sends,
// minus DYN_UAR).
const MLX5_LIB_CAP_4K_UAR: u64 = 1 << 0;

// enum mlx5_ib_mmap_cmd: static UAR sys-page mapping, offset bytes =
// ((cmd << 8 | idx) * sys_page_size) — kernel get_command decodes the cmd
// bits of vm_pgoff (MLX5_IB_MMAP_CMD_SHIFT=8), uar_mmap maps
// bfregi->sys_pages[idx]. Verified against the oracle's own mmaps:
// 0x7000000 = CLOCK_INFO||0 (read-only), 0x9000000 = the DYN_UAR entry ns.
const MMAP_WC_PAGE: u64 = 2;
const MMAP_NC_PAGE: u64 = 3;
const MMAP_REGULAR_PAGE: u64 = 0;
const MMAP_CMD_SHIFT: u64 = 8;

// ---------------------------------------------------------------------------
// WQE / CQE hardware layouts.
// ---------------------------------------------------------------------------

// kernel include/linux/mlx5/qp.h
const WQE_BB: usize = 64; // MLX5_SEND_WQE_BB
const OPCODE_RDMA_WRITE: u32 = 0x08; // providers/mlx5/mlx5dv.h enum: 0x08 is
// RDMA_WRITE; 0x0a is SEND — the bw stream was silently posting SENDs (the
// CQE class hung on RNR NAK + rnr_retry=7=infinite with the responder's one
// RWQE consumed).
const OPCODE_RDMA_WRITE_WITH_IMM: u32 = 0x09;
const CTRL_WQE_INDEX_SHIFT: u32 = 8;
const CTRL_QPN_SHIFT: u32 = 8;
const CTRL_CE_CQ_UPDATE: u8 = 8; // MLX5_WQE_CTRL_CE_CQ_UPDATE

// provider mlx5.h: db record layout (be32 x4 per page): QP RQ@0/SQ@2,
// CQ set_ci@0/arm@1.
const RCV_DBR: usize = 0;
const SND_DBR: usize = 2;
const CQ_SET_CI_DBR: usize = 0;
const CQ_ARM_DBR: usize = 1;

// provider mlx5dv.h + kernel include/linux/mlx5/cq.h.
const CQ_DOORBELL: usize = 0x20;
const CQ_DB_REQ_NOT: u32 = 0 << 24;
const CQ_DB_REQ_NOT_SOL: u32 = 1 << 24;

// struct mlx5_cqe64 field offsets (rdma-core providers/mlx5/mlx5dv.h).
const CQE_IMM: usize = 0x24;
const CQE_BYTE_CNT: usize = 0x2c;
const CQE_WQE_COUNTER: usize = 0x3c;
const CQE_OP_OWN: usize = 0x3f;
const CQE_OWNER_MASK: u8 = 1;
// kernel include/linux/mlx5/cq.h: MLX5_CQE_INVALID — the init opcode of a
// fresh CQE slot (init_cq_frag_buf).
const CQE_INVALID: u8 = 0xf;
// opcode enum (kernel include/linux/mlx5/mlx5_ifc.h:6079).
const CQE_REQ: u8 = 0;
const CQE_RESP_WR_IMM: u8 = 1;
const CQE_RESP_SEND: u8 = 2;
const CQE_RESP_SEND_IMM: u8 = 3;
const CQE_REQ_ERR: u8 = 13;
const CQE_RESP_ERR: u8 = 14;

// provider bf table geometry: MLX5_BFREGS_PER_UAR=4 gross slots per UAR
// (include/linux/mlx5/device.h enum + providers/mlx5/mlx5-abi.h), of which
// MLX5_NON_FP_BFREGS_PER_UAR=2 are real; the 4 x bf_reg_size slots fill the
// 2048-byte BF area at UAR+0x800 exactly (512 B x 4 on GB10). The kernel
// returns adjust_bfregn(raw) = raw/2*4 + raw%2 = the LIB gross numbering,
// and lays out its bfreg TABLE in NON- FP units (bfregs_per_sys_page =
// uars_per_page * 2).
const BFREGS_PER_UAR: usize = 4;
const NON_FP_BFREGS_PER_UAR: usize = 2;
const BF_OFFSET: usize = 0x800;
const UAR_BYTES: usize = 4096; // MLX5_ADAPTER_PAGE_SIZE

// ---------------------------------------------------------------------------
// Raw plumbing
// ---------------------------------------------------------------------------

extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        off: i64,
    ) -> *mut core::ffi::c_void;
}

/// mmio_flush_writes() — provider mmio.h: after every WC doorbell the
/// provider flushes the write-combining buffer OUT to the device. On
/// aarch64 that is a dsb oshST (OUTER-shareable — Rust's fence(SeqCst) is
/// only dmb ishSt, which the device may never observe); on x86, sfence.
/// THE INTERMITTENT PLAIN-WRITE RACE: 64 back-to-back doorbells toggle two
/// 256B-apart BF windows = two pending WC lines; without the flush the HCA
/// can consume doorbell N+1 before N (the provider's exact documented race,
/// their mmio_flush_writes comment) — the mis-ordered WQE stream reads as
/// req_remote_invalid_request + zero completions, and whether it bites is
/// a per-run race, which is why the same shape passed single-posted and
/// failed in bursts, and_FLAKED between identical runs.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn mmio_flush_writes() {
    unsafe { core::arch::asm!("dsb oshst") }
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn mmio_flush_writes() {
    unsafe { core::arch::asm!("sfence", options(nostack, preserves_flags)) }
}

/// mmio_wc_start() — order the doorbell record store before the MMIO WC
/// sequence (aarch64: dsb ishst; x86: a compiler-reordering-only compiler
/// fence which the SeqCst fences surrounding the doorbell already cover).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn mmio_wc_start() {
    unsafe { core::arch::asm!("dsb ishst") }
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn mmio_wc_start() {
    std::sync::atomic::fence(Ordering::Release);
}

const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2; // Linux PROT_* — 0x4 is PROT_EXEC! The prior
// 0x4 made every UAR mapping read+exec and the doorbell write SIGSEGV'd.
const PROT_EXEC: i32 = 0x4;
const MAP_SHARED: i32 = 0x1;
const MAP_FAILED: isize = -1;

extern "C" {
    #[link_name = "getpagesize"]
    fn getpagesize() -> i32;
}

pub fn page_size() -> usize {
    let v = unsafe { getpagesize() } as usize;
    if v == 0 { 4096 } else { v }
}


/// Page-aligned, zero-initialized heap block, freed on Drop. The kernel pins
/// these via umem at CREATE time (UHW buf_addr/db_addr).
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    align: usize,
}
// One wire at a time (the ring thread discipline; NixlWire's Send precedent).
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize, align: usize) -> AlignedBuf {
        let layout = std::alloc::Layout::from_size_align(len, align).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "uverbs: alloc {len} B failed");
        AlignedBuf { ptr, len, align }
    }
    fn addr(&self) -> u64 {
        self.ptr as u64
    }
    fn wr32be(&self, off: usize, v: u32) {
        unsafe { (self.ptr.add(off) as *mut u32).write_unaligned(v.to_be()) }
    }
    fn wr32(&self, off: usize, v: u32) {
        unsafe { (self.ptr.add(off) as *mut u32).write_unaligned(v) }
    }
    fn rd32(&self, off: usize) -> u32 {
        unsafe { (self.ptr.add(off) as *const u32).read_unaligned() }
    }
    fn rd32be(&self, off: usize) -> u32 {
        unsafe { (self.ptr.add(off) as *const u32).read_unaligned().swap_bytes() }
    }
    fn rd16be(&self, off: usize) -> u16 {
        unsafe { (self.ptr.add(off) as *const u16).read_unaligned().swap_bytes() }
    }
    fn rd8(&self, off: usize) -> u8 {
        unsafe { *self.ptr.add(off) }
    }
    fn memset(&self, off: usize, len: usize, v: u8) {
        unsafe { std::ptr::write_bytes(self.ptr.add(off), v, len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.len, self.align).unwrap();
        unsafe { std::alloc::dealloc(self.ptr, layout) }
    }
}

fn errno_of(e: &std::io::Error) -> i32 {
    e.raw_os_error().unwrap_or(-1)
}

// ---------------------------------------------------------------------------
// Context + control verbs
// ---------------------------------------------------------------------------

/// Serialize a struct into a command buffer without padding hazards.
fn bytes_of<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(*v) as *const u8, std::mem::size_of::<T>()) }
}

pub struct UvContext {
    pub fd: File,
    pub async_fd: File,
    #[allow(dead_code)]
    pub dev_name: String,
    pub num_comp_vectors: u32,
    pub uctx: Mlx5AllocUcontextResp,
    /// static UAR sys-page mappings (kernel allocate_uars preallocated one
    /// UAR per page family): doorbell space per page = [ CQ arm @ +0x20 (sys
    /// page 0, the kernel create_cq sys_pages[0] target) | bf windows @
    /// uar_j*4096 + 0x800 + k*bf_reg_size ].
    uar_pages: Vec<*mut u8>,
    sys_page_size: usize,
    bf_reg_size: usize,
    bfregs_per_sys_page: usize,
    pub pd: u32,
}

unsafe impl Send for UvContext {}

impl UvContext {
    /// open + GET_CONTEXT (static bfregs: no DYN_UAR lib_cap, so the kernel
    /// preallocates static UAR sys pages — allocate_uars) + map sys page 0 +
    /// ALLOC_PD. `dev_name` is the sysfs name (mlx5_N); the uverbs node is
    /// found by matching the sysfs `dev` major:minor against
    /// /dev/infiniband/uverbs* (libibverbs' device-list mechanism).
    pub fn open(dev_name: &str) -> Result<UvContext, RingError> {
        // udev's by-ibdev symlink names the uverbs node for this HCA
        // (/dev/infiniband/by-ibdev/mlx5_0 -> ../uverbsN).
        let byname = format!("/dev/infiniband/by-ibdev/uverbs-{dev_name}");
        let path = match std::fs::canonicalize(&byname) {
            Ok(p) => p.to_string_lossy().into_owned(),
            Err(_) => {
                fn linux_major(dev: u64) -> u32 {
                    (((dev >> 8) & 0xfff) | (((dev >> 32) & 0xffff_f000_u64))) as u32
                }
                fn linux_minor(dev: u64) -> u32 {
                    (((dev & 0xff) | ((dev >> 12) & 0xffff_f00_u64))) as u32
                }
                let sysfs = std::fs::read_to_string(format!(
                    "/sys/class/infiniband/{dev_name}/dev"
                ))
                .map_err(|e| RingError(format!("uverbs: sysfs dev {dev_name}: {e}")))?;
                let mut it = sysfs.trim().split(':');
                let major: u32 = it.next().unwrap_or("").parse().unwrap_or(u32::MAX);
                let minor: u32 = it.next().unwrap_or("").parse().unwrap_or(u32::MAX);
                let mut found = None;
                for i in 0..64 {
                    let p = format!("/dev/infiniband/uverbs{i}");
                    if let Ok(st) = std::fs::metadata(&p) {
                        use std::os::unix::fs::MetadataExt;
                        let rdev = st.rdev();
                        if linux_major(rdev) == major && linux_minor(rdev) == minor {
                            found = Some(p);
                            break;
                        }
                    }
                }
                found.ok_or_else(|| {
                    RingError(format!(
                        "uverbs: no uverbs node for {dev_name} (sysfs dev {sysfs:?})"
                    ))
                })?
            }
        };
        let fd = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| RingError(format!("uverbs: open {path}: {e}")))?;

        let sp = page_size();
        // 64 bfregs → the kernel aligns to bfregs_per_sys_page (uars/page * 2
        // = 32 with the 4K_UAR lib cap on GB10) = 64 exactly = 2 sys pages:
        // bfreg 0 (non-BF) + 1 med (locked) + 62 high-class (exclusive, the
        // range [2,64) — alloc_high_class_bfreg). The kernel rejects
        // num_low_latency > total - 1 (checked against the raw 64).
        let req = Mlx5AllocUcontextReq {
            total_num_bfregs: 64,
            num_low_latency_bfregs: 62,
            flags: 0,
            comp_mask: 0,
            max_cqe_version: 0,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            lib_caps: MLX5_LIB_CAP_4K_UAR,
        };
        // write() word protocol (uverbs_main.c verify_hdr + ib_uverbs_write):
        // in_words*4 must equal the FULL write length INCLUDING the 8-byte
        // hdr (else EINVAL — the first bring-up bug), and the body is
        // [core req | UHW in]. driver inlen = in_len - req_size = 32 (v2).
        let resp_cell: std::cell::Cell<GetContextFullResp> = std::cell::Cell::default();
        let mut body = vec![0u8; 8 + 32];
        body[..8].copy_from_slice(&(resp_cell.as_ptr() as u64).to_ne_bytes());
        body[8..].copy_from_slice(bytes_of(&req));
        let out_words =
            (std::mem::size_of::<GetContextResp>() + std::mem::size_of::<Mlx5AllocUcontextResp>())
                as u16
                / 4; // core 8 + UHW 72
        Self::cmd(&fd, CMD_GET_CONTEXT, out_words, &body)?;
        let full = resp_cell.get();
        let get_resp = full.core;
        let uctx = full.uhw;
        if get_resp.num_comp_vectors == 0 {
            return Err(RingError(
                "uverbs: kernel rejected GET_CONTEXT (write ABI disabled?)".into(),
            ));
        }
        let async_fd = unsafe {
            File::from(std::os::fd::OwnedFd::from_raw_fd(get_resp.async_fd as i32))
        };

        let uars_per_page = if uctx.num_uars_per_page > 0 { uctx.num_uars_per_page as usize } else { sp / UAR_BYTES };
        // kernel set_ucontext_resp: bf_reg_size = 1 << log_bf_reg_size —
        // already a BYTE size (512 on GB10), NOT a shift. Fallback 512 if
        // the kernel left it 0 (no WC support).
        let bf_reg_size = if uctx.bf_reg_size > 0 { uctx.bf_reg_size as usize } else { 512 };
        let bfregs_per_sys_page = uars_per_page * NON_FP_BFREGS_PER_UAR;
        let aligned_total = 64usize.div_ceil(bfregs_per_sys_page) * bfregs_per_sys_page;
        let num_static_pages = aligned_total / bfregs_per_sys_page;

        // Map every static UAR sys page: the fixed-offset scheme is
        // mmap(fd, ((cmd << 8 | idx) * sys_page)) — kernel get_command
        // decodes vm_pgoff's cmd bits, uar_mmap walks
        // bfregi->sys_pages[get_index] (a kernel-preallocated UAR per
        // allocate_uars). WC first (rejected with EPERM without
        // mlx5_wc_support_get), then REGULAR, then NC — the provider order.
        let mut uar_pages: Vec<*mut u8> = Vec::with_capacity(num_static_pages);
        'pages: for idx in 0..num_static_pages {
            for cmd in [MMAP_WC_PAGE, MMAP_REGULAR_PAGE, MMAP_NC_PAGE] {
                let offset = (((cmd << MMAP_CMD_SHIFT) | idx as u64) * sp as u64) as i64;
                let p = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        sp,
                        PROT_WRITE, // provider parity: mlx5_mmap maps UARs W-only
                        MAP_SHARED,
                        fd.as_raw_fd(),
                        offset,
                    )
                };
                if p as isize != MAP_FAILED {
                    uar_pages.push(p as *mut u8);
                    continue 'pages;
                }
            }
            return Err(RingError(format!(
                "uverbs: UAR sys page {idx} mmap failed"
            )));
        }

        let mut me = UvContext {
            fd,
            async_fd,
            dev_name: dev_name.to_string(),
            num_comp_vectors: get_resp.num_comp_vectors,
            uctx,
            uar_pages,
            sys_page_size: sp,
            bf_reg_size,
            bfregs_per_sys_page,
            pd: 0,
        };

        let resp_cell: std::cell::Cell<AllocPdRespHolder> = std::cell::Cell::default();
        let mut buf = vec![0u8; 8];
        buf[..8].copy_from_slice(&(resp_cell.as_ptr() as u64).to_ne_bytes());
        // out = [core pd_handle (4) | mlx5 pdn UHW (4)] = 2 words.
        Self::cmd(&me.fd, CMD_ALLOC_PD, 2, &buf)?;
        me.pd = resp_cell.get().pd_handle;
        Ok(me)
    }

    /// The write-ABI driver: one write() per verb. in_words counts the FULL
    /// buffer including this 8-byte hdr (verify_hdr: in_words*4 == write
    /// length, else EINVAL) — derived from the body, never passed by hand.
    fn cmd(fd: &File, command: u32, out_words: u16, body: &[u8]) -> Result<(), RingError> {
        if command >= CMD_THRESHOLD {
            return Err(RingError(format!("uverbs: bad command {command}")));
        }
        let hdr = CmdHdr { command, in_words: (8 + body.len() as u16) / 4, out_words };
        let mut full = Vec::with_capacity(8 + body.len());
        full.extend_from_slice(bytes_of(&hdr));
        full.extend_from_slice(body);
        let mut f: &File = fd;
        f.write(&full)
            .map_err(|e| RingError(format!("uverbs: write cmd {command}: {}", errno_of(&e))))?;
        Ok(())
    }

    pub fn query_port(&self, port: u8) -> Result<QueryPortResp, RingError> {
        let resp_cell: std::cell::Cell<QueryPortResp> = std::cell::Cell::default();
        let req = QueryPort {
            response: resp_cell.as_ptr() as u64,
            port_num: port,
            reserved: [0; 7],
        };
        let mut body = vec![0u8; 16];
        body.copy_from_slice(bytes_of(&req));
        Self::cmd(
            &self.fd,
            CMD_QUERY_PORT,
            std::mem::size_of::<QueryPortResp>() as u16 / 4,
            &body,
        )?;
        Ok(resp_cell.get())
    }

    /// RoCE v2 GID pick via sysfs — byte-identical logic to the oracle
    /// (RoCE v2 type check, IPv4-mapped preference).
    pub fn pick_gid(&self, port: u8, gid_tbl_len: u32) -> Result<(usize, [u8; 16]), RingError> {
        let mut first_roce2: Option<(usize, [u8; 16])> = None;
        let mut v4: Option<(usize, [u8; 16])> = None;
        for i in 0..gid_tbl_len {
            let tpath = format!(
                "/sys/class/infiniband/{}/ports/{}/gid_attrs/types/{}",
                self.dev_name, port, i
            );
            let ty = std::fs::read_to_string(&tpath).unwrap_or_default();
            if !ty.contains("RoCE v2") {
                continue;
            }
            let s = match std::fs::read_to_string(format!(
                "/sys/class/infiniband/{}/ports/{}/gids/{}",
                self.dev_name, port, i
            )) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let mut gid = [0u8; 16];
            let mut nib = 0usize;
            for ch in s.trim().chars() {
                if let Some(d) = ch.to_digit(16) {
                    if nib < 32 {
                        gid[nib / 2] |= (d as u8) << (4 * (1 - nib % 2));
                        nib += 1;
                    }
                }
            }
            if nib != 32 {
                continue;
            }
            if first_roce2.is_none() {
                first_roce2 = Some((i as usize, gid));
            }
            if v4.is_none() && gid[..10] == [0u8; 10] && gid[10] == 0xff && gid[11] == 0xff {
                v4 = Some((i as usize, gid));
            }
        }
        v4.or(first_roce2)
            .ok_or_else(|| RingError("uverbs: no RoCE v2 gid".into()))
    }

    pub fn reg_mr(&self, ptr: *mut u8, len: usize, access: u32) -> Result<(u32, u32, u32), RingError> {
        let cell: std::cell::Cell<RegMrResp> = std::cell::Cell::default();
        let req = RegMr {
            response: cell.as_ptr() as u64,
            start: ptr as u64,
            length: len as u64,
            hca_va: ptr as u64,
            pd_handle: self.pd,
            access_flags: access,
        };
        let body = bytes_of(&req).to_vec();
        Self::cmd(&self.fd, CMD_REG_MR, 3, &body)?;
        let r = cell.get();
        Ok((r.mr_handle, r.lkey, r.rkey))
    }

    pub fn create_comp_channel(&self) -> Result<File, RingError> {
        let cell: std::cell::Cell<CreateCompChannelRespHolder> = std::cell::Cell::default();
        let mut body = vec![0u8; 8];
        body[..8].copy_from_slice(&(cell.as_ptr() as u64).to_ne_bytes());
        Self::cmd(&self.fd, CMD_CREATE_COMP_CHANNEL, 1, &body)?;
        let f = unsafe { File::from(std::os::fd::OwnedFd::from_raw_fd(cell.get().fd as i32)) };
        Ok(f)
    }

    pub fn create_cq(
        &self,
        cqe_count: u32,
        comp_channel_fd: Option<i32>,
        comp_vector: u32,
    ) -> Result<UvCq, RingError> {
        let n = cqe_count.max(16).next_power_of_two();
        // CQ SIZING (the ninth ABI bug, found by the A2 stall dump):
        // kernel mlx5 create_cq computes ncqe = pow2(entries + 1) and reports
        // ibcq.cqe = ncqe - 1 — we OBSERVED kernel_cqe=511 for a request of
        // 256. Our buffer + poll wrap were sized `n`, so HW wrote every CQE
        // past index n-1 BEYOND our allocation: the responder's imm CQEs
        // 64..127 were invisible (the stream RNR-stalled) and the
        // out-of-bounds CQE writes corrupted the heap (glibc malloc assert).
        // Fix: request n-1 entries so ncqe = pow2(n) = EXACTLY n, and assert
        // the kernel's returned cqe — a mis-sized CQ now fails loudly.
        let buf = AlignedBuf::new(n as usize * 64, 4096);
        // USERSPACE must init every CQE slot: op_own = MLX5_CQE_INVALID << 4
        // (providers/mlx5/cq.c mlx5_alloc_cq_buf — the kernel only inits
        // KERNEL-side CQs). Zeroed slots read as opcode-0 CQEs.
        for i in 0..n as usize {
            unsafe { *buf.ptr.add(i * 64 + CQE_OP_OWN) = CQE_INVALID << 4 };
        }
        let dbrec = AlignedBuf::new(4096, 4096);
        // combined cell [core resp | mlx5 UHW resp] — the kernel writes the
        // core resp at the response pointer, the UHW resp right after.
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct CqFullResp {
            core: CreateCqCoreResp,
            uhw: Mlx5IbCreateCqResp,
        }
        let resp_cell: std::cell::Cell<CqFullResp> = std::cell::Cell::default();
        #[repr(C)]
        #[derive(Default)]
        struct Core {
            response: u64,
            user_handle: u64,
            cqe: u32,
            comp_vector: u32,
            comp_channel: i32,
            reserved: u32,
        }
        let core = Core {
            response: resp_cell.as_ptr() as u64,
            user_handle: 0,
            cqe: n - 1,
            comp_vector,
            comp_channel: comp_channel_fd.unwrap_or(-1),
            reserved: 0,
        };
        let uhw = Mlx5IbCreateCq {
            buf_addr: buf.addr(),
            db_addr: dbrec.addr(),
            cqe_size: 64,
            ..Default::default()
        };
        let mut body = vec![0u8; 32 + 32];
        body[..32].copy_from_slice(bytes_of(&core));
        body[32..].copy_from_slice(bytes_of(&uhw));
        Self::cmd(
            &self.fd,
            CMD_CREATE_CQ,
            (std::mem::size_of::<CreateCqCoreResp>() + std::mem::size_of::<Mlx5IbCreateCqResp>()) as u16 / 4,
            &body,
        )?;
        let resp = resp_cell.get();
        if resp.core.cqe + 1 != n {
            return Err(RingError(format!(
                "uverbs: CQ sizing mismatch: requested {} -> kernel cqe {} (expected {}); \
                 the HW wrap is the kernel's pow2(entries+1) — refusing to mis-size the \
                 buffer/decode",
                n - 1,
                resp.core.cqe,
                n - 1
            )));
        }
        Ok(UvCq {
            handle: resp.core.cq_handle,
            cqn: resp.uhw.cqn,
            cqe_count: n,
            kernel_cqe: resp.core.cqe,
            cons_index: 0,
            arm_sn: 0,
            buf,
            dbrec,
            uar_arm_ptr: unsafe { self.uar_pages[0].add(CQ_DOORBELL) },
            pending_send_tags: Default::default(),
            recv_imm: None,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AllocPdRespHolder {
    pd_handle: u32,
    /// struct mlx5_ib_alloc_pd_resp — mlx5_ib_alloc_pd writes the pdn
    /// UNCONDITIONALLY via ib_copy_to_udata (which copies len bytes, no
    /// outlen clamping) → the UHW out area is MANDATORY for every mlx5
    /// alloc_pd, else EFAULT.
    pdn: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CreateCompChannelRespHolder {
    fd: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CreateCqCoreResp {
    cq_handle: u32,
    cqe: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CreateQpCoreResp {
    qp_handle: u32,
    qpn: u32,
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
    reserved: u32,
}

// ---------------------------------------------------------------------------
// CQ: userspace poll + arm (providers/mlx5/cq.c, kernel mlx5/cq.h)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum UvWc {
    /// my send completed (the WQE's tag)
    Send(u64),
    /// a peer's WRITE_WITH_IMM landed; imm = the wire tag (host order)
    RecvRdmaImm(u32),
    /// syndrome
    Err(u8, u32),
}

pub struct UvCq {
    pub handle: u32,
    cqn: u32,
    cqe_count: u32,
    /// the kernel's ACTUAL cqe count from the create resp (mlx5 computes its
    /// own pow2 sizing — driver rounds up; if this disagrees with our
    /// cqe_count the HW wrap/log2 mismatches our decode).
    pub kernel_cqe: u32,
    cons_index: u32,
    arm_sn: u32,
    buf: AlignedBuf,
    dbrec: AlignedBuf,
    /// sys page 0 + MLX5_CQ_DOORBELL (the kernel wires this CQ to
    /// bfregi->sys_pages[0], exactly our mapped page).
    uar_arm_ptr: *mut u8,
    /// completed-but-not-yet-returned send tags (CQE REQ carries num_wqe;
    /// we correlate by wqe_counter)
    pending_send_tags: std::collections::HashMap<u16, u64>,
    recv_imm: Option<u32>,
}

unsafe impl Send for UvCq {}

impl UvCq {
    pub fn cqn(&self) -> u32 {
        self.cqn
    }


    /// Register the SQ wqe_counter -> tag mapping when posting (the CQE REQ
    /// reports the WQE index; REQ_OK CQEs do not echo the imm).
    pub fn note_send_tag(&mut self, wqe_counter: u16, tag: u64) {
        self.pending_send_tags.insert(wqe_counter, tag);
    }

    /// Poll one CQE (provider mlx5 get_sw_cqe: present iff
    /// `(op_own & 1) == (cons_index >> log2) & 1` AND opcode != INVALID=0xf
    /// — the empty check is `owner ^ phase` INVERTED from what you'd guess:
    /// the kernel's init_cq_frag_buf writes opcode 0xf with owner 0, and HW
    /// completions carry owner == the CURRENT phase). Returns None when empty.
    pub fn poll(&mut self) -> Result<Option<UvWc>, RingError> {
        let slot = (self.cons_index & (self.cqe_count - 1)) as usize * 64;
        let op_own = self.buf.rd8(slot + CQE_OP_OWN);
        let log2 = self.cqe_count.trailing_zeros();
        let phase = ((self.cons_index >> log2) as u8) & 1;
        let opcode = op_own >> 4;
        if (op_own & CQE_OWNER_MASK) != phase || opcode == CQE_INVALID {
            return Ok(None);
        }
        // error CQE layout: struct mlx5_err_cqe — vendor_err_synd@0x32,
        // syndrome@0x33, s_wqe_opcode_qpn@0x34 (mlx5dv.h)
        let syndrome = self.buf.rd8(slot + 0x33) as u32
            | (self.buf.rd8(slot + 0x32) as u32) << 8
            | (self.buf.rd32be(slot + 0x34) as u32) << 16;
        let imm = self.buf.rd32be(slot + CQE_IMM);
        let wc = match opcode {
            CQE_RESP_WR_IMM => {
                self.recv_imm = Some(imm);
                UvWc::RecvRdmaImm(imm)
            }
            CQE_REQ => {
                let wctr = self.buf.rd16be(slot + CQE_WQE_COUNTER);
                let tag = match self.pending_send_tags.remove(&wctr) {
                    Some(t) => t,
                    None => {
                        let mut hex = String::new();
                        for i in 0..64 {
                            hex.push_str(&format!("{:02x}", self.buf.rd8(slot + i)));
                        }
                        return Err(RingError(format!(
                            "uverbs: CQE REQ for unknown wqe_counter {wctr} (cqe {hex})"
                        )));
                    }
                };
                UvWc::Send(tag)
            }
            CQE_RESP_SEND | CQE_RESP_SEND_IMM => UvWc::RecvRdmaImm(imm),
            CQE_REQ_ERR | CQE_RESP_ERR => UvWc::Err(opcode, syndrome),
            other => {
                return Err(RingError(format!(
                    "uverbs: unexpected CQE opcode {other} (op_own {op_own:#x})"
                )))
            }
        };
        // Consume + publish the consumer index (mlx5_cq_set_ci dbrec).
        self.cons_index += 1;
        self.dbrec.wr32be(CQ_SET_CI_DBR * 4, self.cons_index & 0xffffff);
        Ok(Some(wc))
    }

    /// Debug: the raw CQ state — the slots AROUND cons_index (where the poll
    /// is actually looking) plus the head of the buffer.
    pub fn debug_slots(&self, n: usize) -> String {
        let log2 = self.cqe_count.trailing_zeros();
        let cur = (self.cons_index & (self.cqe_count - 1)) as usize;
        let mut s = format!(
            "cq cons_index={} cqe_count={} kernel_cqe={} phase[cons]={} dbr_ci={:#x} arm_sn={}\n",
            self.cons_index,
            self.cqe_count,
            self.kernel_cqe,
            (self.cons_index >> log2) & 1,
            self.dbrec.rd32be(CQ_SET_CI_DBR * 4),
            self.arm_sn
        );
        let probe = |s: &mut String, i: usize| {
            let slot = i * 64;
            let op_own = self.buf.rd8(slot + CQE_OP_OWN);
            let phase_would_match = (op_own & 1) as u32 == (((i as u32) >> log2) & 1);
            s.push_str(&format!(
                "  slot {:3} (abs {}): op_own={:#04x} opcode={:#x} own={} phase_here={}_MATCH qpn={:#x} wctr={:#x} byte_cnt={:#x} imm={:#x} err[32..36]={:02x?} hdr={:02x?}\n",
                i,
                (self.cons_index & !(self.cqe_count - 1)) as usize + i,
                op_own,
                op_own >> 4,
                op_own & 1,
                if phase_would_match { "PHASE" } else { "NO" },
                self.buf.rd32be(slot + 0x38),
                self.buf.rd16be(slot + CQE_WQE_COUNTER),
                self.buf.rd32be(slot + CQE_BYTE_CNT),
                self.buf.rd32be(slot + CQE_IMM),
                (0x30..0x38)
                    .map(|j| self.buf.rd8(slot + j))
                    .collect::<Vec<u8>>(),
                (0..8)
                    .map(|j| self.buf.rd8(slot + j))
                    .collect::<Vec<u8>>()
            ));
        };
        for i in 0..n.min(self.cqe_count as usize) {
            probe(&mut s, i);
        }
        for k in 0..4usize.min(cur) {
            probe(&mut s, cur - 1 - k);
        }
        for k in 0..4 {
            if cur + k < self.cqe_count as usize {
                probe(&mut s, cur + k);
            }
        }
        s
    }

    /// Arm for comp-channel events (mlx5_arm_cq): dbrec[ARM], barrier,
    /// 8-byte doorbell at UAR + MLX5_CQ_DOORBELL.
    pub fn arm(&mut self, solicited_only: bool) {
        let sn = self.arm_sn & 3;
        self.arm_sn += 1;
        let ci = self.cons_index & 0xffffff;
        let cmd = if solicited_only { CQ_DB_REQ_NOT_SOL } else { CQ_DB_REQ_NOT };
        let db0 = sn << 28 | cmd | ci;
        self.dbrec.wr32be(CQ_ARM_DBR * 4, db0);
        fence(Ordering::SeqCst);
        unsafe {
            (self.uar_arm_ptr as *mut u32).write_unaligned(db0.to_be());
            (self.uar_arm_ptr.add(4) as *mut u32).write_unaligned(self.cqn.to_be());
        }
        fence(Ordering::SeqCst);
    }

    /// Read one comp-channel event (blocking). Returns the cq_handle.
    pub fn wait_event(comp_channel: &File) -> Result<u32, RingError> {
        let cell: std::cell::Cell<CompEventDesc> = std::cell::Cell::default();
        let buf = unsafe {
            std::slice::from_raw_parts_mut(cell.as_ptr() as *mut u8, 8)
        };
        let mut f: &File = comp_channel;
        f.read_exact(buf)
            .map_err(|e| RingError(format!("uverbs: comp event: {}", errno_of(&e))))?;
        Ok(cell.get().cq_handle as u32)
    }
}

// ---------------------------------------------------------------------------
// QP: userspace WQE build + doorbell ring
// ---------------------------------------------------------------------------

pub struct UvQp {
    pub handle: u32,
    pub qpn: u32,
    /// [RQ: rq_cnt << rq_shift][SQ: sq_cnt * 64]
    wq: AlignedBuf,
    dbrec: AlignedBuf,
    sq_cnt: u32,
    rq_cnt: u32,
    sq_offset: usize,
    cur_post: u32,
    sq_head: u32,
    rq_head: u32,
    /// bf window base inside sys page 0: uar_j*4096 + 0x800 + k*bf_reg_size
    bf_reg: *mut u8,
    bf_buf_size: usize,
    bf_offset: usize,
    uar_uuarn: u32,
}

unsafe impl Send for UvQp {}

impl UvQp {
    pub fn create(
        ctx: &UvContext,
        cq: &UvCq,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<UvQp, RingError> {
        let sq_cnt = max_send_wr.max(4).next_power_of_two();
        let rq_cnt = if max_recv_wr > 0 {
            max_recv_wr.max(4).next_power_of_two()
        } else {
            0
        };
        let rq_shift = 5usize; // RWQE = 2 x 16B dseg slots
        let rq_bytes = rq_cnt as usize * (1 << rq_shift);
        let sq_bytes = sq_cnt as usize * WQE_BB;
        let wq = AlignedBuf::new(rq_bytes + sq_bytes, 4096);
        let dbrec = AlignedBuf::new(4096, 4096);

        #[repr(C)]
        #[derive(Default)]
        struct Core {
            response: u64,
            user_handle: u64,
            pd_handle: u32,
            send_cq_handle: u32,
            recv_cq_handle: u32,
            srq_handle: u32,
            max_send_wr: u32,
            max_recv_wr: u32,
            max_send_sge: u32,
            max_recv_sge: u32,
            max_inline_data: u32,
            sq_sig_all: u8,
            qp_type: u8,
            is_srq: u8,
            reserved: u8,
        }
        // combined cell [core resp | mlx5 UHW resp {bfreg_index}] — the UHW
        // resp lands at response + sizeof(core resp).
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct QpFullResp {
            core: CreateQpCoreResp,
            uhw: Mlx5IbCreateQpResp,
        }
        let uhw_cell: std::cell::Cell<QpFullResp> = std::cell::Cell::default();
        let core = Core {
            response: uhw_cell.as_ptr() as u64,
            user_handle: 0,
            pd_handle: ctx.pd,
            send_cq_handle: cq.handle,
            recv_cq_handle: cq.handle,
            srq_handle: 0,
            max_send_wr: sq_cnt,
            max_recv_wr: rq_cnt,
            max_send_sge: 4,
            max_recv_sge: 1,
            max_inline_data: 0,
            sq_sig_all: 0,
            qp_type: QPT_RC,
            is_srq: 0,
            reserved: 0,
        };
        let uhw = Mlx5IbCreateQp {
            buf_addr: wq.addr(),
            db_addr: dbrec.addr(),
            sq_wqe_count: sq_cnt,
            rq_wqe_count: rq_cnt,
            // has_rq == false ⇒ kernel zeroes qp->rq.wqe_shift and
            // cross-checks ucmd->rq_wqe_shift — a claimed 5 is EINVAL.
            rq_wqe_shift: if rq_cnt > 0 { rq_shift as u32 } else { 0 },
            flags: 0, // kernel allocates a bfreg, returns bfreg_index
            // get_qp_user_index: with cqe_version==0 the uidx MUST be
            // MLX5_IB_DEFAULT_UIDX — anything else (incl. 0) is EINVAL.
            uidx: 0x00ff_ffff,
            bfreg_index: 0,
            sq_buf_addr: 0,
            ece_options: 0,
            dci_streams_log_num_concurrent: 0,
            dci_streams_log_num_errored: 0,
            reserved: 0,
        };
        let mut body = vec![0u8; 56 + 56];
        body[..56].copy_from_slice(bytes_of(&core));
        body[56..].copy_from_slice(bytes_of(&uhw));
        UvContext::cmd(
            &ctx.fd,
            CMD_CREATE_QP,
            (std::mem::size_of::<CreateQpCoreResp>() + 4) as u16 / 4,
            &body,
        )?;
        let core = uhw_cell.get().core;
        let bfi = uhw_cell.get().uhw.bfreg_index as usize;
        // The kernel returns adjust_bfregn(raw) = raw/2*4 + raw%2 — the LIB
        // gross numbering. Undo exactly as the provider walks bfs[]: with
        // BFREGS_PER_UAR=4 gross slots per (4K) UAR row,
        // uar_row = bfi/4, page = uar_row/uars_per_page, j = %uars_per_page,
        // k = bfi%4; window = page + j*4K + MLX5_BF_OFFSET + k*bf_reg_size
        // (k in {0,1} for real bfregs — adjust keeps bfi%4 < 2 for non-FP
        // regs; the pair of FP slots is only gross padding).
        let uars_per_page = ctx.bfregs_per_sys_page / NON_FP_BFREGS_PER_UAR;
        let uar_row = bfi / BFREGS_PER_UAR;
        if uar_row / uars_per_page >= ctx.uar_pages.len() {
            return Err(RingError(format!(
                "uverbs: bfreg {bfi} beyond the static table ({} pages, {}/page)",
                ctx.uar_pages.len(),
                uars_per_page
            )));
        }
        let j = uar_row % uars_per_page;
        let k = bfi % BFREGS_PER_UAR;
        let page = ctx.uar_pages[uar_row / uars_per_page];
        let bf_reg = unsafe { page.add(j * UAR_BYTES + BF_OFFSET + k * ctx.bf_reg_size) };
        let _ = ctx.sys_page_size;

        Ok(UvQp {
            handle: core.qp_handle,
            qpn: core.qpn,
            wq,
            dbrec,
            sq_cnt,
            rq_cnt,
            sq_offset: rq_bytes,
            cur_post: 0,
            sq_head: 0,
            rq_head: 0,
            bf_reg,
            bf_buf_size: ctx.bf_reg_size / 2,
            bf_offset: 0,
            uar_uuarn: bfi as u32,
        })
    }

    fn modify(ctx: &UvContext, mq: &ModifyQp) -> Result<(), RingError> {
        let mut full = vec![0u8; 8 + std::mem::size_of::<ModifyQp>()];
        full[8..].copy_from_slice(bytes_of(mq));
        let hdr = CmdHdr {
            command: CMD_MODIFY_QP,
            in_words: full.len() as u16 / 4,
            out_words: 0,
        };
        full[..8].copy_from_slice(bytes_of(&hdr));
        let mut f: &File = &ctx.fd;
        f.write(&full)
            .map_err(|e| RingError(format!("uverbs: modify_qp: {}", errno_of(&e))))?;
        Ok(())
    }

    pub fn to_init(&mut self, ctx: &UvContext, port: u8) -> Result<(), RingError> {
        let mut mq = ModifyQp::default();
        mq.qp_handle = self.handle;
        mq.attr_mask = QP_STATE | QP_PKEY_INDEX | QP_PORT | QP_ACCESS_FLAGS;
        mq.qp_state = QPS_INIT;
        mq.cur_qp_state = 0;
        mq.pkey_index = 0;
        mq.port_num = port;
        mq.qp_access_flags = ACCESS_REMOTE_WRITE; // oracle value
        Self::modify(ctx, &mq)
    }

    pub fn to_rtr(
        &mut self,
        ctx: &UvContext,
        dest_qpn: u32,
        dgid: [u8; 16],
        sgid_index: u8,
        path_mtu: u8,
        port: u8,
    ) -> Result<(), RingError> {
        let mut mq = ModifyQp::default();
        mq.qp_handle = self.handle;
        mq.attr_mask = QP_STATE | QP_AV | QP_PATH_MTU | QP_DEST_QPN | QP_RQ_PSN
            | QP_MAX_DEST_RD_ATOMIC | QP_MIN_RNR_TIMER;
        mq.qp_state = QPS_RTR;
        mq.path_mtu = path_mtu;
        mq.dest_qp_num = dest_qpn;
        mq.rq_psn = 0;
        mq.max_dest_rd_atomic = 16;
        mq.min_rnr_timer = 12; // oracle value
        mq.dest.dgid = dgid;
        mq.dest.sgid_index = sgid_index;
        mq.dest.hop_limit = 255;
        mq.dest.is_global = 1;
        mq.dest.port_num = port;
        Self::modify(ctx, &mq)
    }

    pub fn to_rts(&mut self, ctx: &UvContext) -> Result<(), RingError> {
        let mut mq = ModifyQp::default();
        mq.qp_handle = self.handle;
        mq.attr_mask = QP_STATE | QP_SQ_PSN | QP_TIMEOUT | QP_RETRY_CNT | QP_RNR_RETRY
            | QP_MAX_QP_RD_ATOMIC;
        mq.qp_state = QPS_RTS;
        mq.sq_psn = 0;
        mq.timeout = 14; // oracle values
        mq.retry_cnt = 7;
        mq.rnr_retry = 7;
        mq.max_rd_atomic = 16;
        Self::modify(ctx, &mq)
    }

    /// Post one signaled RDMA_WRITE(_WITH_IMM), 1 SGE — the providers/mlx5
    /// RC layout: [ctrl 16][raddr 16][dseg 16], NO eseg (the RC branch of
    /// _mlx5_post_send sets raddr straight after ctrl). ds = 3 sixteen-byte
    /// units; the WQE pads to one 64B WQEBB. A phantom eseg put the raddr
    /// at +32: HW read rkey 0 → responder NAK → infinite retries → the
    /// silent empty-CQ hang.
    pub fn post_write(
        &mut self,
        cq: &mut UvCq,
        imm: Option<u32>,
        local_addr: u64,
        lkey: u32,
        len: u32,
        remote_addr: u64,
        rkey: u32,
        tag: u64,
    ) -> Result<(), RingError> {
        let idx = (self.sq_head & (self.sq_cnt - 1)) as usize * WQE_BB;
        let wqe = self.sq_offset + idx;
        let opcode = if imm.is_some() {
            OPCODE_RDMA_WRITE_WITH_IMM
        } else {
            OPCODE_RDMA_WRITE
        };
        let op = opcode | ((self.cur_post & 0xffff) << CTRL_WQE_INDEX_SHIFT);
        let ds = 3u32; // ctrl + raddr + one dseg, in 16-byte units
        // ctrl layout (kernel include/linux/mlx5/qp.h struct mlx5_wqe_ctrl_seg):
        // opmod_idx_opcode@0, qpn_ds@4, signature@8, rsvd@9..11, fm_ce_se@11,
        // imm@12..16.
        self.wq.wr32be(wqe, op);
        self.wq.wr32be(wqe + 4, ds | (self.qpn << CTRL_QPN_SHIFT));
        unsafe { *self.wq.ptr.add(wqe + 8) = 0 } // signature
        unsafe { *self.wq.ptr.add(wqe + 11) = CTRL_CE_CQ_UPDATE }
        if let Some(imm) = imm {
            self.wq.wr32be(wqe + 12, imm);
        }
        // raddr segment at +16
        unsafe {
            (self.wq.ptr.add(wqe + 16) as *mut u64).write_unaligned(remote_addr.to_be());
        }
        self.wq.wr32be(wqe + 16 + 8, rkey);
        // data segment at +32
        self.wq.wr32be(wqe + 32, len);
        self.wq.wr32be(wqe + 32 + 4, lkey);
        unsafe {
            (self.wq.ptr.add(wqe + 32 + 8) as *mut u64).write_unaligned(local_addr.to_be());
        }

        let wqe_counter = (self.cur_post & 0xffff) as u16;
        self.sq_head += 1;
        self.cur_post += 1;
        cq.note_send_tag(wqe_counter, tag);

        // mlx5_post_send_db: db record first, barrier, then the MMIO ring.
        self.dbrec.wr32be(SND_DBR * 4, self.cur_post & 0xffff);
        mmio_wc_start();
        // The provider's PRIMARY path (post_send_db): for a fitting WQE copy
        // the ENTIRE WQE into the BF window (mlx5_bf_copy, align(size*16,64))
        // — the first 8 bytes double as the doorbell; the HCA consumes the
        // WQE from the interface write. The db-only fallback is used when the
        // WQE exceeds one BF half (none today: our WQEs are 1 BB).
        let buf64 = unsafe { self.bf_reg.add(self.bf_offset) };
        unsafe {
            for i in (0..64usize).step_by(8) {
                let v = self.wq.rd32(wqe + i) as u64
                    | (self.wq.rd32(wqe + i + 4) as u64) << 32;
                (buf64.add(i) as *mut u64).write_unaligned(v);
            }
        }
        mmio_flush_writes();
        self.bf_offset ^= self.bf_buf_size; // provider toggle
        Ok(())
    }

    /// Post one receive WQE (consumed by a peer's WRITE_WITH_IMM). mlx5 RQ
    /// WQEs are pure data-segment arrays from offset 0 (NO header —
    /// providers/mlx5/qp.c writes the dsegs at wqe+0; max_gs = wqe_size/16);
    /// a garbage first dseg (e.g. lkey 0) makes the responder NAK and the
    /// requester retry forever — the silent-hang failure mode.
    pub fn post_recv(&mut self, local_addr: u64, lkey: u32, byte_count: u32) -> Result<(), RingError> {
        if self.rq_cnt == 0 {
            return Err(RingError("uverbs: post_recv on an RQ-less QP".into()));
        }
        let idx = (self.rq_head & (self.rq_cnt - 1)) as usize * 32;
        // dseg #0 at +0. byte_count is the SINK buffer size: for
        // WRITE_WITH_IMM the payload places at its own raddr/rkey, so 0
        // worked in loopback (the oracle's leniency probe) — but libibverbs
        // (uvpair.c) always posts a real length, and 0 is the prime suspect
        // for the cross-process success-CQE suppression. lkey = the real MR,
        // addr = the registered buffer. dseg #1 stays zeroed (rq_wqe_shift
        // 5 = two 16B slots).
        self.wq.wr32be(idx + 0, byte_count);
        self.wq.wr32be(idx + 4, lkey);
        unsafe {
            (self.wq.ptr.add(idx + 8) as *mut u64).write_unaligned(local_addr.to_be());
        }
        self.rq_head += 1;
        fence(Ordering::Release);
        self.dbrec.wr32be(RCV_DBR * 4, self.rq_head & 0xffff);
        Ok(())
    }

    pub fn debug_sq_wqe(&self, n: usize) -> String {
        let idx = (n & (self.sq_cnt - 1) as usize) * WQE_BB;
        let wqe = self.sq_offset + idx;
        let bytes: Vec<u8> = (0..64).map(|i| self.wq.rd8(wqe + i)).collect();
        format!(
            "sq wqe[{n}] @+{wqe}: {:02x?}\n  decoded: opmod_idx_opcode={:#010x} qpn_ds={:#010x} sig={:#x} fm_ce_se={:#x} imm={:#010x} raddr={:#018x} rkey={:#010x} dlen={:#010x} lkey={:#010x} daddr={:#018x}",
            bytes,
            self.wq.rd32be(wqe),
            self.wq.rd32be(wqe + 4),
            self.wq.rd8(wqe + 8),
            self.wq.rd8(wqe + 11),
            self.wq.rd32be(wqe + 12),
            (self.wq.rd32be(wqe + 16) as u64) << 32 | self.wq.rd32be(wqe + 20) as u64,
            self.wq.rd32be(wqe + 24),
            self.wq.rd32be(wqe + 32),
            self.wq.rd32be(wqe + 36),
            (self.wq.rd32be(wqe + 40) as u64) << 32 | self.wq.rd32be(wqe + 44) as u64,
        )
    }

    pub fn debug_wq_state(&self) -> (u32, u32, u32, u32) {
        (
            (self.rq_head & 0xffff),
            self.dbrec.rd32be(RCV_DBR * 4),
            (self.sq_head & 0xffff),
            self.dbrec.rd32be(SND_DBR * 4),
        )
    }

    pub fn destroy(&self, ctx: &UvContext) -> Result<(), RingError> {
        #[repr(C)]
        #[derive(Default)]
        struct Req {
            response: u64,
            qp_handle: u32,
            reserved: u32,
        }
        let cell: std::cell::Cell<[u32; 2]> = std::cell::Cell::default();
        let req = Req {
            response: cell.as_ptr() as u64,
            qp_handle: self.handle,
            reserved: 0,
        };
        let body = bytes_of(&req).to_vec();
        UvContext::cmd(&ctx.fd, CMD_DESTROY_QP, 2, &body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_match_kernel_uapi() {
        assert_eq!(std::mem::size_of::<CmdHdr>(), 8);
        assert_eq!(std::mem::size_of::<GetContextResp>(), 8);
        assert_eq!(std::mem::size_of::<QueryPortResp>(), 40);
        assert_eq!(std::mem::size_of::<RegMr>(), 40);
        assert_eq!(std::mem::size_of::<RegMrResp>(), 12);
        assert_eq!(std::mem::size_of::<QpDest>(), 32);
        assert_eq!(std::mem::size_of::<ModifyQp>(), 112);
        assert_eq!(std::mem::size_of::<Mlx5AllocUcontextReq>(), 32);
        assert_eq!(std::mem::size_of::<Mlx5AllocUcontextResp>(), 72);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateCq>(), 32);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateCqResp>(), 8);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateQp>(), 56);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateQpResp>(), 4);
    }

    #[test]
    fn qp_attr_mask_bits_match_kernel_enum() {
        // enum ib_qp_attr_mask (include/rdma/ib_verbs.h) — the write-ABI
        // modify_qp mask is consumed bit-for-bit by uverbs_cmd.c's handler
        // (attr & ~IB_QP_ATTR_STANDARD_BITS = GENMASK(20,0) -> EOPNOTSUPP).
        // Compose the three transition masks and pin the exact wire values.
        assert_eq!(QP_STATE, 1);
        assert_eq!(QP_ACCESS_FLAGS, 1 << 3);
        assert_eq!(QP_PKEY_INDEX, 1 << 4);
        assert_eq!(QP_PORT, 1 << 5);
        assert_eq!(QP_AV, 1 << 7);
        assert_eq!(QP_PATH_MTU, 1 << 8);
        assert_eq!(QP_TIMEOUT, 1 << 9);
        assert_eq!(QP_RETRY_CNT, 1 << 10);
        assert_eq!(QP_RNR_RETRY, 1 << 11);
        assert_eq!(QP_RQ_PSN, 1 << 12);
        assert_eq!(QP_MAX_QP_RD_ATOMIC, 1 << 13);
        assert_eq!(QP_ALT_PATH, 1 << 14);
        assert_eq!(QP_MIN_RNR_TIMER, 1 << 15);
        assert_eq!(QP_SQ_PSN, 1 << 16);
        assert_eq!(QP_MAX_DEST_RD_ATOMIC, 1 << 17);
        assert_eq!(QP_DEST_QPN, 1 << 20);
        assert_eq!(
            QP_STATE | QP_PKEY_INDEX | QP_PORT | QP_ACCESS_FLAGS,
            0x0000_0039
        );
        assert_eq!(
            QP_STATE | QP_AV | QP_PATH_MTU | QP_DEST_QPN | QP_RQ_PSN
                | QP_MAX_DEST_RD_ATOMIC | QP_MIN_RNR_TIMER,
            0x0012_9181
        );
        assert_eq!(
            QP_STATE | QP_SQ_PSN | QP_TIMEOUT | QP_RETRY_CNT | QP_RNR_RETRY
                | QP_MAX_QP_RD_ATOMIC,
            0x0001_2e01
        );
    }

    #[test]
    fn write_cmd_numbers_match_uapi_enum() {
        // enum ib_uverbs_write_cmds is consecutive-from-zero — counting the
        // pinned ib_user_verbs.h entries is the whole proof. The FIRST
        // bring-up EINVAL class: every other numbering silently hits the
        // wrong kernel method (uapi_get_method) or ENOSYS.
        let mut names: Vec<(u32, &str)> = vec![
            (0, "GET_CONTEXT"),
            (1, "QUERY_DEVICE"),
            (2, "QUERY_PORT"),
            (3, "ALLOC_PD"),
            (4, "DEALLOC_PD"),
            (5, "CREATE_AH"),
            (6, "MODIFY_AH"),
            (7, "QUERY_AH"),
            (8, "DESTROY_AH"),
            (9, "REG_MR"),
            (10, "REG_SMR"),
            (11, "REREG_MR"),
            (12, "QUERY_MR"),
            (13, "DEREG_MR"),
            (14, "ALLOC_MW"),
            (15, "BIND_MW"),
            (16, "DEALLOC_MW"),
            (17, "CREATE_COMP_CHANNEL"),
            (18, "CREATE_CQ"),
            (19, "RESIZE_CQ"),
            (20, "DESTROY_CQ"),
            (21, "POLL_CQ"),
            (22, "PEEK_CQ"),
            (23, "REQ_NOTIFY_CQ"),
            (24, "CREATE_QP"),
            (25, "QUERY_QP"),
            (26, "MODIFY_QP"),
            (27, "DESTROY_QP"),
            (28, "POST_SEND"),
            (29, "POST_RECV"),
        ];
        names.sort();
        let lookup = |n: &str| names.iter().find(|(_, s)| *s == n).unwrap().0;
        assert_eq!(CMD_GET_CONTEXT, lookup("GET_CONTEXT"));
        assert_eq!(CMD_QUERY_PORT, lookup("QUERY_PORT"));
        assert_eq!(CMD_ALLOC_PD, lookup("ALLOC_PD"));
        assert_eq!(CMD_DEALLOC_PD, lookup("DEALLOC_PD"));
        assert_eq!(CMD_REG_MR, lookup("REG_MR"));
        assert_eq!(CMD_DEREG_MR, lookup("DEREG_MR"));
        assert_eq!(CMD_CREATE_COMP_CHANNEL, lookup("CREATE_COMP_CHANNEL"));
        assert_eq!(CMD_CREATE_CQ, lookup("CREATE_CQ"));
        assert_eq!(CMD_DESTROY_CQ, lookup("DESTROY_CQ"));
        assert_eq!(CMD_CREATE_QP, lookup("CREATE_QP"));
        assert_eq!(CMD_MODIFY_QP, lookup("MODIFY_QP"));
        assert_eq!(CMD_DESTROY_QP, lookup("DESTROY_QP"));
    }
}
