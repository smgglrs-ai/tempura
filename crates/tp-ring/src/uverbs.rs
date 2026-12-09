//! The pure-Rust uverbs transport (feature `uverbs`) — the tp-uverbs SPIKE.
//!
//! Speaks the /dev/infiniband/uverbs* kernel ABI DIRECTLY: no libibverbs, no
//! UCX, no NIXL. The kernel mlx5 driver + firmware remain trusted
//! infrastructure (the CUDA-driver tier). Validated against the libibverbs
//! oracle (`oracle/uverbs-oracle.c`, the strace discipline) and transcribed
//! 1:1 from pinned sources:
//!
//! - `oracle/ib_user_verbs.h` — write-ABI core structs (kernel uapi, md5
//!   f063d32616e5bfdffc1fe69f6e61efef) + the word protocol: `in_words*4`
//!   includes the 8-byte hdr, UHW in = in_len - req_size rides after the
//!   core req, the response is copied to the req's `response` user pointer
//!   and the UHW resp follows `resp_size` (kernel uverbs_main.c
//!   ib_uverbs_write).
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

const CMD_GET_CONTEXT: u32 = 0;
const CMD_QUERY_PORT: u32 = 2;
const CMD_ALLOC_PD: u32 = 3;
#[allow(dead_code)]
const CMD_DEALLOC_PD: u32 = 4;
const CMD_REG_MR: u32 = 12;
#[allow(dead_code)]
const CMD_DEREG_MR: u32 = 17;
const CMD_CREATE_COMP_CHANNEL: u32 = 23;
const CMD_CREATE_CQ: u32 = 25;
#[allow(dead_code)]
const CMD_DESTROY_CQ: u32 = 27;
const CMD_CREATE_QP: u32 = 31;
const CMD_MODIFY_QP: u32 = 33;
const CMD_DESTROY_QP: u32 = 34;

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

// attr-mask bits (ib_uverbs_qp_attr_mask).
const QP_STATE: u32 = 1 << 0;
#[allow(dead_code)]
const QP_CUR_STATE: u32 = 1 << 1;
const QP_ACCESS_FLAGS: u32 = 1 << 3;
const QP_PKEY_INDEX: u32 = 1 << 4;
const QP_AV: u32 = 1 << 6;
const QP_PATH_MTU: u32 = 1 << 7;
const QP_DEST_QPN: u32 = 1 << 9;
const QP_RQ_PSN: u32 = 1 << 10;
const QP_MAX_DEST_RD_ATOMIC: u32 = 1 << 15;
const QP_MIN_RNR_TIMER: u32 = 1 << 16;
const QP_SQ_PSN: u32 = 1 << 17;
const QP_TIMEOUT: u32 = 1 << 18;
const QP_RETRY_CNT: u32 = 1 << 19;
const QP_RNR_RETRY: u32 = 1 << 20;
const QP_MAX_QP_RD_ATOMIC: u32 = 1 << 21;
const QP_PORT: u32 = 1 << 24;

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

#[repr(C)]
#[derive(Clone, Copy)]
struct Mlx5AllocUcontextReq {
    total_num_bfregs: u32,
    num_low_latency_bfregs: u32,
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

// enum mlx5_ib_mmap_cmd: static UAR sys-page mapping, offset = (cmd << 8 |
// sys_page_idx) * PAGE_SIZE (kernel get_command/get_index, provider
// get_uar_mmap_offset).
const MMAP_WC_PAGE: u64 = 2;
const MMAP_NC_PAGE: u64 = 3;
const MMAP_REGULAR_PAGE: u64 = 0;
const MMAP_CMD_SHIFT: u64 = 8;

// ---------------------------------------------------------------------------
// WQE / CQE hardware layouts.
// ---------------------------------------------------------------------------

// kernel include/linux/mlx5/qp.h
const WQE_BB: usize = 64; // MLX5_SEND_WQE_BB
const OPCODE_RDMA_WRITE: u32 = 0x0a;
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
// opcode enum (kernel include/linux/mlx5/mlx5_ifc.h:6079).
const CQE_REQ: u8 = 0;
const CQE_RESP_WR_IMM: u8 = 1;
const CQE_RESP_SEND: u8 = 2;
const CQE_RESP_SEND_IMM: u8 = 3;
const CQE_REQ_ERR: u8 = 13;
const CQE_RESP_ERR: u8 = 14;

// provider mlx5.h: MLX5_NON_FP_BFREGS_PER_UAR / MLX5_BF_OFFSET.
const BFREGS_PER_UAR: usize = 12;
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

const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x4;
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
    async_fd: File,
    #[allow(dead_code)]
    pub dev_name: String,
    pub num_comp_vectors: u32,
    pub uctx: Mlx5AllocUcontextResp,
    /// static UAR sys page 0 mapping: doorbell space [ CQ arm @ +0x20 (uar
    /// #0, the kernel's create_cq sys_pages[0] target) | bf windows @
    /// uar_j*4096 + 0x800 + k*bf_reg_size ].
    uar_page0: *mut u8,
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
        let path = match std::fs::read_link(&byname) {
            Ok(t) => {
                let dir = byname.trim_end_matches(&format!("/{dev_name}"));
                let mut p = std::path::PathBuf::from(dir);
                p.push(t);
                p.to_string_lossy().into_owned()
            }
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
        // 64 bfregs aligns to one 64K sys page (bfregs_per_sys_page = 16*12
        // = 192; the kernel ALIGNS the request UP — calc_total_bfregs).
        let req = Mlx5AllocUcontextReq {
            total_num_bfregs: 64,
            num_low_latency_bfregs: 64,
        };
        let get_resp_cell: std::cell::Cell<GetContextResp> = std::cell::Cell::default();
        let uctx_cell: std::cell::Cell<Mlx5AllocUcontextResp> = std::cell::Cell::default();
        let mut buf = vec![0u8; 8 + 8 + 8];
        buf[8..16].copy_from_slice(&(get_resp_cell.as_ptr() as u64).to_ne_bytes());
        buf[16..24].copy_from_slice(bytes_of(&req));
        let out_words = (8 + std::mem::size_of::<Mlx5AllocUcontextResp>() / 4) as u32; // core 8 + uhw 80 bytes
        Self::cmd(&fd, CMD_GET_CONTEXT, buf.len() as u16 / 4, out_words as u16, &buf)?;
        let get_resp = get_resp_cell.get();
        let mut uctx = uctx_cell.get();
        // UHW resp is copied to response + sizeof(core resp).
        unsafe {
            std::ptr::copy_nonoverlapping(
                (get_resp_cell.as_ptr() as *const u8).add(8),
                &mut uctx as *mut Mlx5AllocUcontextResp as *mut u8,
                std::mem::size_of::<Mlx5AllocUcontextResp>(),
            );
        }
        if get_resp.num_comp_vectors == 0 {
            return Err(RingError(
                "uverbs: kernel rejected GET_CONTEXT (write ABI disabled?)".into(),
            ));
        }
        let async_fd = unsafe {
            File::from(std::os::fd::OwnedFd::from_raw_fd(get_resp.async_fd as i32))
        };

        // Map static UAR sys page 0 (fixed-offset scheme). WC then REGULAR
        // (best-effort WC per kernel uar_mmap) then NC (provider order).
        let mut uar_page0: Option<*mut u8> = None;
        for cmd in [MMAP_WC_PAGE, MMAP_REGULAR_PAGE, MMAP_NC_PAGE] {
            let offset = (cmd << MMAP_CMD_SHIFT) * sp as u64;
            let p = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    sp,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    fd.as_raw_fd(),
                    offset as i64,
                )
            };
            if p as isize != MAP_FAILED {
                uar_page0 = Some(p as *mut u8);
                break;
            }
        }
        let uar_page0 = uar_page0.ok_or_else(|| RingError("uverbs: UAR sys page mmap failed".into()))?;

        let uars_per_page = if uctx.num_uars_per_page > 0 { uctx.num_uars_per_page as usize } else { sp / UAR_BYTES };
        let bf_reg_size = 1usize << uctx.bf_reg_size.clamp(4, 16);
        let bfregs_per_sys_page = uars_per_page * BFREGS_PER_UAR;

        let mut me = UvContext {
            fd,
            async_fd,
            dev_name: dev_name.to_string(),
            num_comp_vectors: get_resp.num_comp_vectors,
            uctx,
            uar_page0,
            sys_page_size: sp,
            bf_reg_size,
            bfregs_per_sys_page,
            pd: 0,
        };

        let resp_cell: std::cell::Cell<AllocPdRespHolder> = std::cell::Cell::default();
        let mut buf = vec![0u8; 8 + 8];
        buf[8..16].copy_from_slice(&(resp_cell.as_ptr() as u64).to_ne_bytes());
        Self::cmd(&me.fd, CMD_ALLOC_PD, 4, 4, &buf)?;
        me.pd = resp_cell.get().pd_handle;
        Ok(me)
    }

    /// The write-ABI driver: one write() per verb.
    fn cmd(fd: &File, command: u32, in_words: u16, out_words: u16, body: &[u8]) -> Result<(), RingError> {
        if command >= CMD_THRESHOLD {
            return Err(RingError(format!("uverbs: bad command {command}")));
        }
        let hdr = CmdHdr { command, in_words, out_words };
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
            (8 + 16) / 4,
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
        Self::cmd(&self.fd, CMD_REG_MR, (8 + 40) / 4, 3, &body)?;
        let r = cell.get();
        Ok((r.mr_handle, r.lkey, r.rkey))
    }

    pub fn create_comp_channel(&self) -> Result<File, RingError> {
        let cell: std::cell::Cell<CreateCompChannelRespHolder> = std::cell::Cell::default();
        let mut body = vec![0u8; 8];
        body.copy_from_slice(&(cell.as_ptr() as u64).to_ne_bytes());
        Self::cmd(&self.fd, CMD_CREATE_COMP_CHANNEL, 4, 4, &body)?;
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
        let buf = AlignedBuf::new(n as usize * 64, 4096);
        let dbrec = AlignedBuf::new(4096, 4096);
        let core_cell: std::cell::Cell<CreateCqCoreResp> = std::cell::Cell::default();
        let uhw_resp_cell: std::cell::Cell<Mlx5IbCreateCqResp> = std::cell::Cell::default();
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
            response: core_cell.as_ptr() as u64,
            user_handle: 0,
            cqe: n,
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
            (8 + 64) / 4,
            (std::mem::size_of::<CreateCqCoreResp>() + std::mem::size_of::<Mlx5IbCreateCqResp>()) as u16 / 4,
            &body,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                (core_cell.as_ptr() as *const u8).add(std::mem::size_of::<CreateCqCoreResp>()),
                uhw_resp_cell.as_ptr() as *mut u8,
                std::mem::size_of::<Mlx5IbCreateCqResp>(),
            );
        }
        Ok(UvCq {
            handle: core_cell.get().cq_handle,
            cqn: uhw_resp_cell.get().cqn,
            cqe_count: n,
            cons_index: 0,
            arm_sn: 0,
            buf,
            dbrec,
            uar_arm_ptr: unsafe { self.uar_page0.add(CQ_DOORBELL) },
            pending_send_tags: Default::default(),
            recv_imm: None,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AllocPdRespHolder {
    pd_handle: u32,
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

    /// Poll one CQE (provider mlx5_poll_one owner-bit + opcode dispatch).
    /// Returns None when empty.
    pub fn poll(&mut self) -> Result<Option<UvWc>, RingError> {
        let slot = (self.cons_index & (self.cqe_count - 1)) as usize * 64;
        let op_own = self.buf.rd8(slot + CQE_OP_OWN);
        let log2 = self.cqe_count.trailing_zeros();
        let want_owner = ((self.cons_index >> log2) as u8) & 1;
        if (op_own & CQE_OWNER_MASK) == want_owner {
            return Ok(None);
        }
        let opcode = op_own >> 4;
        let syndrome = self.buf.rd32be(slot);
        let imm = self.buf.rd32be(slot + CQE_IMM);
        let wc = match opcode {
            CQE_RESP_WR_IMM => {
                self.recv_imm = Some(imm);
                UvWc::RecvRdmaImm(imm)
            }
            CQE_REQ => {
                let wctr = self.buf.rd16be(slot + CQE_WQE_COUNTER);
                let tag = self.pending_send_tags.remove(&wctr).ok_or_else(|| {
                    RingError(format!(
                        "uverbs: CQE REQ for unknown wqe_counter {wctr}"
                    ))
                })?;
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
        let rq_shift = 5usize; // RWQE = 16B hdr + 1 data seg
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
        let core_cell: std::cell::Cell<CreateQpCoreResp> = std::cell::Cell::default();
        let uhw_cell: std::cell::Cell<Mlx5IbCreateQpResp> = std::cell::Cell::default();
        let core = Core {
            response: core_cell.as_ptr() as u64,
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
            rq_wqe_shift: rq_shift as u32,
            flags: 0, // kernel allocates a bfreg, returns bfreg_index
            uidx: 0,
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
            (8 + 112) / 4,
            (std::mem::size_of::<CreateQpCoreResp>() + 4) as u16 / 4,
            &body,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                (core_cell.as_ptr() as *const u8)
                    .add(std::mem::size_of::<CreateQpCoreResp>()),
                uhw_cell.as_ptr() as *mut u8,
                4,
            );
        }
        let core = core_cell.get();
        let bfi = uhw_cell.get().bfreg_index as usize;
        if bfi >= ctx.bfregs_per_sys_page {
            return Err(RingError(format!(
                "uverbs:bfreg {bfi} beyond sys page 0 ({}/page) — raise total_num_bfregs",
                ctx.bfregs_per_sys_page
            )));
        }
        // provider mlx5.c bf table walk: uar j = (bfi % per_sys)/12, k = %12
        let j = (bfi % ctx.bfregs_per_sys_page) / BFREGS_PER_UAR;
        let k = bfi % BFREGS_PER_UAR;
        let bf_reg =
            unsafe { ctx.uar_page0.add(j * UAR_BYTES + BF_OFFSET + k * ctx.bf_reg_size) };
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

    /// Post one signaled RDMA_WRITE(_WITH_IMM), 1 SGE (providers/mlx5/qp.c
    /// RC branch): ctrl(16)+eseg(16)+raddr(16)+dseg(16) = one 64B WQEBB.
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
        let ds = 4u32; // ctrl+eseg+raddr+dseg in 16B units
        // ctrl layout (kernel include/linux/mlx5/qp.h struct mlx5_wqe_ctrl_seg):
        // opmod_idx_opcode@0, qpn_ds@4, signature@8, rsvd@9..11, fm_ce_se@11,
        // imm@12..16. eseg (+16..+32) stays zero for RC writes.
        self.wq.wr32be(wqe, op);
        self.wq.wr32be(wqe + 4, ds | (self.qpn << CTRL_QPN_SHIFT));
        unsafe { *self.wq.ptr.add(wqe + 8) = 0 } // signature
        unsafe { *self.wq.ptr.add(wqe + 11) = CTRL_CE_CQ_UPDATE }
        if let Some(imm) = imm {
            self.wq.wr32be(wqe + 12, imm);
        }
        // raddr segment at +32
        unsafe {
            (self.wq.ptr.add(wqe + 32) as *mut u64).write_unaligned(remote_addr.to_be());
        }
        self.wq.wr32be(wqe + 40, rkey);
        // data segment at +48
        self.wq.wr32be(wqe + 48, len);
        self.wq.wr32be(wqe + 52, lkey);
        unsafe {
            (self.wq.ptr.add(wqe + 56) as *mut u64).write_unaligned(local_addr.to_be());
        }

        let wqe_counter = (self.cur_post & 0xffff) as u16;
        self.sq_head += 1;
        self.cur_post += 1;
        cq.note_send_tag(wqe_counter, tag);

        // mlx5_post_send_db: db record first, barrier, then the MMIO ring.
        fence(Ordering::Release);
        self.dbrec.wr32be(SND_DBR * 4, self.cur_post & 0xffff);
        fence(Ordering::SeqCst);
        // The doorbell = the WQE's first 8 bytes; write the SAME raw bytes.
        let db_hi = self.wq.rd32(wqe);
        let db_lo = self.wq.rd32(wqe + 4);
        unsafe {
            (self.bf_reg.add(self.bf_offset) as *mut u32).write_unaligned(db_hi);
            (self.bf_reg.add(self.bf_offset + 4) as *mut u32).write_unaligned(db_lo);
        }
        fence(Ordering::SeqCst);
        self.bf_offset ^= self.bf_buf_size; // provider toggle
        Ok(())
    }

    /// Post one receive WQE (consumed by a peer's WRITE_WITH_IMM).
    pub fn post_recv(&mut self, local_addr: u64, lkey: u32) -> Result<(), RingError> {
        if self.rq_cnt == 0 {
            return Err(RingError("uverbs: post_recv on an RQ-less QP".into()));
        }
        let idx = (self.rq_head & (self.rq_cnt - 1)) as usize * 32;
        // RWQE: 16B reserved + one data seg.
        self.wq.wr32be(idx + 16 + 0, 0); // byte_count = 0 (oracle's leniency)
        self.wq.wr32be(idx + 20, lkey);
        unsafe {
            (self.wq.ptr.add(idx + 24) as *mut u64).write_unaligned(local_addr.to_be());
        }
        self.rq_head += 1;
        fence(Ordering::Release);
        self.dbrec.wr32be(RCV_DBR * 4, self.rq_head & 0xffff);
        Ok(())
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
        UvContext::cmd(&ctx.fd, CMD_DESTROY_QP, (8 + 16) / 4, 2, &body)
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
        assert_eq!(std::mem::size_of::<Mlx5AllocUcontextReq>(), 8);
        assert_eq!(std::mem::size_of::<Mlx5AllocUcontextResp>(), 72);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateCq>(), 32);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateCqResp>(), 8);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateQp>(), 56);
        assert_eq!(std::mem::size_of::<Mlx5IbCreateQpResp>(), 4);
    }

    #[test]
    fn qp_attr_mask_bits_match_kernel_enum() {
        // enum ib_uverbs_qp_attr_mask (ib_user_verbs.h) — bit positions are
        // ABI; the ORed masks used by the state machine must compose from
        // exactly these bits.
        assert_eq!(QP_STATE.trailing_zeros(), 0);
        assert_eq!(QP_ACCESS_FLAGS.trailing_zeros(), 3);
        assert_eq!(QP_PKEY_INDEX.trailing_zeros(), 4);
        assert_eq!(QP_AV.trailing_zeros(), 6);
        assert_eq!(QP_PATH_MTU.trailing_zeros(), 7);
        assert_eq!(QP_DEST_QPN.trailing_zeros(), 9);
        assert_eq!(QP_RQ_PSN.trailing_zeros(), 10);
        assert_eq!(QP_MAX_DEST_RD_ATOMIC.trailing_zeros(), 15);
        assert_eq!(QP_MIN_RNR_TIMER.trailing_zeros(), 16);
        assert_eq!(QP_SQ_PSN.trailing_zeros(), 17);
        assert_eq!(QP_TIMEOUT.trailing_zeros(), 18);
        assert_eq!(QP_RETRY_CNT.trailing_zeros(), 19);
        assert_eq!(QP_RNR_RETRY.trailing_zeros(), 20);
        assert_eq!(QP_MAX_QP_RD_ATOMIC.trailing_zeros(), 21);
        assert_eq!(QP_PORT.trailing_zeros(), 24);
        assert_eq!(
            QP_STATE | QP_PKEY_INDEX | QP_PORT | QP_ACCESS_FLAGS,
            0x0100_0019
        );
        assert_eq!(
            QP_STATE | QP_AV | QP_PATH_MTU | QP_DEST_QPN | QP_RQ_PSN
                | QP_MAX_DEST_RD_ATOMIC | QP_MIN_RNR_TIMER,
            0x0001_86c1
        );
        assert_eq!(
            QP_STATE | QP_SQ_PSN | QP_TIMEOUT | QP_RETRY_CNT | QP_RNR_RETRY
                | QP_MAX_QP_RD_ATOMIC,
            0x003e_0001
        );
    }
}
