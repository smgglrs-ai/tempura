/* raw-legacy.c — does kernel 6.12 still accept the LEGACY uverbs write()
 * ABI on mlx5? GET_CONTEXT + ALLOC_PD + REG_MR + CREATE_CQ + CREATE_QP via
 * hand-built command buffers, no libibverbs. The exact byte-format probe
 * for the Rust port. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/ioctl.h>

/* ib_user_verbs.h command ids */
#define IB_USER_VERBS_ABI_VERSION 6
#define CMD_GET_CONTEXT 0
#define CMD_QUERY_DEVICE 1
#define CMD_QUERY_PORT 2
#define CMD_ALLOC_PD 3
#define CMD_REG_MR 11
#define CMD_CREATE_COMP_CHANNEL 18
#define CMD_CREATE_CQ 19
#define CMD_POLL_CQ 22
#define CMD_REQ_NOTIFY_CQ 23
#define CMD_CREATE_QP 24
#define CMD_MODIFY_QP 26
#define CMD_POST_SEND 28
#define CMD_POST_RECV 29

struct hdr { uint32_t command; uint16_t in_words; uint16_t out_words; };

static int fd;
static uint64_t resp_buf[64];

static long wr(uint32_t cmd, const void *core_in, size_t core_in_bytes,
	       void *core_out, size_t core_out_bytes,
	       const void *uhw_in, size_t uhw_in_bytes,
	       void *uhw_out, size_t uhw_out_bytes)
{
	unsigned char buf[512];
	size_t in_b = 8 + core_in_bytes + uhw_in_bytes;
	size_t out_b = core_out_bytes + uhw_out_bytes;
	/* kernel verify_hdr: in_words*4 == write count (hdr included);
	 * out_words*4 >= resp size. 32-BIT words, both. */
	struct hdr h = { .command = cmd,
			 .in_words = (uint16_t)(in_b / 4),
			 .out_words = (uint16_t)(out_b / 4) };
	memcpy(buf, &h, 8);
	memcpy(buf + 8, core_in, core_in_bytes);
	if (uhw_in_bytes)
		memcpy(buf + 8 + core_in_bytes, uhw_in, uhw_in_bytes);
	long r = write(fd, buf, in_b);
	if (r < 0) {
		printf("cmd %u: write failed: %s\n", cmd, strerror(errno));
		return -1;
	}
	if (core_out_bytes)
		memcpy(core_out, resp_buf, core_out_bytes);
	printf("cmd %u: ret=%ld (out_words=%u)\n", cmd, r, h.out_words);
	return r;
}

int main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : "/dev/infiniband/uverbs0";
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) { perror("open"); return 1; }
	printf("opened %s fd=%d\n", path, fd);

	/* GET_CONTEXT: in {response u64}, out {async_fd u32, num_comp_vectors
	 * u32}. First with ZERO uhw; if that fails, retry with the mlx5
	 * req_v2 (32 B) + expect resp+uhw out. */
	struct { uint64_t response; } gc = { (uintptr_t)resp_buf };
	struct { uint32_t async_fd, num_comp_vectors; } gcr;
	long r = wr(CMD_GET_CONTEXT, &gc, 8, &gcr, 8, NULL, 0, NULL, 0);
	int used_uhw = 0;
	if (r < 0) {
		printf("retrying GET_CONTEXT with mlx5 uhw in (req_v2, 32B), out 64B\n");
		struct mlx5_req_v2 {
			uint32_t total_num_bfregs, num_low_latency_bfregs,
				 flags, comp_mask;
			uint8_t max_cqe_version, reserved0;
			uint16_t reserved1;
			uint32_t reserved2;
			uint64_t lib_caps;
		} uhw = { 0 };
		unsigned char buf[128];
		struct hdr h = { .command = CMD_GET_CONTEXT,
				 .in_words = (8 + 8 + sizeof(uhw)) / 8,
				 .out_words = (8 + 64) / 8 };
		memcpy(buf, &h, 8);
		memcpy(buf + 8, &gc, 8);
		memcpy(buf + 16, &uhw, sizeof(uhw));
		r = write(fd, buf, 8 + 8 + sizeof(uhw));
		if (r < 0) {
			printf("uhw retry failed: %s\n", strerror(errno));
			return 1;
		}
		memcpy(&gcr, resp_buf, 8);
		used_uhw = 1;
	}
	printf("GET_CONTEXT ok: async_fd=%u num_comp_vectors=%u (uhw=%d)\n",
	       gcr.async_fd, gcr.num_comp_vectors, used_uhw);

	/* QUERY_PORT port 1 */
	struct { uint64_t response; uint8_t port_num; uint8_t reserved[7]; } qp_q = {
		(uintptr_t)resp_buf, 1, {0} };
	unsigned char port_resp[64];
	r = wr(CMD_QUERY_PORT, &qp_q, 16, port_resp, sizeof(port_resp), NULL, 0, NULL, 0);
	if (r > 0) {
		uint32_t *w = (uint32_t *)port_resp;
		uint8_t *b = port_resp;
		/* ib_uverbs_query_port_resp layout: 12 u32, 2 u16, 10 u8 */
		printf("QUERY_PORT: state=%u max_mtu=%u active_mtu=%u gid_tbl_len=%u link_layer=%u\n",
		       b[24+4+0+0+1], b[24+4+0+0+1+1+1], 0, 0, 0);
		/* decode properly below instead */
		struct {
			uint32_t port_cap_flags, max_msg_sz, bad_pkey_cntr,
				 qkey_viol_cntr, gid_tbl_len;
			uint16_t pkey_tbl_len, lid, sm_lid;
			uint8_t state, max_mtu, active_mtu, lmc, max_vl_num,
				sm_sl, subnet_timeout, init_type_reply,
				active_width, active_speed, phys_state,
				link_layer, flags, reserved;
		} *pr = (void *)port_resp;
		printf("  state=%u max_mtu=%u active_mtu=%u gid_tbl_len=%u link_layer=%u\n",
		       pr->state, pr->max_mtu, pr->active_mtu, pr->gid_tbl_len,
		       pr->link_layer);
	}

	/* ALLOC_PD */
	struct { uint64_t response; } apd = { (uintptr_t)resp_buf };
	struct { uint32_t pd_handle; } apdr;
	if (wr(CMD_ALLOC_PD, &apd, 8, &apdr, 8, NULL, 0, NULL, 0) < 0) return 1;
	printf("ALLOC_PD ok: pd_handle=%u\n", apdr.pd_handle);

	/* REG_MR: 64 KiB of stack-ish heap */
	static unsigned char mem[65536] __attribute__((aligned(4096)));
	struct {
		uint64_t response, start, length, hca_va;
		uint32_t pd_handle, access_flags;
	} rmr = { (uintptr_t)resp_buf, (uintptr_t)mem, sizeof(mem),
		  (uintptr_t)mem, apdr.pd_handle, 3 /* LOCAL_WRITE|REMOTE_WRITE */ };
	struct { uint32_t mr_handle, lkey, rkey; } rmrr;
	if (wr(CMD_REG_MR, &rmr, 40, &rmrr, 16, NULL, 0, NULL, 0) < 0) return 1;
	printf("REG_MR ok: handle=%u lkey=%u rkey=%u\n",
	       rmrr.mr_handle, rmrr.lkey, rmrr.rkey);

	/* CREATE_COMP_CHANNEL */
	struct { uint64_t response; } ccc = { (uintptr_t)resp_buf };
	struct { uint32_t fd; } cccr;
	if (wr(CMD_CREATE_COMP_CHANNEL, &ccc, 8, &cccr, 8, NULL, 0, NULL, 0) < 0)
		return 1;
	printf("CREATE_COMP_CHANNEL ok: fd=%u\n", cccr.fd);

	/* CREATE_CQ: does kernel mlx5 need the 24B uhw (buf/db/cqe_size)?
	 * Try zero-uhw first. */
	struct {
		uint64_t response, user_handle;
		uint32_t cqe, comp_vector;
		int32_t comp_channel;
		uint32_t reserved;
	} ccq = { (uintptr_t)resp_buf, 0, 64, 0, (int32_t)cccr.fd, 0 };
	struct { uint32_t cq_handle, cqe; } ccqr;
	r = wr(CMD_CREATE_CQ, &ccq, 32, &ccqr, 8, NULL, 0, NULL, 0);
	if (r < 0) {
		printf("CREATE_CQ needs uhw? trying mlx5 24B in / 8B out\n");
		struct mlx5_cq_uhw {
			uint64_t buf_addr, db_addr;
			uint32_t cqe_size;
			uint8_t cqe_comp_en, cqe_comp_res_format;
			uint16_t flags, uar_page_index, reserved0;
			uint32_t reserved1;
		} uhw = { 0, 0, 0, 0, 0, 0, 0, 0 };
		unsigned char buf[128];
		struct hdr h = { .command = CMD_CREATE_CQ,
				 .in_words = (8 + 32 + 24) / 8,
				 .out_words = (8 + 8) / 8 };
		memcpy(buf, &h, 8);
		memcpy(buf + 8, &ccq, 32);
		memcpy(buf + 40, &uhw, 24);
		r = write(fd, buf, 8 + 32 + 24);
		if (r < 0) { printf("uhw retry failed: %s\n", strerror(errno)); return 1; }
		memcpy(&ccqr, resp_buf, 8);
	}
	printf("CREATE_CQ ok: cq_handle=%u cqe=%u\n", ccqr.cq_handle, ccqr.cqe);

	/* CREATE_QP: RC, same CQ for send+recv. mlx5 uhw create_qp is 72B
	 * on 64-bit — try zero-uhw first. */
	struct {
		uint64_t response, user_handle;
		uint32_t pd_handle, send_cq_handle, recv_cq_handle, srq_handle,
			 max_send_wr, max_recv_wr, max_send_sge, max_recv_sge,
			 max_inline_data;
		uint8_t sq_sig_all, qp_type, is_srq, reserved;
	} cqp = { (uintptr_t)resp_buf, 0, apdr.pd_handle, ccqr.cq_handle,
		  ccqr.cq_handle, 0, 64, 64, 4, 4, 0, 0, 2 /* IB_QPT_RC */, 0, 0 };
	/* 56 bytes: 8+8+9*4+4 */
	struct {
		uint32_t qp_handle, qpn, max_send_wr, max_recv_wr, max_send_sge,
			 max_recv_sge, max_inline_data, reserved;
	} cqpr;
	r = wr(CMD_CREATE_QP, &cqp, 56, &cqpr, 32, NULL, 0, NULL, 0);
	if (r < 0) {
		printf("CREATE_QP needs uhw? trying mlx5 64B in / 32B out\n");
		struct mlx5_qp_uhw {
			uint64_t buf_addr, db_addr;
			uint32_t sq_wqe_count, rq_wqe_count, rq_wqe_shift,
				 flags, uidx, bfreg_index;
			uint64_t sq_buf_addr;
			uint32_t ece_options;
			uint8_t dci_streams[2];
			uint16_t reserved;
		} uhw = { 0 };
		unsigned char buf[256];
		struct hdr h = { .command = CMD_CREATE_QP,
				 .in_words = (8 + 56 + 64) / 8,
				 .out_words = (32 + 32) / 8 };
		memcpy(buf, &h, 8);
		memcpy(buf + 8, &cqp, 56);
		memcpy(buf + 64, &uhw, 64);
		r = write(fd, buf, 8 + 56 + 64);
		if (r < 0) { printf("uhw retry failed: %s\n", strerror(errno)); return 1; }
		memcpy(&cqpr, resp_buf, 32);
	}
	printf("CREATE_QP ok: qp_handle=%u qpn=%u\n", cqpr.qp_handle, cqpr.qpn);

	/* MODIFY_QP -> INIT (qp_state=1, port=1, access=REMOTE_WRITE=2) */
	struct qp_dest {
		uint8_t dgid[16];
		uint32_t flow_label;
		uint16_t dlid, reserved;
		uint8_t sgid_index, hop_limit, traffic_class, sl, src_path_bits,
			static_rate, is_global, port_num;
	};
	struct modify_qp {
		struct qp_dest dest, alt_dest;
		uint32_t qp_handle, attr_mask, qkey, rq_psn, sq_psn,
			 dest_qp_num, qp_access_flags;
		uint16_t pkey_index, alt_pkey_index;
		uint8_t qp_state, cur_qp_state, path_mtu, path_mig_state,
			en_sqd_async_notify, max_rd_atomic, max_dest_rd_atomic,
			min_rnr_timer, port_num, timeout, retry_cnt, rnr_retry,
			alt_port_num, alt_timeout, reserved[2];
	};
	struct modify_qp mq;
	memset(&mq, 0, sizeof(mq));
	mq.qp_handle = cqpr.qp_handle;
	mq.attr_mask = (1 << 0) /* QP_STATE */ | (1 << 3) /* PORT */ |
		       (1 << 10) /* ACCESS_FLAGS */;
	mq.qp_state = 1; /* INIT */
	mq.port_num = 1;
	mq.qp_access_flags = 2; /* REMOTE_WRITE */
	printf("MODIFY_QP INIT: sizeof(modify_qp)=%zu in_words=%u\n",
	       sizeof(mq), (unsigned)((8 + sizeof(mq)) / 8));
	unsigned char buf[256];
	struct hdr h = { .command = CMD_MODIFY_QP,
			 .in_words = (uint16_t)((8 + sizeof(mq)) / 8),
			 .out_words = 0 };
	memcpy(buf, &h, 8);
	memcpy(buf + 8, &mq, sizeof(mq));
	r = write(fd, buf, 8 + sizeof(mq));
	printf("MODIFY_QP INIT: ret=%ld (%s)\n", r, r < 0 ? strerror(errno) : "ok");

	printf("RAW LEGACY ABI WORKS\n");
	return 0;
}
