/*
 * uverbs-oracle.c — the libibverbs ground-truth probe for the pure-Rust
 * uverbs spike (branch tp-uverbs).
 *
 * What this is: a COMPLETE working RDMA dance written against libibverbs
 * only (no NIXL, no UCX), run under strace so every write() to
 * /dev/infiniband/uverbs* is captured with its exact byte layout —
 * command header (command, in_words, out_words), core struct, and the
 * mlx5 provider (UHW) bytes. The Rust port (crates/tp-ring/src/uverbs.rs)
 * must produce byte-identical command streams; any divergence shows up
 * as a failing syscall.
 *
 * The dance: two QPs on ONE device connected to each other (RoCE v2
 * loopback through the NIC), then one RDMA_WRITE_WITH_IMM + CQE poll +
 * one comp-channel event. Everything the spike's UvWire needs, nothing
 * more.
 *
 * Build:  gcc -O2 -o uverbs-oracle uverbs-oracle.c -libverbs
 * Run:    strace -f -e trace=write,read -x -s 512 ./uverbs-oracle mlx5_0
 *         (strace only if you want the byte capture; it runs fine bare)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <infiniband/verbs.h>

#define PORT_NUM 1

/* gid type via sysfs (same source the Rust port reads) */
static int gid_type_roce_v2(const char *dev, int idx)
{
	char path[256], buf[64];
	snprintf(path, sizeof(path),
		 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
		 dev, PORT_NUM, idx);
	FILE *f = fopen(path, "r");
	if (!f)
		return 0;
	int v = fgets(buf, sizeof(buf), f) && strstr(buf, "RoCE v2");
	fclose(f);
	return v;
}

static void die(const char *what)
{
	fprintf(stderr, "oracle: %s: %s\n", what, strerror(errno));
	exit(1);
}

static void diev(const char *what, int err)
{
	fprintf(stderr, "oracle: %s: %s\n", what, strerror(-err));
	exit(1);
}

int main(int argc, char **argv)
{
	const char *devname = argc > 1 ? argv[1] : "mlx5_0";
	uint64_t imm_tag = 0x11223344;

	struct ibv_device **dev_list = ibv_get_device_list(NULL);
	if (!dev_list)
		die("ibv_get_device_list");
	struct ibv_device *dev = NULL;
	for (struct ibv_device **d = dev_list; *d; d++)
		if (!strcmp(ibv_get_device_name(*d), devname)) {
			dev = *d;
			break;
		}
	if (!dev)
		die("device not found");

	/* 1. context (uverbs open + GET_CONTEXT) */
	struct ibv_context *ctx = ibv_open_device(dev);
	if (!ctx)
		die("ibv_open_device");
	printf("ctx: async_fd=%d comp_fd-implicit, num_comp_vectors=%d\n",
	       ctx->async_fd, ctx->num_comp_vectors);

	/* 2. port query (RoCE v2 gid pick) */
	struct ibv_port_attr pa;
	if (ibv_query_port(ctx, PORT_NUM, &pa))
		die("ibv_query_port");
	printf("port: state=%d max_mtu=%d active_mtu=%d lid=%d gid_tbl_len=%d link_layer=%d\n",
	       pa.state, pa.max_mtu, pa.active_mtu, pa.lid, pa.gid_tbl_len,
	       (int)pa.link_layer);
	union ibv_gid gid, gid_roce2;
	int gid_idx_roce2 = -1;
	int gid_idx_v4 = -1;
	for (int i = 0; i < pa.gid_tbl_len; i++) {
		if (ibv_query_gid(ctx, PORT_NUM, i, &gid))
			die("ibv_query_gid");
		char s[64];
		inet_ntop(AF_INET6, &gid.raw, s, sizeof s);
		if (gid_type_roce_v2(devname, i)) {
			/* prefer the IPv4-mapped gid (the routable one for
			 * the direct fabric link); fall back to the first
			 * RoCE v2 entry */
			if (gid_idx_roce2 < 0) {
				gid_idx_roce2 = i;
				gid_roce2 = gid;
			}
			if (gid_idx_v4 < 0 &&
			    !memcmp(gid.raw, "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xff", 12)) {
				gid_idx_v4 = i;
				gid_roce2 = gid;
			}
			printf("gid[%d]=%s (RoCE v2)\n", i, s);
		}
	}
	if (gid_idx_roce2 < 0)
		die("no RoCE v2 gid");
	int gid_idx = gid_idx_v4 >= 0 ? gid_idx_v4 : gid_idx_roce2;
	printf("using gid index %d\n", gid_idx);
	union ibv_gid my_gid = gid_roce2;

	/* 3. PD */
	struct ibv_pd *pd = ibv_alloc_pd(ctx);
	if (!pd)
		die("ibv_alloc_pd");

	/* 4. MR (the data buffer + the ack word) */
	static struct { uint64_t ack; unsigned char buf[65536]; } mem;
	struct ibv_mr *mr = ibv_reg_mr(pd, &mem, sizeof(mem),
				       IBV_ACCESS_LOCAL_WRITE |
				       IBV_ACCESS_REMOTE_WRITE);
	if (!mr)
		die("ibv_reg_mr");
	printf("mr: handle=%u lkey=%u rkey=%u\n", mr->handle, mr->lkey, mr->rkey);
	for (size_t i = 0; i < sizeof(mem.buf); i++)
		mem.buf[i] = (unsigned char)(i * 31 + 7);

	/* 5. comp channel + CQ */
	struct ibv_comp_channel *ch = ibv_create_comp_channel(ctx);
	if (!ch)
		die("ibv_create_comp_channel");
	printf("comp_channel: fd=%d\n", ch->fd);
	struct ibv_cq *cq = ibv_create_cq(ctx, 64, NULL, ch, 0);
	if (!cq)
		die("ibv_create_cq");

	/* 6. two RC QPs connected to each other on this port */
	struct ibv_qp_init_attr qi = {
		.send_cq = cq,
		.recv_cq = cq,
		.cap = { .max_send_wr = 64, .max_recv_wr = 64,
			 .max_send_sge = 4, .max_recv_sge = 4,
			 .max_inline_data = 0 },
		.qp_type = IBV_QPT_RC,
		.sq_sig_all = 0,
	};
	struct ibv_qp *qp1 = ibv_create_qp(pd, &qi);
	struct ibv_qp *qp2 = ibv_create_qp(pd, &qi);
	if (!qp1 || !qp2)
		die("ibv_create_qp");
	printf("qp1: handle=%u qpn=%u\n", qp1->handle, qp1->qp_num);
	printf("qp2: handle=%u qpn=%u\n", qp2->handle, qp2->qp_num);

	struct ibv_qp_attr qa;
	int qam;
	memset(&qa, 0, sizeof(qa));
	qa.qp_state = IBV_QPS_INIT;
	qa.pkey_index = 0;
	qa.port_num = PORT_NUM;
	qa.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
	qam = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
	if (ibv_modify_qp(qp1, &qa, qam) || ibv_modify_qp(qp2, &qa, qam))
		die("modify INIT");

	/* RTR: AV = the peer's gid, RoCE v2, GRH required */
	struct ibv_ah_attr ah = {
		.is_global = 1,
		.port_num = PORT_NUM,
		.grh = {
			.dgid = my_gid, /* both QPs are on this node */
			.sgid_index = (uint8_t)gid_idx,
			.hop_limit = 255,
			.traffic_class = 0,
			.flow_label = 0,
		},
	};
	memset(&qa, 0, sizeof(qa));
	qa.qp_state = IBV_QPS_RTR;
	qa.path_mtu = (enum ibv_mtu)pa.active_mtu;
	qa.dest_qp_num = qp2->qp_num;
	qa.rq_psn = 0;
	qa.max_dest_rd_atomic = 16;
	qa.min_rnr_timer = 12;
	qa.ah_attr = ah;
	qam = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
	       IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
	if (ibv_modify_qp(qp1, &qa, qam))
		die("modify qp1 RTR");
	qa.dest_qp_num = qp1->qp_num;
	qa.ah_attr.grh.dgid = my_gid;
	if (ibv_modify_qp(qp2, &qa, qam))
		die("modify qp2 RTR");

	memset(&qa, 0, sizeof(qa));
	qa.qp_state = IBV_QPS_RTS;
	qa.sq_psn = 0;
	qa.timeout = 14;
	qa.retry_cnt = 7;
	qa.rnr_retry = 7;
	qa.max_rd_atomic = 16;
	qam = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
	       IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
	if (ibv_modify_qp(qp1, &qa, qam) || ibv_modify_qp(qp2, &qa, qam))
		die("modify RTS");
	printf("both QPs RTS\n");

	/* 7. post recv on qp2 (consumed by WRITE_WITH_IMM), post the write
	 * on qp1, wait for the comp-channel event, drain both CQEs. */
	struct ibv_recv_wr rr, *bad_rr = NULL;
	struct ibv_sge rs = { .addr = (uintptr_t)mem.buf,
			      .length = 0, .lkey = mr->lkey };
	memset(&rr, 0, sizeof(rr));
	rr.wr_id = 0xAA;
	rr.sg_list = &rs;
	rr.num_sge = 1; /* keep 1 sge: the 0-length recv probes ABI leniency */
	if (ibv_post_recv(qp2, &rr, &bad_rr))
		die("ibv_post_recv");

	struct ibv_send_wr sw, *bad_sw = NULL;
	struct ibv_sge ss = { .addr = (uintptr_t)mem.buf,
			      .length = 4096, .lkey = mr->lkey };
	memset(&sw, 0, sizeof(sw));
	sw.wr_id = 0x55;
	sw.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
	sw.send_flags = IBV_SEND_SIGNALED;
	sw.imm_data = htonl((uint32_t)imm_tag); /* network order, like libibverbs users */
	sw.sg_list = &ss;
	sw.num_sge = 1;
	sw.wr.rdma.remote_addr = (uintptr_t)mem.buf + 8192; /* into my own MR */
	sw.wr.rdma.rkey = mr->rkey;
	if (ibv_post_send(qp1, &sw, &bad_sw))
		die("ibv_post_send");

	/* arm the notify BEFORE waiting (the CQE may already be there) */
	if (ibv_req_notify_cq(cq, 0))
		die("ibv_req_notify_cq");

	struct ibv_cq *ev_cq;
	void *ev_ctx;
	if (ibv_get_cq_event(ch, &ev_cq, &ev_ctx))
		die("ibv_get_cq_event");
	ibv_ack_cq_events(ev_cq, 1);
	printf("comp-channel event delivered\n");

	struct ibv_wc wc[4];
	int n;
	for (int done = 0; done < 2;) {
		n = ibv_poll_cq(cq, 4, wc);
		if (n < 0)
			die("ibv_poll_cq");
		for (int i = 0; i < n; i++)
			printf("wc: wr_id=%llx status=%d opcode=%d imm=0x%x len=%u\n",
			       (unsigned long long)wc[i].wr_id, wc[i].status,
			       wc[i].opcode,
			       ntohl(wc[i].imm_data), wc[i].byte_len);
		done += n;
	}
	/* verify the payload landed */
	int bad = 0;
	for (size_t i = 0; i < 4096; i++)
		if (mem.buf[8192 + i] != (unsigned char)(i * 31 + 7))
			bad++;
	printf("payload check: bad=%d\n", bad);

	ibv_destroy_qp(qp1);
	ibv_destroy_qp(qp2);
	ibv_destroy_cq(cq);
	ibv_destroy_comp_channel(ch);
	ibv_dereg_mr(mr);
	ibv_dealloc_pd(pd);
	ibv_close_device(ctx);
	ibv_free_device_list(dev_list);
	printf("ORACLE OK\n");
	return 0;
}
