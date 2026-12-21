/* libibverbs cross-node pair: argv[1]=mode server|client, argv[2]=dev, argv[3]=peer ip */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <arpa/inet.h>
#include <infiniband/verbs.h>

#define BUFSZ (256*1024*1024)
#define MSG (256*1024)
#define TOTAL (256*1024*1024)
#define PORT 18516

static void die(const char *m){ perror(m); exit(1); }

int main(int argc, char **argv) {
    const char *mode = argv[1], *dev = argv[2], *peer = argv[3];
    struct ibv_device **dlist = ibv_get_device_list(NULL);
    struct ibv_context *ctx = NULL;
    for (int i = 0; dlist[i]; i++)
        if (!strcmp(ibv_get_device_name(dlist[i]), dev)) {
            ctx = ibv_open_device(dlist[i]); break;
        }
    if (!ctx) die("open");
    struct ibv_port_attr pa; ibv_query_port(ctx, 1, &pa);
    union ibv_gid mygid; int gidx = -1;
    for (int i = 0; i < pa.gid_tbl_len; i++) {
        ibv_query_gid(ctx, 1, i, &mygid);
        char tp[64]; snprintf(tp, sizeof(tp), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dev, i);
        FILE *f = fopen(tp, "r"); if (!f) continue;
        char tbuf[64]; char *got = fgets(tbuf, sizeof(tbuf), f); fclose(f);
        if (!got || strncmp(tbuf, "RoCE v2", 7)) continue;
        if (mygid.raw[10] == 0xff && mygid.raw[11] == 0xff) { gidx = i; break; }
    }
    fprintf(stderr, "%s: dev %s gid idx %d\n", mode, dev, gidx);

    char *buf = calloc(1, BUFSZ);
    struct ibv_pd *pd = ibv_alloc_pd(ctx);
    struct ibv_mr *mr = ibv_reg_mr(pd, buf, BUFSZ, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    struct ibv_cq *cq = ibv_create_cq(ctx, 256, NULL, NULL, 0);
    struct ibv_qp_init_attr qi = {.send_cq = cq, .recv_cq = cq, .cap = {.max_send_wr = 256, .max_recv_wr = 64, .max_send_sge = 1, .max_recv_sge = 1}, .qp_type = IBV_QPT_RC};
    struct ibv_qp *qp = ibv_create_qp(pd, &qi);

    struct ibv_qp_attr qa; memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_INIT; qa.pkey_index = 0; qa.port_num = 1; qa.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &qa, IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS)) die("INIT");
    struct ibv_recv_wr rr, *brr; struct ibv_sge rs;
    memset(&rr, 0, sizeof(rr)); memset(&rs, 0, sizeof(rs));
    rs.addr = (uintptr_t)buf; rs.length = MSG; rs.lkey = mr->lkey;
    rr.wr_id = 0xAA; rr.sg_list = &rs; rr.num_sge = 1;
    if (ibv_post_recv(qp, &rr, &brr)) die("post_recv");

    /* TCP exchange */
    unsigned rec[8];
    if (!strcmp(mode, "server")) {
        int l = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(PORT), .sin_addr.s_addr = INADDR_ANY};
        int one = 1; setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(l, (struct sockaddr*)&a, sizeof(a))) die("bind");
        listen(l, 1);
        int c = accept(l, NULL, NULL);
        unsigned char wbuf[32]; memset(wbuf, 0, 32);
        wbuf[0] = qp->qp_num>>24; wbuf[1] = qp->qp_num>>16; wbuf[2] = qp->qp_num>>8; wbuf[3] = qp->qp_num;
        wbuf[4] = mr->rkey>>24; wbuf[5] = mr->rkey>>16; wbuf[6] = mr->rkey>>8; wbuf[7] = mr->rkey;
        uint64_t sva = (uint64_t)(uintptr_t)buf;
        for (int i = 0; i < 8; i++) wbuf[15-i] = (sva >> (8*i)) & 0xff;
        memcpy(wbuf+16, mygid.raw, 16);
        write(c, wbuf, 32);
        unsigned char rbuf[32]; read(c, rbuf, 32);
        unsigned cqpn = (rbuf[0]<<24)|(rbuf[1]<<16)|(rbuf[2]<<8)|rbuf[3];
        char pgid[16]; memcpy(pgid, rbuf+16, 16);
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTR; qa.path_mtu = pa.active_mtu; qa.dest_qp_num = cqpn;
        qa.rq_psn = 0; qa.max_dest_rd_atomic = 16; qa.min_rnr_timer = 12;
        qa.ah_attr.is_global = 1; qa.ah_attr.port_num = 1;
        qa.ah_attr.grh.hop_limit = 255; qa.ah_attr.grh.sgid_index = gidx;
        memcpy(qa.ah_attr.grh.dgid.raw, pgid, 16);
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER)) die("RTR");
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTS; qa.sq_psn = 0; qa.timeout = 14; qa.retry_cnt = 7; qa.rnr_retry = 7; qa.max_rd_atomic = 16;
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE|IBV_QP_SQ_PSN|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_MAX_QP_RD_ATOMIC)) die("RTS");
        fprintf(stderr, "server ready qpn %d\n", qp->qp_num);
        /* wait for tail marker */
        volatile uint64_t *tail = (volatile uint64_t *)(buf + BUFSZ - 8);
        while (*tail != 0x600dcafebeefULL) usleep(1000);
        write(c, rec, 1);
        fprintf(stderr, "server: MARKER SEEN\n");
    } else {
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(PORT), .sin_addr.s_addr = inet_addr(peer)};
        int c = socket(AF_INET, SOCK_STREAM, 0);
        if (connect(c, (struct sockaddr*)&a, sizeof(a))) die("connect");
        unsigned char rbuf[32];
        read(c, rbuf, 32);
        unsigned peer_qpn = (rbuf[0]<<24)|(rbuf[1]<<16)|(rbuf[2]<<8)|rbuf[3];
        unsigned peer_rkey = (rbuf[4]<<24)|(rbuf[5]<<16)|(rbuf[6]<<8)|rbuf[7];
        uint64_t peer_va = 0;
        for (int i = 0; i < 8; i++) peer_va = (peer_va<<8) | rbuf[8+i];
        char pgid[16]; memcpy(pgid, rbuf+16, 16);
        unsigned char wbuf[32]; memset(wbuf, 0, 32);
        wbuf[0] = qp->qp_num>>24; wbuf[1] = qp->qp_num>>16; wbuf[2] = qp->qp_num>>8; wbuf[3] = qp->qp_num;
        wbuf[4] = mr->rkey>>24; wbuf[5] = mr->rkey>>16; wbuf[6] = mr->rkey>>8; wbuf[7] = mr->rkey;
        uint64_t cva = (uint64_t)(uintptr_t)buf;
        for (int i = 0; i < 8; i++) wbuf[15-i] = (cva >> (8*i)) & 0xff;
        memcpy(wbuf+16, mygid.raw, 16);
        write(c, wbuf, 32);
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTR; qa.path_mtu = pa.active_mtu; qa.dest_qp_num = peer_qpn;
        qa.rq_psn = 0; qa.max_dest_rd_atomic = 16; qa.min_rnr_timer = 12;
        qa.ah_attr.is_global = 1; qa.ah_attr.port_num = 1;
        qa.ah_attr.grh.hop_limit = 255; qa.ah_attr.grh.sgid_index = gidx;
        memcpy(qa.ah_attr.grh.dgid.raw, pgid, 16);
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER)) die("RTR");
        memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTS; qa.sq_psn = 0; qa.timeout = 14; qa.retry_cnt = 7; qa.rnr_retry = 7; qa.max_rd_atomic = 16;
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE|IBV_QP_SQ_PSN|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_MAX_QP_RD_ATOMIC)) die("RTS");
        fprintf(stderr, "client ready -> qpn %d rkey %x\n", peer_qpn, peer_rkey);
        int nmsg = TOTAL / MSG;
        struct ibv_send_wr sw, *bsw; struct ibv_sge ssg;
        struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
        int outstanding = 0, posted = 0;
        while (posted < nmsg || outstanding > 0) {
            while (outstanding < 64 && posted < nmsg) {
                memset(&sw, 0, sizeof(sw));
                ssg.addr = (uintptr_t)buf; ssg.length = MSG; ssg.lkey = mr->lkey;
                sw.wr_id = posted; sw.sg_list = &ssg; sw.num_sge = 1;
                sw.opcode = getenv("UVREAD") ? IBV_WR_RDMA_READ : IBV_WR_RDMA_WRITE; sw.send_flags = IBV_SEND_SIGNALED;
                if (posted + 1 == nmsg) *(volatile uint64_t *)(buf + MSG - 8) = 0x600dcafebeefULL; /* marker in payload tail */
                sw.wr.rdma.remote_addr = peer_va + (getenv("UVOFF") ? 0 : (BUFSZ - MSG));
                sw.wr.rdma.rkey = peer_rkey;
                if (ibv_post_send(qp, &sw, &bsw)) die("post_send");
                posted++; outstanding++;
            }
            if (outstanding) {
                struct ibv_wc wc[16];
                int n = ibv_poll_cq(cq, 16, wc);
                for (int i = 0; i < n; i++) {
                    if (wc[i].status) { fprintf(stderr, "wc err %d op %d\n", wc[i].status, wc[i].opcode); exit(1); }
                    outstanding--;
                }
            }
        }
        char fin = 0;
        read(c, &fin, 1);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double sec = (ts1.tv_sec - ts0.tv_sec) + 1e-9*(ts1.tv_nsec - ts0.tv_nsec);
        fprintf(stderr, "LIBVERBS BW: %.2f GB/s (%d msgs)\n", TOTAL/1e9/sec, nmsg);
    }
    return 0;
}
