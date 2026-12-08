/* Qwen4 config and tensor-inventory checks on the real shards, plus failure
 * cases produced by mutating the parsed metadata in memory.
 * Usage: test-qwen4-config <shard1.gguf> <shard2.gguf> */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "qwen4.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static lmq_gguf_kv *kv(lmq_gguf *g, const char *key) { return (lmq_gguf_kv *)lmq_gguf_kv_find(g, key); }
static lmq_gguf_tensor *tn(lmq_gguf *g, const char *name) { return (lmq_gguf_tensor *)lmq_gguf_find(g, name); }

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s shard1 shard2\n", argv[0]); return 2; }
    int fd1 = open(argv[1], O_RDONLY), fd2 = open(argv[2], O_RDONLY);
    const char *err = NULL;
    lmq_gguf *g1 = fd1 >= 0 ? lmq_gguf_open_fd(fd1, &err) : NULL;
    lmq_gguf *g2 = fd2 >= 0 ? lmq_gguf_open_fd(fd2, &err) : NULL;
    if (!g1 || !g2) { printf("open failed: %s\n", err ? err : "?"); return 2; }

    char msg[200];
    lmq_qwen4_config c;
    CHECK(lmq_qwen4_config_load(g1, fd1, &c, msg, sizeof msg), "config: %s", msg);
    CHECK(c.n_layers == 41 && c.mtp_layers == 1 && c.n_embd == 2048 && c.n_expert == 256 && c.n_expert_used == 8,
          "unexpected core hyperparameters");
    CHECK(c.vocab == 248320 && c.ple_layer == 1 && c.ple_head_count == 16, "vocab/ple mismatch");
    unsigned ssm = 0, attn = 0;
    for (uint32_t i = 0; i < c.n_layers; i++) c.recurrent[i] ? ssm++ : attn++;
    CHECK(ssm == 30 && attn == 11, "layer mix %u ssm / %u attn", ssm, attn);
    printf("config: %u layers (%u ssm, %u attention incl. %u MTP), %u experts (%u used), vocab %u\n",
           c.n_layers, ssm, attn, c.mtp_layers, c.n_expert, c.n_expert_used, c.vocab);

    const lmq_gguf *both[] = { g1, g2 };
    CHECK(lmq_qwen4_check_tensors(&c, both, 2, msg, sizeof msg), "inventory: %s", msg);
    printf("inventory: %llu + %llu tensors match the expected set and shapes\n",
           (unsigned long long)g1->tensor_count, (unsigned long long)g2->tensor_count);

    /* missing shard: per_layer_token_embd lives in shard 2 */
    CHECK(!lmq_qwen4_check_tensors(&c, both, 1, msg, sizeof msg) && strstr(msg, "per_layer_token_embd.weight"),
          "missing shard not named: %s", msg);
    /* same shard twice: duplicate tensor */
    const lmq_gguf *twice[] = { g1, g1 };
    CHECK(!lmq_qwen4_check_tensors(&c, twice, 2, msg, sizeof msg) && strstr(msg, "more than one"), "duplicate: %s", msg);
    /* wrong shape */
    lmq_gguf_tensor *t = tn(g1, "blk.3.attn_q.weight");
    uint64_t keep = t->dims[1]; t->dims[1] = keep + 1;
    CHECK(!lmq_qwen4_check_tensors(&c, both, 2, msg, sizeof msg) && strstr(msg, "blk.3.attn_q.weight dim 1"), "shape: %s", msg);
    t->dims[1] = keep;
    /* unknown tensor */
    char saved[LMQ_GGUF_NAME_MAX]; t = tn(g1, "blk.5.ssm_a"); strcpy(saved, t->name); strcpy(t->name, "blk.5.mystery");
    CHECK(!lmq_qwen4_check_tensors(&c, both, 2, msg, sizeof msg) && strstr(msg, "blk.5.mystery"), "unknown: %s", msg);
    strcpy(t->name, saved);
    /* layer kind flipped: attention tensors now expected but absent */
    c.recurrent[0] = false;
    CHECK(!lmq_qwen4_check_tensors(&c, both, 2, msg, sizeof msg), "flipped layer kind accepted");
    c.recurrent[0] = true;
    CHECK(lmq_qwen4_check_tensors(&c, both, 2, msg, sizeof msg), "restore failed: %s", msg);

    /* metadata failures */
    lmq_qwen4_config bad;
    lmq_gguf_kv *k = kv(g1, "qwen4exp.expert_used_count"); uint64_t u = k->v.u; k->v.u = 300;
    CHECK(!lmq_qwen4_config_load(g1, fd1, &bad, msg, sizeof msg) && strstr(msg, "expert_used_count"), "used>count: %s", msg);
    k->v.u = u;
    k = kv(g1, "qwen4exp.block_count"); u = k->v.u; k->v.u = 40;
    CHECK(!lmq_qwen4_config_load(g1, fd1, &bad, msg, sizeof msg) && strstr(msg, "recurrent_layers"), "layer count vs array: %s", msg);
    k->v.u = u;
    k = kv(g1, "qwen4exp.ssm.state_size"); u = k->v.u; k->v.u = 0;
    CHECK(!lmq_qwen4_config_load(g1, fd1, &bad, msg, sizeof msg) && strstr(msg, "ssm.state_size"), "zero key: %s", msg);
    k->v.u = u;
    k = kv(g1, "general.architecture"); k->data_offset = g1->file_size; /* unreadable string */
    CHECK(!lmq_qwen4_config_load(g1, fd1, &bad, msg, sizeof msg), "unreadable architecture accepted");
    CHECK(lmq_qwen4_config_load(g2, fd2, &bad, msg, sizeof msg) == false && strstr(msg, "architecture"), "shard 2 has no metadata: %s", msg);

    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
