#include "qwen4.h"

#include <stdio.h>
#include <string.h>

#define FAIL(...) do { if (msg && msg_size) snprintf(msg, msg_size, __VA_ARGS__); return false; } while (0)

static bool u32(const lmq_gguf *g, const char *key, uint32_t *out, char *msg, size_t msg_size) {
    uint64_t v;
    if (!lmq_gguf_get_u64(g, key, &v) || v == 0 || v > UINT32_MAX) FAIL("metadata %s missing or invalid", key);
    *out = (uint32_t)v;
    return true;
}

static bool f32(const lmq_gguf *g, const char *key, float *out, char *msg, size_t msg_size) {
    double v;
    if (!lmq_gguf_get_f64(g, key, &v) || !(v > 0)) FAIL("metadata %s missing or invalid", key);
    *out = (float)v;
    return true;
}

bool lmq_qwen4_config_load(const lmq_gguf *g, int fd, lmq_qwen4_config *c, char *msg, size_t msg_size) {
    char arch[32];
    if (!lmq_gguf_get_string(g, fd, "general.architecture", arch, sizeof arch) || strcmp(arch, "qwen4exp"))
        FAIL("general.architecture is not qwen4exp");
    lmq_qwen4_config t;
    memset(&t, 0, sizeof t);
#define U(field, key) if (!u32(g, "qwen4exp." key, &t.field, msg, msg_size)) return false
    U(n_layers, "block_count"); U(n_embd, "embedding_length"); U(n_head, "attention.head_count");
    U(n_head_kv, "attention.head_count_kv"); U(key_len, "attention.key_length"); U(val_len, "attention.value_length");
    U(rope_dims, "rope.dimension_count"); U(n_expert, "expert_count"); U(n_expert_used, "expert_used_count");
    U(expert_ff, "expert_feed_forward_length"); U(shared_ff, "expert_shared_feed_forward_length");
    U(mtp_layers, "nextn_predict_layers"); U(ssm_conv, "ssm.conv_kernel"); U(ssm_state, "ssm.state_size");
    U(ssm_groups, "ssm.group_count"); U(ssm_rank, "ssm.time_step_rank"); U(ssm_inner, "ssm.inner_size");
    U(hc_count, "hyper_connection.count"); U(hc_low_rank, "hyper_connection.low_rank");
    U(idx_heads, "attention.indexer.head_count"); U(idx_key_len, "attention.indexer.key_length");
    U(idx_top_k, "attention.indexer.top_k"); U(ple_ngram, "ple.ngram_size");
    U(ple_heads_per_ngram, "ple.heads_per_ngram"); U(ple_conv, "ple.conv_kernel");
    U(ple_layer_dim, "embedding_length_per_layer_input"); U(ple_eos, "ple.eos_token_id");
    U(ple_image, "ple.image_token_id"); U(context_length, "context_length");
#undef U
    if (!f32(g, "qwen4exp.rope.freq_base", &t.rope_base, msg, msg_size) ||
        !f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", &t.rms_eps, msg, msg_size)) return false;
    if (t.n_layers > LMQ_QWEN4_MAX_LAYERS) FAIL("block_count %u exceeds %d", t.n_layers, LMQ_QWEN4_MAX_LAYERS);
    if (t.mtp_layers >= t.n_layers) FAIL("nextn_predict_layers %u not below block_count", t.mtp_layers);
    if (t.n_expert_used > t.n_expert) FAIL("expert_used_count exceeds expert_count");
    if (t.n_head % t.n_head_kv) FAIL("head_count not a multiple of head_count_kv");

    int64_t a[LMQ_QWEN4_MAX_LAYERS]; size_t n;
    if (lmq_gguf_get_int_array(g, fd, "qwen4exp.rope.dimension_sections", a, 4, &n) && n == 4) {
        for (int i = 0; i < 4; i++) { if (a[i] < 0 || a[i] > 64) FAIL("rope.dimension_sections[%d] out of range", i); t.rope_sections[i] = (uint32_t)a[i]; }
        if (t.rope_sections[3] != 0 || t.rope_sections[0] + t.rope_sections[1] + t.rope_sections[2] != t.rope_dims / 2) FAIL("unsupported rope.dimension_sections");
    }
    if (!lmq_gguf_get_int_array(g, fd, "qwen4exp.attention.recurrent_layers", a, LMQ_QWEN4_MAX_LAYERS, &n) || n != t.n_layers)
        FAIL("qwen4exp.attention.recurrent_layers missing or length != block_count");
    for (size_t i = 0; i < n; i++) t.recurrent[i] = a[i] != 0;
    if (!lmq_gguf_get_int_array(g, fd, "qwen4exp.attention.compress_ratios", a, LMQ_QWEN4_MAX_LAYERS, &n) || n != t.n_layers)
        FAIL("qwen4exp.attention.compress_ratios missing or length != block_count");
    for (size_t i = 0; i < n; i++) {
        if (a[i] < 0 || a[i] > UINT32_MAX) FAIL("compress_ratios[%zu] out of range", i);
        t.compress_ratio[i] = (uint32_t)a[i];
    }
    for (uint32_t i = t.n_layers - t.mtp_layers; i < t.n_layers; i++)
        if (t.recurrent[i]) FAIL("MTP layer %u is marked recurrent", i);
    if (!lmq_gguf_get_int_array(g, fd, "qwen4exp.ple.layers", a, 1, &n) || n != 1 || a[0] < 0 || a[0] >= (int64_t)t.n_layers)
        FAIL("qwen4exp.ple.layers must hold exactly one valid layer index");
    t.ple_layer = (uint32_t)a[0];
    if (!lmq_gguf_get_int_array(g, fd, "qwen4exp.ple.layer_multipliers", t.ple_multipliers, 3, &n) || n != 3)
        FAIL("qwen4exp.ple.layer_multipliers missing or not 3 values");
    size_t nh, nv;
    if (!lmq_gguf_get_int_array(g, fd, "qwen4exp.ple.head_offsets", t.ple_head_offsets, LMQ_QWEN4_PLE_HEADS, &nh) ||
        !lmq_gguf_get_int_array(g, fd, "qwen4exp.ple.head_vocab_sizes", t.ple_head_vocab, LMQ_QWEN4_PLE_HEADS, &nv) ||
        nh != nv || nh == 0 || nh != (size_t)t.ple_heads_per_ngram * 2)
        FAIL("PLE head offsets/vocab sizes missing or not 2 * heads_per_ngram long");
    t.ple_head_count = (uint32_t)nh;
    for (size_t i = 0; i < nh; i++)
        if (t.ple_head_offsets[i] < 0 || t.ple_head_vocab[i] <= 0) FAIL("PLE head %zu offset/vocab invalid", i);
    const lmq_gguf_kv *toks = lmq_gguf_kv_find(g, "tokenizer.ggml.tokens");
    if (!toks || toks->type != 9 || toks->count == 0 || toks->count > UINT32_MAX) FAIL("tokenizer.ggml.tokens missing");
    t.vocab = (uint32_t)toks->count;
    int64_t last = t.ple_head_offsets[nh - 1] + t.ple_head_vocab[nh - 1];
    /* Observed: the stored table is padded up to a multiple of 512 rows past the last head. */
    t.ple_rows = ((uint64_t)last + 511) / 512 * 512;
    *c = t;
    return true;
}

typedef struct { char name[LMQ_GGUF_NAME_MAX]; unsigned nd; uint64_t d[3]; unsigned seen; } want;

typedef struct { want *w; size_t n, cap; } wlist;

static bool add(wlist *l, const char *fmt, unsigned layer, unsigned nd, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (l->n == l->cap) return false;
    want *w = &l->w[l->n++];
    memset(w, 0, sizeof *w);
    if (strchr(fmt, '%')) snprintf(w->name, sizeof w->name, fmt, layer); else snprintf(w->name, sizeof w->name, "%s", fmt);
    w->nd = nd; w->d[0] = d0; w->d[1] = d1; w->d[2] = d2;
    return true;
}

bool lmq_qwen4_check_tensors(const lmq_qwen4_config *c, const lmq_gguf *const *files, size_t nfiles,
                             char *msg, size_t msg_size) {
    enum { CAP = 1024 };
    static want store[CAP];
    wlist l = { store, 0, CAP };
    const uint64_t E = c->n_embd, HC = (uint64_t)c->hc_count * c->n_embd;
    bool ok = true;
#define A(fmt, L, nd, d0, d1, d2) ok = ok && add(&l, fmt, L, nd, d0, d1, d2)
    A("token_embd.weight", 0, 2, E, c->vocab, 0);
    A("output.weight", 0, 2, E, c->vocab, 0);
    A("output_hc_up.weight", 0, 2, c->hc_low_rank, HC, 0);
    A("output_hc_down.weight", 0, 2, HC, c->hc_low_rank, 0);
    A("output_hc_norm.weight", 0, 1, HC, 0, 0);
    A("per_layer_token_embd.weight", 0, 2, c->ple_layer_dim, c->ple_rows, 0);
    for (unsigned i = 0; i < c->n_layers; i++) {
        bool mtp = i >= c->n_layers - c->mtp_layers;
        char f[LMQ_GGUF_NAME_MAX];
#define L(suffix, nd, d0, d1, d2) do { snprintf(f, sizeof f, "blk.%%u.%s", suffix); A(f, i, nd, d0, d1, d2); } while (0)
        L("ffn_gate_exps.weight", 3, E, c->expert_ff, c->n_expert);
        L("ffn_up_exps.weight", 3, E, c->expert_ff, c->n_expert);
        L("ffn_down_exps.weight", 3, c->expert_ff, E, c->n_expert);
        L("ffn_gate_inp.weight", 2, E, c->n_expert, 0);
        L("ffn_gate_shexp.weight", 2, E, c->shared_ff, 0);
        L("ffn_up_shexp.weight", 2, E, c->shared_ff, 0);
        L("ffn_down_shexp.weight", 2, c->shared_ff, E, 0);
        L("ffn_gate_inp_shexp.weight", 1, E, 0, 0);
        L("hc_attn_up.weight", 2, c->hc_low_rank, HC, 0);
        L("hc_attn_down_inject.weight", 2, HC, c->hc_low_rank + c->hc_count, 0);
        L("hc_attn_norm.weight", 1, HC, 0, 0);
        L("hc_ffn_up.weight", 2, c->hc_low_rank, HC, 0);
        L("hc_ffn_down_inject.weight", 2, HC, c->hc_low_rank + c->hc_count, 0);
        L("hc_ffn_norm.weight", 1, HC, 0, 0);
        if (c->recurrent[i]) {
            uint64_t conv_ch = 2ull * c->ssm_groups * c->ssm_state + c->ssm_inner; /* q, k, v channels */
            L("attn_qkv_gate.weight", 2, E, conv_ch + c->ssm_inner, 0); /* qkv + z gate */
            L("ssm_conv1d.weight", 2, c->ssm_conv, conv_ch, 0);
            L("ssm_beta_alpha.weight", 2, E, 2ull * c->ssm_rank, 0);
            L("ssm_a", 1, c->ssm_rank, 0, 0);
            L("ssm_dt.bias", 1, c->ssm_rank, 0, 0);
            L("ssm_norm.weight", 1, c->ssm_state, 0, 0);
            L("ssm_out.weight", 2, c->ssm_inner, E, 0);
        } else {
            uint64_t q = (uint64_t)c->n_head * c->key_len;
            L("attn_q.weight", 2, E, 2 * q, 0);
            L("attn_k.weight", 2, E, (uint64_t)c->n_head_kv * c->key_len, 0);
            L("attn_v.weight", 2, E, (uint64_t)c->n_head_kv * c->val_len, 0);
            L("attn_output.weight", 2, (uint64_t)c->n_head * c->val_len, E, 0);
            L("attn_q_norm.weight", 1, c->key_len, 0, 0);
            L("attn_k_norm.weight", 1, c->key_len, 0, 0);
            L("indexer.q_proj.weight", 2, E, (uint64_t)c->idx_heads * c->idx_key_len, 0);
            L("indexer.k_proj.weight", 2, E, c->idx_key_len, 0);
            L("indexer.q_norm.weight", 1, c->idx_key_len, 0, 0);
            L("indexer.k_norm.weight", 1, c->idx_key_len, 0, 0);
        }
        if (mtp) {
            L("nextn.eh_proj.weight", 2, 2ull * E, E, 0);
            L("nextn.enorm.weight", 1, E, 0, 0);
            L("nextn.hnorm.weight", 1, HC, 0, 0);
            L("nextn.hc_head_up.weight", 2, c->hc_low_rank, HC, 0);
            L("nextn.hc_head_down.weight", 2, HC, c->hc_low_rank, 0);
            L("nextn.hc_head_norm.weight", 1, HC, 0, 0);
        }
        if (i == c->ple_layer) {
            L("ple_conv1d.weight", 2, c->ple_conv, HC, 0);
            L("ple_key.weight", 2, E, HC, 0);
            L("ple_value.weight", 2, E, E, 0);
            L("ple_norm_conv.weight", 1, HC, 0, 0);
            L("ple_norm_key.weight", 1, HC, 0, 0);
            L("ple_norm_query.weight", 1, HC, 0, 0);
        }
#undef L
    }
#undef A
    if (!ok) FAIL("internal: expectation table overflow");

    size_t total = 0;
    for (size_t f = 0; f < nfiles; f++) {
        for (uint64_t i = 0; i < files[f]->tensor_count; i++) {
            const lmq_gguf_tensor *t = &files[f]->tensors[i];
            total++;
            want *w = NULL;
            for (size_t k = 0; k < l.n; k++) if (!strcmp(l.w[k].name, t->name)) { w = &l.w[k]; break; }
            if (!w) FAIL("unexpected tensor %s", t->name);
            if (++w->seen > 1) FAIL("tensor %s appears in more than one file", t->name);
            if (t->n_dims != w->nd) FAIL("tensor %s has %u dims, expected %u", t->name, t->n_dims, w->nd);
            for (unsigned d = 0; d < w->nd; d++) {
                if (t->dims[d] != w->d[d]) FAIL("tensor %s dim %u is %llu, expected %llu", t->name, d,
                                               (unsigned long long)t->dims[d], (unsigned long long)w->d[d]);
            }
        }
    }
    for (size_t k = 0; k < l.n; k++)
        if (!l.w[k].seen) FAIL("required tensor %s missing", l.w[k].name);
    (void)total;
    return true;
}
