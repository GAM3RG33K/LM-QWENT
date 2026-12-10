#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "gguf.h"
#include "mtl.h"
#include "metal_src.h"

typedef struct { int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03; int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1, nr0; int16_t r2, r3; } kargs_mv;
typedef struct { int32_t nei0, nei1; uint64_t nbi1; int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02; int32_t ne10, ne11, ne12, ne13; uint64_t nb10, nb11, nb12; int32_t ne0, ne1; uint64_t nb1; int32_t nr0; } kargs_mv_id;

typedef struct { void *base; size_t len; id<MTLBuffer> buf; } region;
static region g_regions[8192];
static size_t g_nregions, g_bytes;
static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLLibrary> g_lib;
static int g_inited = -1;
static id<MTLCommandBuffer> g_last;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pso;

static void init_once(void) {
    if (g_inited != -1) return;
    g_inited = 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return;
        g_queue = [g_dev newCommandQueue];
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1"};
        o.languageVersion = MTLLanguageVersion3_1;
        NSError *err = nil;
        g_lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:lmq_metal_source] options:o error:&err];
        if (!g_lib) { NSLog(@"lmq metal: %@", err); return; }
        g_pso = [NSMutableDictionary new];
        g_inited = 1;
    }
}

uint64_t lmq_mtl_recommended_bytes(void) { return g_dev ? (uint64_t)g_dev.recommendedMaxWorkingSetSize : 0; }

bool lmq_mtl_available(void) { init_once(); return g_inited == 1; }

void *lmq_mtl_alloc(size_t bytes) {
    if (!lmq_mtl_available() || g_nregions >= 8192 || !bytes) return NULL;
    const size_t page = 16384, len = (bytes + page - 1) / page * page;
    void *p = NULL;
    if (posix_memalign(&p, page, len)) return NULL;
    memset(p, 0, len);
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { free(p); return NULL; }
    g_regions[g_nregions++] = (region){ p, len, b };
    g_bytes += len;
    return p;
}

void lmq_mtl_free(void *p) {
    for (size_t i = 0; i < g_nregions; i++) if (g_regions[i].base == p) {
        g_bytes -= g_regions[i].len; g_regions[i].buf = nil; free(p);
        g_regions[i] = g_regions[--g_nregions]; return;
    }
}

size_t lmq_mtl_allocated_bytes(void) { return g_bytes; }

static bool find(const void *p, size_t span, id<MTLBuffer> __strong *buf, size_t *off) {
    for (size_t i = 0; i < g_nregions; i++) {
        const char *b = g_regions[i].base;
        if ((const char *)p >= b && (const char *)p + span <= b + g_regions[i].len) { *buf = g_regions[i].buf; *off = (size_t)((const char *)p - b); return true; }
    }
    return false;
}

/* ---- kernel selection (mirrors ggml-metal-device.cpp) ---- */
typedef struct { const char *name; int nsg, nr0, nr0_split; size_t smem; bool by_sg; bool split_ok; } kinfo;

static bool kernel_info(uint32_t type, uint64_t cols, kinfo *k, bool *split) {
    *split = false;
    switch (type) {
    case 0: case 1: case 30: {
        int nsg = (int)((cols + 127) / 128); if (nsg > 4) nsg = 4;
        const char *n = type == 0 ? (cols % 4 ? "f32_f32" : "f32_f32_4") : type == 1 ? (cols % 4 ? "f16_f32" : "f16_f32_4") : (cols % 4 ? "bf16_f32" : "bf16_f32_4");
        *k = (kinfo){ n, nsg, 2, 2, 32 * 4 * 2, false, false }; return cols >= 32; }
    case 8:  *k = (kinfo){ "q8_0_f32", 4, 2, 2, 32 * 4 * 2, false, false }; return true;
    case 12: *k = (kinfo){ "q4_K_f32", 2, 2, 2, 0, true, false }; return true;
    case 13: *k = (kinfo){ "q5_K_f32", 2, 1, 1, 0, true, false }; return true;
    case 16: *k = (kinfo){ "iq2_xxs_f32", 2, 4, 8, 256 * 8 + 128, true, true }; break;
    case 17: *k = (kinfo){ "iq2_xs_f32", 2, 4, 8, 512 * 8 + 128, true, true }; break;
    case 2:  *k = (kinfo){ "q4_0_f32", 2, 4, 4, 0, true, false }; return true;
    case 14: *k = (kinfo){ "q6_K_f32", 2, 2, 2, 0, true, false }; return true;
    case 18: *k = (kinfo){ "iq3_xxs_f32", 2, 4, 8, 256 * 4 + 128, true, true }; break;
    case 21: *k = (kinfo){ "iq3_s_f32", 2, 4, 8, 512 * 4, true, true }; break;
    case 22: *k = (kinfo){ "iq2_s_f32", 2, 4, 8, 0, true, true }; break;
    case 23: *k = (kinfo){ "iq4_xs_f32", 2, 2, 2, 32 * 4, true, false }; return true;
    case 19: *k = (kinfo){ "iq1_s_f32", 2, 4, 8, 0, true, true }; break;
    case 29: *k = (kinfo){ "iq1_m_f32", 2, 4, 8, 0, true, true }; break;
    default: return false;
    }
    const uint64_t nb32 = cols / 32;
    if (nb32 < 32 && nb32 && (32 % nb32) == 0) { *split = true; k->nr0 = k->nr0_split; }
    return true;
}

/* bytes of one quantization block (ggml's nb00). Only the kernels that walk a row block by block read it (IQ4_NL, IQ4_XS divide the row stride by it); every other kernel gets 0 as before. */
static uint64_t block_bytes(uint32_t type) {
    if (type == 20) return lmq_gguf_row_bytes(type, 32);
    if (type == 23) return lmq_gguf_row_bytes(type, 256);
    return 0;
}

bool lmq_mtl_supports_mv(uint32_t t) { kinfo k; bool s; return kernel_info(t, 2048, &k, &s); }

typedef struct { const char *prefix; const char *name; int nsg; bool split; id<MTLComputePipelineState> ps; } pso_entry;
static pso_entry g_pso_cache[64]; static int g_npso;

static id<MTLComputePipelineState> pipeline(const char *prefix, const kinfo *k, bool split) {
    for (int i = 0; i < g_npso; i++) {
        const pso_entry *e = &g_pso_cache[i];
        if ((e->prefix == prefix || !strcmp(e->prefix, prefix)) && (e->name == k->name || !strcmp(e->name, k->name)) && e->nsg == k->nsg && e->split == split) return e->ps;
    }
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    short nsg = (short)k->nsg, nx = 0, one = 1; bool sp = split;
    [fc setConstantValue:&nsg type:MTLDataTypeShort atIndex:600];
    [fc setConstantValue:&nx type:MTLDataTypeShort atIndex:601];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:602];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:603];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:604];
    [fc setConstantValue:&sp type:MTLDataTypeBool atIndex:605];
    NSError *err = nil;
    id<MTLFunction> fn = [g_lib newFunctionWithName:[NSString stringWithFormat:@"%s%s", prefix, k->name] constantValues:fc error:&err];
    if (!fn) { NSLog(@"lmq metal: function %s%s: %@", prefix, k->name, err); return nil; }
    id<MTLComputePipelineState> ps = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps || g_npso >= 64) { NSLog(@"lmq metal: pipeline %s%s: %@", prefix, k->name, err); return nil; }
    g_pso_cache[g_npso++] = (pso_entry){ prefix, k->name, k->nsg, split, ps };
    return ps;
}

struct lmq_mtl_cmd { id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> enc; bool failed; int tag; };

static const char *mm_name(uint32_t type) {
    switch (type) {
    case 0: return "f32"; case 1: return "f16"; case 30: return "bf16"; case 8: return "q8_0"; case 12: return "q4_K"; case 13: return "q5_K";
    case 2: return "q4_0"; case 14: return "q6_K"; case 18: return "iq3_xxs"; case 21: return "iq3_s"; case 22: return "iq2_s"; case 23: return "iq4_xs";
    case 16: return "iq2_xxs"; case 17: return "iq2_xs"; case 19: return "iq1_s"; case 29: return "iq1_m"; default: return NULL;
    }
}
bool lmq_mtl_supports_mm(uint32_t t) { return mm_name(t) != NULL; }

typedef struct { char name[64]; bool bci, bco; id<MTLComputePipelineState> ps; } mm_entry;
static mm_entry g_mm[64]; static int g_nmm;

static id<MTLComputePipelineState> mm_pipeline(const char *kname, bool bci, bool bco) {
    for (int i = 0; i < g_nmm; i++) if (g_mm[i].bci == bci && g_mm[i].bco == bco && !strcmp(g_mm[i].name, kname)) return g_mm[i].ps;
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    short one = 1;
    [fc setConstantValue:&bci type:MTLDataTypeBool atIndex:700];
    [fc setConstantValue:&bco type:MTLDataTypeBool atIndex:701];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:702];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:703];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:704];
    [fc setConstantValue:&one type:MTLDataTypeShort atIndex:705];
    NSError *err = nil;
    id<MTLFunction> fn = [g_lib newFunctionWithName:[NSString stringWithUTF8String:kname] constantValues:fc error:&err];
    if (!fn) { NSLog(@"lmq metal: function %s: %@", kname, err); return nil; }
    id<MTLComputePipelineState> ps = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps || g_nmm >= 64) { NSLog(@"lmq metal: pipeline %s: %@", kname, err); return nil; }
    mm_entry *e = &g_mm[g_nmm++]; snprintf(e->name, sizeof e->name, "%s", kname); e->bci = bci; e->bco = bco; e->ps = ps;
    return ps;
}

typedef struct { int32_t ne00, ne02; uint64_t nb01, nb02, nb03; int32_t ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1; int16_t r2, r3; } kargs_mm;

static bool g_mm_exact = true;
void lmq_mtl_set_mm_exact(bool on) { g_mm_exact = on; }

bool lmq_mtl_enc_mm(lmq_mtl_cmd *c, uint32_t type, const void *w, uint64_t rows, uint64_t cols, const float *X, uint32_t n, float *Y, bool exact32) {
    exact32 = exact32 || g_mm_exact;
    const char *tn = mm_name(type);
    if (!c || !tn || !n) { if (c) c->failed = true; return false; }
    const size_t rb = lmq_gguf_row_bytes(type, cols);
    id<MTLBuffer> bw, bx, by; size_t ow, ox, oy;
    if (!rb || !find(w, rows * rb, &bw, &ow) || !find(X, (size_t)n * cols * 4, &bx, &ox) || !find(Y, (size_t)n * rows * 4, &by, &oy)) { c->failed = true; return false; }
    char kname[96]; snprintf(kname, sizeof kname, "kernel_mul_mm_%s_f32%s", tn, exact32 ? "_prec_f32" : "");
    const bool bci = cols % 32 != 0, bco = rows % 64 != 0 || n % 32 != 0;
    id<MTLComputePipelineState> ps = mm_pipeline(kname, bci, bco);
    if (!ps) { c->failed = true; return false; }
    kargs_mm a = { (int32_t)cols, 1, rb, rb * rows, rb * rows, 1, 4, cols * 4, cols * 4 * n, cols * 4 * n, (int32_t)rows, (int32_t)n, 1, 1 };
    [c->enc setComputePipelineState:ps];
    [c->enc setBytes:&a length:sizeof a atIndex:0];
    [c->enc setBuffer:bw offset:ow atIndex:1];
    [c->enc setBuffer:bx offset:ox atIndex:2];
    [c->enc setBuffer:by offset:oy atIndex:3];
    [c->enc setThreadgroupMemoryLength:(exact32 ? 12288 : (bco ? 8192 : 6144)) atIndex:0];
    [c->enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (rows + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return true;
}

typedef struct { const char *name; id<MTLComputePipelineState> ps; } plain_entry;
static plain_entry g_plain[48]; static int g_nplain;

static double g_gpu_sec[8]; static NSObject *g_lock;
void lmq_mtl_set_tag(lmq_mtl_cmd *c, int tag) { if (c) c->tag = tag & 7; }
double lmq_mtl_gpu_seconds(int tag) { @synchronized (g_lock) { return g_gpu_sec[tag & 7]; } }

lmq_mtl_cmd *lmq_mtl_begin(void) {
    if (!lmq_mtl_available()) return NULL;
    lmq_mtl_cmd *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->cb = [g_queue commandBuffer];
    c->enc = [c->cb computeCommandEncoder];
    return c;
}

bool lmq_mtl_enc_mv(lmq_mtl_cmd *c, uint32_t type, const void *w, uint64_t rows, uint64_t cols, const float *x, float *y) {
    kinfo k; bool split;
    if (!c || !kernel_info(type, cols, &k, &split)) { if (c) c->failed = true; return false; }
    const size_t rb = lmq_gguf_row_bytes(type, cols);
    id<MTLBuffer> bw, bx, by; size_t ow, ox, oy;
    if (!rb || !find(w, rows * rb, &bw, &ow) || !find(x, cols * 4, &bx, &ox) || !find(y, rows * 4, &by, &oy)) { c->failed = true; return false; }
    id<MTLComputePipelineState> ps = pipeline("kernel_mul_mv_", &k, split);
    if (!ps) { c->failed = true; return false; }
    kargs_mv a = { (int32_t)cols, (int32_t)rows, 1, block_bytes(type), rb, rb * rows, rb * rows, (int32_t)cols, 1, 1, 0, cols * 4, cols * 4, cols * 4, (int32_t)rows, 1, k.nr0, 1, 1 };
    [c->enc setComputePipelineState:ps];
    [c->enc setBytes:&a length:sizeof a atIndex:0];
    [c->enc setBuffer:bw offset:ow atIndex:1];
    [c->enc setBuffer:bx offset:ox atIndex:2];
    [c->enc setBuffer:by offset:oy atIndex:3];
    if (k.smem) [c->enc setThreadgroupMemoryLength:k.smem atIndex:0];
    const uint64_t div = k.by_sg ? (uint64_t)k.nr0 * k.nsg : (uint64_t)k.nr0;
    [c->enc dispatchThreadgroups:MTLSizeMake((rows + div - 1) / div, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, k.nsg, 1)];
    return true;
}

bool lmq_mtl_enc_mv_id(lmq_mtl_cmd *c, uint32_t type, const void *slab, uint64_t slot_bytes, uint64_t rows, uint64_t cols,
                       const int32_t *ids, uint32_t n_ids, const float *x, uint64_t x_stride, float *y) {
    kinfo k; bool split;
    if (!c || !n_ids || !kernel_info(type, cols, &k, &split)) { if (c) c->failed = true; return false; }
    const size_t rb = lmq_gguf_row_bytes(type, cols);
    id<MTLBuffer> bw, bx, by, bi; size_t ow, ox, oy, oi;
    if (!rb || !find(slab, slot_bytes, &bw, &ow) || !find(x, cols * 4 + (x_stride ? x_stride * 4 * (n_ids - 1) : 0), &bx, &ox) ||
        !find(y, (size_t)rows * 4 * n_ids, &by, &oy) || !find(ids, n_ids * 4, &bi, &oi)) { c->failed = true; return false; }
    id<MTLComputePipelineState> ps = pipeline("kernel_mul_mv_id_", &k, split);
    if (!ps) { c->failed = true; return false; }
    kargs_mv_id a = { (int32_t)n_ids, 1, n_ids * 4, (int32_t)cols, (int32_t)rows, 1, block_bytes(type), rb, slot_bytes, (int32_t)cols, x_stride ? (int32_t)n_ids : 1, 1, 1, 4, x_stride * 4, x_stride * 4 * (x_stride ? n_ids : 1), (int32_t)rows, 1, rows * 4, k.nr0 };
    [c->enc setComputePipelineState:ps];
    [c->enc setBytes:&a length:sizeof a atIndex:0];
    [c->enc setBuffer:bw offset:ow atIndex:1];
    [c->enc setBuffer:bx offset:ox atIndex:2];
    [c->enc setBuffer:by offset:oy atIndex:3];
    [c->enc setBuffer:bi offset:oi atIndex:4];
    if (k.smem) [c->enc setThreadgroupMemoryLength:k.smem atIndex:0];
    const uint64_t div = k.by_sg ? (uint64_t)k.nr0 * k.nsg : (uint64_t)k.nr0;
    [c->enc dispatchThreadgroups:MTLSizeMake((rows + div - 1) / div, 1, n_ids) threadsPerThreadgroup:MTLSizeMake(32, k.nsg, 1)];
    return true;
}

bool lmq_mtl_enc(lmq_mtl_cmd *c, const char *kernel, const void *params, size_t psize, const lmq_mtl_arg *bufs, int nbuf,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!c || nbuf > 12) return false;
    id<MTLComputePipelineState> ps = nil;
    for (int i = 0; i < g_nplain; i++) if (g_plain[i].name == kernel || !strcmp(g_plain[i].name, kernel)) { ps = g_plain[i].ps; break; }
    if (!ps) {
        NSError *err = nil;
        id<MTLFunction> fn = [g_lib newFunctionWithName:[NSString stringWithUTF8String:kernel]];
        if (!fn) { NSLog(@"lmq metal: no kernel %s", kernel); c->failed = true; return false; }
        ps = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) { NSLog(@"lmq metal: pipeline %s: %@", kernel, err); c->failed = true; return false; }
        if (g_nplain < 48) g_plain[g_nplain++] = (plain_entry){ strdup(kernel), ps };
    }
    [c->enc setComputePipelineState:ps];
    if (psize) [c->enc setBytes:params length:psize atIndex:0];
    for (int i = 0; i < nbuf; i++) {
        id<MTLBuffer> b; size_t off;
        if (!find(bufs[i].ptr, bufs[i].bytes, &b, &off)) { NSLog(@"lmq metal: %s argument %d is not GPU memory", kernel, i); c->failed = true; return false; }
        [c->enc setBuffer:b offset:off atIndex:(NSUInteger)(i + 1)];
    }
    [c->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return true;
}

bool lmq_mtl_commit(lmq_mtl_cmd *c, bool wait) {
    if (!c) return false;
    bool ok = !c->failed;
    [c->enc endEncoding];
    if (ok) {
        const int tag = c->tag;
        if (!g_lock) g_lock = [NSObject new];
        [c->cb addCompletedHandler:^(id<MTLCommandBuffer> cb) { @synchronized (g_lock) { g_gpu_sec[tag] += cb.GPUEndTime - cb.GPUStartTime; } }];
        [c->cb commit];
        g_last = c->cb;
        if (wait) { [c->cb waitUntilCompleted]; ok = c->cb.status == MTLCommandBufferStatusCompleted; }
    }
    c->cb = nil; c->enc = nil;
    free(c);
    return ok;
}

void lmq_mtl_sync(void) { if (g_last) [g_last waitUntilCompleted]; }
