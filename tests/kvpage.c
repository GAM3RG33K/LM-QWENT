/* Paged attention cache: RAM and SSD-backed results must be bit-identical (dense and sparse
 * selection, f32 and half storage, pages read back after eviction), spill statistics, no file
 * left in the directory, a full disk reported and recoverable, and a damaged spill file reported. */
#include <dirent.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include "attn.h"
#include "iquant.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t rng = 0xFEEDBEEF12345ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static void fill(float *p, size_t n, double s) { for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * s); }

enum { E = 24, H = 4, KH = 2, D = 16, RD = 8, KP = 4, TOP = 3, IH = 2, ID = 8 };

static lmq_attn make(bool half, float **keep) {
    float *Wq = malloc((size_t)H * D * 2 * E * 4), *Wk = malloc((size_t)KH * D * E * 4), *Wv = malloc((size_t)KH * D * E * 4), *Wo = malloc((size_t)E * H * D * 4), *qn = malloc(D * 4), *kn = malloc(D * 4);
    float *Iq = malloc((size_t)IH * ID * E * 4), *Ik = malloc((size_t)ID * E * 4), *iqn = malloc(ID * 4), *ikn = malloc(ID * 4);
    fill(Wq, (size_t)H * D * 2 * E, 0.5); fill(Wk, (size_t)KH * D * E, 0.5); fill(Wv, (size_t)KH * D * E, 0.5); fill(Wo, (size_t)E * H * D, 0.5); fill(qn, D, 0.5); fill(kn, D, 0.5);
    fill(Iq, (size_t)IH * ID * E, 1.0); fill(Ik, (size_t)ID * E, 1.0); fill(iqn, ID, 0.5); fill(ikn, ID, 0.5);
    for (int i = 0; i < D; i++) { qn[i] += 1.0f; kn[i] += 1.0f; } for (int i = 0; i < ID; i++) { iqn[i] += 1.0f; ikn[i] += 1.0f; }
    float *all[] = { Wq, Wk, Wv, Wo, qn, kn, Iq, Ik, iqn, ikn }; memcpy(keep, all, sizeof all);
    return (lmq_attn){ E, H, KH, D, RD, 10000.0f, 1e-6f, { LMQ_TYPE_F32, (uint64_t)H * D * 2, E, (const uint8_t *)Wq }, { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wk },
                       { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wv }, { LMQ_TYPE_F32, E, (uint64_t)H * D, (const uint8_t *)Wo }, qn, kn,
                       KP, TOP, IH, ID, { LMQ_TYPE_F32, (uint64_t)IH * ID, E, (const uint8_t *)Iq }, { LMQ_TYPE_F32, ID, E, (const uint8_t *)Ik }, iqn, ikn, half, {0} };
}

static int files_in(const char *dir) { int n = 0; DIR *d = opendir(dir); struct dirent *e; while (d && (e = readdir(d))) if (e->d_name[0] != '.' || (strcmp(e->d_name, ".") && strcmp(e->d_name, ".."))) n++; if (d) closedir(d); return n; }

static float (*run(const lmq_attn *a, lmq_attn_cache *c, float (*x)[E], int T))[E] {
    float (*out)[E] = malloc(sizeof(float[E]) * (size_t)T);
    for (int t = 0; t < T; t++) if (!lmq_attn_forward(a, c, (uint32_t)t, x[t], out[t])) { printf("forward failed at %d\n", t); fails++; break; }
    return out;
}

int main(void) {
    signal(SIGXFSZ, SIG_IGN);
    const int T = 200;
    char dir[] = "/tmp/lmq-kvpage-XXXXXX"; if (!mkdtemp(dir)) return 2;
    float (*x)[E] = malloc(sizeof(float[E]) * T); for (int t = 0; t < T; t++) fill(x[t], E, 1.0);
    for (int half = 0; half < 2; half++) {
        float *keep[10]; lmq_attn a = make(half != 0, keep);
        lmq_attn_cache ram, ssd; lmq_attn_cache_opts o = { 8, 2, dir, false };
        CHECK(lmq_attn_cache_init(&a, &ram, 256) && lmq_attn_cache_init_ex(&a, &ssd, 256, &o), "cache init");
        CHECK(files_in(dir) == 0, "spill file left visible in the directory");
        float (*r1)[E] = run(&a, &ram, x, T), (*r2)[E] = run(&a, &ssd, x, T);
        CHECK(memcmp(r1, r2, sizeof(float[E]) * T) == 0, "%s: SSD-backed result differs from RAM", half ? "half" : "f32");
        CHECK(ssd.writes == (uint64_t)T / 8 && ssd.reads > 0 && ssd.resident <= 3, "spill statistics: %llu writes, %llu reads, %u resident", (unsigned long long)ssd.writes, (unsigned long long)ssd.reads, ssd.resident);
        CHECK(ram.writes == 0 && ram.reads == 0, "RAM cache touched the disk");
        size_t rb = lmq_attn_cache_bytes_ex(&a, 256, &o), full = lmq_attn_cache_bytes(&a, 256);
        CHECK(rb < full, "resident bytes %zu not below full %zu", rb, full);
        printf("%s storage: %d positions, 8-position pages, 2 resident: identical to RAM, %llu page writes, %llu page reads, ledger bytes %zu vs %zu\n", half ? "half" : "f32", T, (unsigned long long)ssd.writes, (unsigned long long)ssd.reads, rb, full);
        if (!half) {   /* half storage stays close to f32 */
            float *k2[10]; lmq_attn ah = make(true, k2); (void)ah;
        }
        free(r1); free(r2); lmq_attn_cache_free(&ram); lmq_attn_cache_free(&ssd);
        CHECK(files_in(dir) == 0, "files left after free");
        for (int i = 0; i < 10; i++) free(keep[i]);
    }
    /* half vs f32: close, not equal */
    { float *ka[10], *kb[10]; rng = 0xFEEDBEEF12345ull + 1; lmq_attn a32 = make(false, ka); rng = 0xFEEDBEEF12345ull + 1; lmq_attn a16 = make(true, kb);
      lmq_attn_cache c32, c16; lmq_attn_cache_init(&a32, &c32, 256); lmq_attn_cache_init(&a16, &c16, 256);
      float (*r32)[E] = run(&a32, &c32, x, 100), (*r16)[E] = run(&a16, &c16, x, 100); double mx = 1e-12, w = 0;
      for (int t = 0; t < 100; t++) for (int i = 0; i < E; i++) { if (fabs(r32[t][i]) > mx) mx = fabs(r32[t][i]); }
      for (int t = 0; t < 100; t++) for (int i = 0; i < E; i++) { double e = fabs((double)r32[t][i] - r16[t][i]) / mx; if (e > w) w = e; }
      CHECK(w > 0 && w < 5e-3, "half storage error %g not in (0, 5e-3)", w); printf("half vs f32 storage over 100 positions: worst error %.2g relative to max magnitude (the reference's default KV precision is half)\n", w);
      free(r32); free(r16); lmq_attn_cache_free(&c32); lmq_attn_cache_free(&c16); for (int i = 0; i < 10; i++) { free(ka[i]); free(kb[i]); } }

    /* full disk: writes fail, the call reports it, and repeating the call after space returns gives the same answers */
    { float *keep[10]; rng = 0xAB; lmq_attn a = make(false, keep); lmq_attn_cache ref, c; lmq_attn_cache_opts o = { 8, 2, dir, false };
      lmq_attn_cache_init(&a, &ref, 256); lmq_attn_cache_init_ex(&a, &c, 256, &o);
      float (*want)[E] = run(&a, &ref, x, 60);
      struct rlimit old, lim; getrlimit(RLIMIT_FSIZE, &old); lim = old; lim.rlim_cur = (rlim_t)c.page_bytes * 3;   /* room for three pages */
      setrlimit(RLIMIT_FSIZE, &lim);
      float out[E]; int failed_at = -1; float (*got)[E] = malloc(sizeof(float[E]) * 60);
      for (int t = 0; t < 60; t++) { if (!lmq_attn_forward(&a, &c, (uint32_t)t, x[t], got[t])) { failed_at = t; break; } }
      CHECK(failed_at >= 0, "no failure although the disk limit was reached");
      setrlimit(RLIMIT_FSIZE, &old);
      if (failed_at >= 0) {
          CHECK(lmq_attn_forward(&a, &c, (uint32_t)failed_at, x[failed_at], got[failed_at]), "retry after freeing space failed");
          for (int t = failed_at + 1; t < 60; t++) CHECK(lmq_attn_forward(&a, &c, (uint32_t)t, x[t], got[t]), "continue after recovery failed at %d", t);
          CHECK(memcmp(want, got, sizeof(float[E]) * 60) == 0, "results after recovering from a full disk differ from the uninterrupted run");
          printf("full disk: forward reported the failure at position %d, the retry succeeded and all 60 results equal the uninterrupted run\n", failed_at);
      }
      (void)out; free(want); free(got); lmq_attn_cache_free(&ref); lmq_attn_cache_free(&c); for (int i = 0; i < 10; i++) free(keep[i]); }

    /* damaged spill file: a page that cannot be read back is an error, not wrong numbers */
    { float *keep[10]; rng = 0xCD; lmq_attn a = make(false, keep); lmq_attn_cache c; lmq_attn_cache_opts o = { 8, 2, dir, false }; lmq_attn_cache_init_ex(&a, &c, 256, &o);
      float out[E]; for (int t = 0; t < 80; t++) if (!lmq_attn_forward(&a, &c, (uint32_t)t, x[t], out)) { fails++; printf("setup failed\n"); }
      if (ftruncate(c.kv.fd, 0) != 0) { fails++; }
      bool ok = lmq_attn_forward(&a, &c, 80, x[80], out);
      CHECK(!ok, "truncated spill file accepted");
      printf("truncated spill file: reported as a failure, no crash\n");
      lmq_attn_cache_free(&c); for (int i = 0; i < 10; i++) free(keep[i]); }
    CHECK(files_in(dir) == 0, "files left in the directory at the end");
    char cmd[100]; snprintf(cmd, sizeof cmd, "rm -rf %s", dir); if (system(cmd)) {}
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
