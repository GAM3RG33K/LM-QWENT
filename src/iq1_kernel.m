/* GPU matvec over IQ1_S / IQ1_M rows, checked against the CPU dequantizer
 * (itself bit-exact against ggml). Reads only the sampled rows of each tensor.
 * Usage: lmq-iq1-gpu GGUF [rows_per_tensor] */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "gguf.h"
#include "iq1_grid.h"
#include "iquant.h"

static const char *shader =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Args { uint cols; uint type; uint rowBytes; };\n"
    "static inline ushort rd16(device const uchar *p) { return ushort(p[0]) | (ushort(p[1]) << 8); }\n"
    "kernel void iq1_matvec(device const uchar *w [[buffer(0)]],\n"
    "                       device const ulong *grid [[buffer(1)]],\n"
    "                       device const float *x [[buffer(2)]],\n"
    "                       device float *y [[buffer(3)]],\n"
    "                       constant Args &a [[buffer(4)]],\n"
    "                       uint row [[thread_position_in_grid]]) {\n"
    "    device const uchar *r = w + ulong(row) * a.rowBytes;\n"
    "    uint bb = a.type == 19 ? 50 : 56;\n"
    "    float sum = 0;\n"
    "    for (uint blk = 0; blk < a.cols / 256; ++blk) {\n"
    "        device const uchar *b = r + blk * bb;\n"
    "        device const float *xb = x + blk * 256;\n"
    "        if (a.type == 19) {\n"
    "            float d = float(as_type<half>(rd16(b)));\n"
    "            for (uint ib = 0; ib < 8; ++ib) {\n"
    "                ushort h = rd16(b + 34 + 2 * ib);\n"
    "                float dl = d * float(2 * ((h >> 12) & 7) + 1);\n"
    "                float delta = (h & 0x8000) ? -0.125f : 0.125f;\n"
    "                for (uint l = 0; l < 4; ++l) {\n"
    "                    ulong g = grid[b[2 + ib * 4 + l] | (((h >> (3 * l)) & 7) << 8)];\n"
    "                    for (uint j = 0; j < 8; ++j)\n"
    "                        sum += dl * (float(char(g >> (8 * j))) + delta) * xb[ib * 32 + l * 8 + j];\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            ushort s0 = rd16(b + 48), s1 = rd16(b + 50), s2 = rd16(b + 52), s3 = rd16(b + 54);\n"
    "            ushort sc[4] = { s0, s1, s2, s3 };\n"
    "            ushort sb = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);\n"
    "            float d = float(as_type<half>(sb));\n"
    "            for (uint ib = 0; ib < 8; ++ib) {\n"
    "                device const uchar *qs = b + ib * 4;\n"
    "                device const uchar *qh = b + 32 + ib * 2;\n"
    "                float dl1 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);\n"
    "                float dl2 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);\n"
    "                uint idx[4] = { qs[0] | ((uint(qh[0]) << 8) & 0x700), qs[1] | ((uint(qh[0]) << 4) & 0x700),\n"
    "                                qs[2] | ((uint(qh[1]) << 8) & 0x700), qs[3] | ((uint(qh[1]) << 4) & 0x700) };\n"
    "                float dt[4] = { (qh[0] & 0x08) ? -0.125f : 0.125f, (qh[0] & 0x80) ? -0.125f : 0.125f,\n"
    "                                (qh[1] & 0x08) ? -0.125f : 0.125f, (qh[1] & 0x80) ? -0.125f : 0.125f };\n"
    "                for (uint l = 0; l < 4; ++l) {\n"
    "                    ulong g = grid[idx[l]];\n"
    "                    float dl = l < 2 ? dl1 : dl2;\n"
    "                    for (uint j = 0; j < 8; ++j)\n"
    "                        sum += dl * (float(char(g >> (8 * j))) + dt[l]) * xb[ib * 32 + l * 8 + j];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    y[row] = sum;\n"
    "}\n";

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: %s GGUF [rows]\n", argv[0]); return 2; }
        uint32_t want = argc > 2 ? (uint32_t)atoi(argv[2]) : 64;
        if (want == 0 || want > 4096) { fprintf(stderr, "rows must be 1..4096\n"); return 2; }
        int fd = open(argv[1], O_RDONLY);
        const char *perr = NULL;
        lmq_gguf *g = fd >= 0 ? lmq_gguf_open_fd(fd, &perr) : NULL;
        if (!g) { fprintf(stderr, "gguf open failed: %s\n", perr ?: "open"); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(shader) options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"iq1_matvec"];
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!pso) { fprintf(stderr, "pipeline failed: %s\n", error.localizedDescription.UTF8String); return 1; }
        id<MTLBuffer> grid = [dev newBufferWithBytes:lmq_iq1s_grid length:sizeof lmq_iq1s_grid options:0];

        int checked = 0; double worst = 0; int seenType[2] = {0, 0};
        for (uint64_t i = 0; i < g->tensor_count; i++) {
            const lmq_gguf_tensor *t = &g->tensors[i];
            if (t->type != LMQ_TYPE_IQ1_S && t->type != LMQ_TYPE_IQ1_M) continue;
            if (seenType[t->type == LMQ_TYPE_IQ1_M] >= 3) continue; /* three tensors per codec */
            seenType[t->type == LMQ_TYPE_IQ1_M]++;
            uint32_t cols = (uint32_t)t->dims[0];
            uint64_t total = t->nbytes / lmq_gguf_row_bytes(t->type, cols);
            uint32_t rows = want < total ? want : (uint32_t)total;
            uint32_t rb = (uint32_t)lmq_gguf_row_bytes(t->type, cols);
            id<MTLBuffer> w = [dev newBufferWithLength:(NSUInteger)rows * rb options:0];
            id<MTLBuffer> x = [dev newBufferWithLength:cols * 4 options:0];
            id<MTLBuffer> y = [dev newBufferWithLength:rows * 4 options:0];
            /* rows taken from the end of the tensor: last expert slice boundary */
            uint64_t first = total - rows;
            if (pread(fd, w.contents, (size_t)rows * rb, (off_t)(t->abs_offset + first * rb)) != (ssize_t)rows * rb) return 1;
            float *xv = x.contents;
            for (uint32_t c = 0; c < cols; c++) xv[c] = (float)((int)((c * 17) % 29) - 14) / 16.0f;
            struct { uint32_t cols, type, rowBytes; } args = { cols, t->type, rb };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:grid offset:0 atIndex:1];
            [e setBuffer:x offset:0 atIndex:2]; [e setBuffer:y offset:0 atIndex:3];
            [e setBytes:&args length:sizeof args atIndex:4];
            [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(rows, pso.threadExecutionWidth), 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "dispatch failed on %s\n", t->name); return 1; }
            float *deq = malloc(cols * 4);
            const float *yv = y.contents;
            for (uint32_t r = 0; r < rows; r++) {
                if (!lmq_dequant_row(t->type, (char *)w.contents + (size_t)r * rb, rb, deq, cols)) return 1;
                double ref = 0, mag = 0;
                for (uint32_t c = 0; c < cols; c++) { ref += (double)deq[c] * xv[c]; mag += fabs((double)deq[c] * xv[c]); }
                double err = fabs(yv[r] - ref);
                if (!isfinite(yv[r]) || err > 1e-5 * mag + 1e-6) {
                    fprintf(stderr, "mismatch %s row %llu: GPU %.9g CPU %.9g\n", t->name, (unsigned long long)(first + r), yv[r], ref);
                    return 1;
                }
                worst = fmax(worst, mag > 0 ? err / mag : 0);
            }
            free(deq);
            checked += rows;
            printf("  %s type %u cols %u rows %u ok\n", t->name, t->type, cols, rows);
        }
        if (!seenType[0] || !seenType[1]) { fprintf(stderr, "missing codec coverage\n"); return 1; }
        printf("%s: %d IQ1_S/IQ1_M rows passed; max relative error %.3g\n", dev.name.UTF8String, checked, worst);
    }
}
