#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { Rows = 2048, Columns = 512 };

static const char *shader =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void project(device const char *weights [[buffer(0)]],\n"
    "                    device const float *scales [[buffer(1)]],\n"
    "                    device const float *input [[buffer(2)]],\n"
    "                    device float *output [[buffer(3)]],\n"
    "                    constant uint &nativeBF16 [[buffer(4)]],\n"
    "                    uint row [[thread_position_in_grid]]) {\n"
    "    float sum = 0;\n"
    "    if (nativeBF16) {\n"
    "        device const ushort *bf16 = (device const ushort *)weights;\n"
    "        for (uint col = 0; col < 512; ++col)\n"
    "            sum += as_type<float>(uint(bf16[row * 512 + col]) << 16) * input[col];\n"
    "    } else {\n"
    "        for (uint col = 0; col < 512; ++col)\n"
    "            sum += float(weights[row * 512 + col]) * input[col];\n"
    "        sum *= scales[row];\n"
    "    }\n"
    "    output[row] = sum;\n"
    "}\n";

int main(int argc, char **argv)
{
    @autoreleasepool {
        int nativeBF16 = argc == 3 && strcmp(argv[1], "--bf16") == 0;
        const char *path = nativeBF16 ? argv[2] : (argc == 2 ? argv[1] : NULL);
        if (!path) {
            fprintf(stderr, "usage: %s [--bf16] EXPERT_BF16\n", argv[0]);
            return 2;
        }
        NSUInteger expertBytes = Rows * Columns * sizeof(uint16_t);
        NSFileHandle *file = [NSFileHandle fileHandleForReadingAtPath:@(path)];
        NSData *raw = [file readDataUpToLength:expertBytes + 1 error:NULL];
        [file closeFile];
        if (raw.length != expertBytes) {
            fprintf(stderr, "Expected one 2048-by-512 BF16 expert\n");
            return 1;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSUInteger weightBytes = Rows * Columns * (nativeBF16 ? sizeof(uint16_t) : sizeof(int8_t));
        id<MTLBuffer> weights = [device newBufferWithLength:weightBytes options:0];
        id<MTLBuffer> scales = [device newBufferWithLength:Rows * sizeof(float) options:0];
        id<MTLBuffer> input = [device newBufferWithLength:Columns * sizeof(float) options:0];
        id<MTLBuffer> output = [device newBufferWithLength:Rows * sizeof(float) options:0];
        id<MTLBuffer> mode = [device newBufferWithLength:sizeof(uint32_t) options:0];
        if (!weights || !scales || !input || !output || !mode) {
            fprintf(stderr, "Metal shared buffer allocation failed\n");
            return 1;
        }

        const uint16_t *bits = raw.bytes;
        *(uint32_t *)mode.contents = nativeBF16 ? 1 : 0;
        int8_t *quantized = weights.contents;
        float *rowScales = scales.contents;
        float *vector = input.contents;
        double expected[Rows];
        for (int col = 0; col < Columns; ++col)
            vector[col] = (float)((col * 17) % 29 - 14) / 16.0f;

        if (nativeBF16) memcpy(weights.contents, raw.bytes, weightBytes);
        for (int row = 0; row < Rows; ++row) {
            float values[Columns];
            float peak = 0;
            for (int col = 0; col < Columns; ++col) {
                uint32_t word = (uint32_t)bits[row * Columns + col] << 16;
                memcpy(&values[col], &word, sizeof(word));
                if (!isfinite(values[col])) {
                    fprintf(stderr, "Non-finite BF16 weight in row %d\n", row);
                    return 1;
                }
                peak = fmaxf(peak, fabsf(values[col]));
            }

            float scale = peak > 0 ? peak / 127.0f : 1.0f;
            rowScales[row] = scale;
            expected[row] = 0;
            for (int col = 0; col < Columns; ++col) {
                if (nativeBF16) {
                    expected[row] += (double)values[col] * (double)vector[col];
                } else {
                    int8_t value = (int8_t)lroundf(values[col] / scale);
                    quantized[row * Columns + col] = value;
                    expected[row] += (double)value * scale * vector[col];
                }
            }
        }

        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(shader) options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"project"];
        id<MTLComputePipelineState> pipeline = function
            ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!pipeline || !encoder) {
            fprintf(stderr, "Metal projection setup failed: %s\n",
                    error.localizedDescription.UTF8String ?: "encoder unavailable");
            return 1;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:weights offset:0 atIndex:0];
        [encoder setBuffer:scales offset:0 atIndex:1];
        [encoder setBuffer:input offset:0 atIndex:2];
        [encoder setBuffer:output offset:0 atIndex:3];
        [encoder setBuffer:mode offset:0 atIndex:4];
        [encoder dispatchThreads:MTLSizeMake(Rows, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Metal projection dispatch failed\n");
            return 1;
        }
        const float *actual = output.contents;
        double maxError = 0;
        for (int row = 0; row < Rows; ++row) {
            double difference = fabs(actual[row] - expected[row]);
            if (!isfinite(actual[row]) || difference > 1e-5 + 1e-5 * fabs(expected[row])) {
                fprintf(stderr, "Projection mismatch at row %d: GPU %.9g CPU %.9g\n",
                        row, actual[row], expected[row]);
                return 1;
            }
            maxError = fmax(maxError, difference);
        }
        printf("%s: %d Qwen4 %s projection outputs passed; max absolute error %.9g\n",
               device.name.UTF8String, Rows, nativeBF16 ? "native BF16" : "int8", maxError);
    }
}
