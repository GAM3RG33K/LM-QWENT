#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach.h>
#include "budget.h"
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <unistd.h>

static int report_task_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 (task_info_t)&info, &count);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "task_info failed: %s (%d)\n",
                mach_error_string(kr), kr);
        return 0;
    }
    printf("task_physical_footprint_current_bytes=%llu\n",
           (unsigned long long)info.phys_footprint);
    printf("task_physical_footprint_peak_bytes=%llu\n",
           (unsigned long long)info.ledger_phys_footprint_peak);
    return 1;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            fprintf(stderr, "No default Metal device available\n");
            return 1;
        }

        const NSUInteger elementCount = 64;
        const NSUInteger bufferSize = elementCount * sizeof(uint32_t);
        long pageSizeValue = sysconf(_SC_PAGESIZE);
        if (pageSizeValue <= 0) {
            fprintf(stderr, "Failed to determine system page size\n");
            return 1;
        }
        uint64_t pageSize = (uint64_t)pageSizeValue;
        if ((uint64_t)bufferSize > UINT64_MAX - (pageSize - 1)) {
            fprintf(stderr, "Shared buffer page-rounding overflow\n");
            return 1;
        }
        uint64_t reservedBytes = (((uint64_t)bufferSize + pageSize - 1) / pageSize) * pageSize;
        lmq_budget budget;
        if (!lmq_budget_init(&budget, 0) || !lmq_budget_reserve(&budget, reservedBytes)) {
            fprintf(stderr, "Shared buffer admission refused (%llu bytes)\n",
                    (unsigned long long)reservedBytes);
            return 1;
        }
        id<MTLBuffer> buffer = [device newBufferWithLength:bufferSize
                                                   options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            fprintf(stderr, "Failed to allocate %lu-byte shared buffer\n",
                    (unsigned long)bufferSize);
            (void)lmq_budget_release(&budget, reservedBytes);
            return 1;
        }
        uint32_t *values = (uint32_t *)buffer.contents;
        for (NSUInteger i = 0; i < elementCount; ++i) {
            values[i] = 0;
        }

        NSString *source = @"#include <metal_stdlib>\n"
                           "using namespace metal;\n"
                           "kernel void probe_kernel(device uint *values [[buffer(0)]], "
                           "uint index [[thread_position_in_grid]]) { "
                           "values[index] = index + 17u; }\n";
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                      options:nil
                                                        error:&error];
        if (library == nil) {
            fprintf(stderr, "Metal shader compilation failed: %s\n",
                    error.localizedDescription.UTF8String ?: "unknown error");
            return 1;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"probe_kernel"];
        if (function == nil) {
            fprintf(stderr, "Metal function lookup failed\n");
            return 1;
        }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            fprintf(stderr, "Metal pipeline creation failed: %s\n",
                    error.localizedDescription.UTF8String ?: "unknown error");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            fprintf(stderr, "Metal command queue creation failed\n");
            return 1;
        }
        id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
        if (commandBuffer == nil || encoder == nil) {
            fprintf(stderr, "Metal command encoding setup failed\n");
            return 1;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        NSUInteger width = pipeline.maxTotalThreadsPerThreadgroup;
        if (width > elementCount) width = elementCount;
        if (width == 0) {
            fprintf(stderr, "Metal pipeline reports zero threads per threadgroup\n");
            return 1;
        }
        [encoder dispatchThreads:MTLSizeMake(elementCount, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        if (commandBuffer.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "Metal command failed: %s\n",
                    commandBuffer.error.localizedDescription.UTF8String ?: "unknown error");
            return 1;
        }
        for (NSUInteger i = 0; i < elementCount; ++i) {
            uint32_t expected = (uint32_t)i + 17u;
            if (values[i] != expected) {
                fprintf(stderr, "CPU verification failed at %lu: got %u, expected %u\n",
                        (unsigned long)i, values[i], expected);
                return 1;
            }
        }

        printf("metal_device=%s\n", device.name.UTF8String ?: "unknown");
        printf("shared_buffer_bytes=%lu\n", (unsigned long)bufferSize);
        printf("shared_buffer_reserved_page_rounded_bytes=%llu\n",
               (unsigned long long)reservedBytes);
        printf("metal_buffer_allocated_bytes=%lu\n", (unsigned long)buffer.allocatedSize);
        printf("engine_ledger_reserved_bytes=%llu\n",
               (unsigned long long)budget.reserved_bytes);
        printf("engine_ledger_high_water_bytes=%llu\n",
               (unsigned long long)budget.high_water_bytes);
        printf("threadgroup_memory_max_bytes=%lu\n",
               (unsigned long)device.maxThreadgroupMemoryLength);
        printf("dispatch_threads=%lu\n", (unsigned long)elementCount);
        printf("cpu_verification=passed\n");
        if (!report_task_footprint()) return 1;
        return 0;
    }
}
