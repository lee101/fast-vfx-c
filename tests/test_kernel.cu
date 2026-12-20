/* Exhaustive check of the fused NV12 copy+quantize kernel against a scalar
 * reference: every byte value, every level count 2..256, odd widths, odd
 * heights and both the 16-byte vector path and the unaligned byte path. */
#include "vfx_cuda.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char reference(int value, int levels) {
    int intervals = levels - 1;
    int index = (value * intervals + 127) / 255;
    return (unsigned char)((index * 255 + intervals / 2) / intervals);
}

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t status_ = (call);                                      \
        if (status_ != cudaSuccess) {                                      \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(status_));                          \
            return 1;                                                      \
        }                                                                  \
    } while (0)

static int run_case(int width, int height, int src_offset, int dst_offset) {
    const int chroma_height = (height + 1) / 2;
    const int row_bytes = (width + 1) & ~1;
    const int pitch = ((row_bytes + 64 + 255) / 256) * 256;
    const size_t luma = (size_t)pitch * (size_t)height;
    const size_t chroma = (size_t)pitch * (size_t)chroma_height;
    const size_t total = luma + chroma + 64;
    unsigned char *host = (unsigned char *)malloc(total);
    unsigned char *out = (unsigned char *)malloc(total);
    unsigned char *src = NULL, *dst = NULL;
    char error[256];
    int failures = 0;
    for (size_t i = 0; i < total; ++i) host[i] = (unsigned char)((i * 2654435761u) >> 13);
    for (int v = 0; v < 256; ++v) host[src_offset + v % row_bytes + (size_t)(v / row_bytes) * pitch] = (unsigned char)v;
    CHECK(cudaMalloc(&src, total));
    CHECK(cudaMalloc(&dst, total));
    CHECK(cudaMemcpy(src, host, total, cudaMemcpyHostToDevice));
    for (int levels = 2; levels <= 256; ++levels) {
        vfx_nv12_planes planes;
        planes.src_y = src + src_offset;
        planes.src_uv = src + src_offset + luma;
        planes.dst_y = dst + dst_offset;
        planes.dst_uv = dst + dst_offset + luma;
        planes.src_pitch_y = planes.src_pitch_uv = pitch;
        planes.dst_pitch_y = planes.dst_pitch_uv = pitch;
        planes.width = row_bytes;
        planes.height = height;
        planes.chroma_height = chroma_height;
        CHECK(cudaMemset(dst, 0xAB, total));
        if (vfx_cuda_quantize_planes(&planes, levels, NULL, error, sizeof(error)) != 0) {
            fprintf(stderr, "launch: %s\n", error);
            return 1;
        }
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out, dst, total, cudaMemcpyDeviceToHost));
        for (int row = 0; row < height + chroma_height; ++row) {
            size_t base = (size_t)row * (size_t)pitch;
            for (int x = 0; x < pitch; ++x) {
                unsigned char got = out[dst_offset + base + x];
                unsigned char want = x < row_bytes ? reference(host[src_offset + base + x], levels) : 0xAB;
                if (got != want && failures++ < 5)
                    fprintf(stderr, "%dx%d levels=%d row=%d x=%d got=%d want=%d\n",
                            width, height, levels, row, x, got, want);
            }
        }
    }
    cudaFree(src);
    cudaFree(dst);
    free(host);
    free(out);
    return failures != 0;
}

int main(void) {
    static const int sizes[][2] = {{1920, 1080}, {888, 498}, {33, 17}, {1, 1}, {4095, 7}, {3840, 3}};
    static const int offsets[][2] = {{0, 0}, {1, 0}, {0, 3}, {16, 32}};
    int failed = 0;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
        for (size_t o = 0; o < sizeof(offsets) / sizeof(offsets[0]); ++o)
            failed |= run_case(sizes[s][0], sizes[s][1], offsets[o][0], offsets[o][1]);
    if (failed) {
        fprintf(stderr, "kernel test FAILED\n");
        return 1;
    }
    printf("kernel test passed: 255 level counts x 24 geometries\n");
    return 0;
}
