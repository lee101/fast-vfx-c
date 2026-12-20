#ifndef FAST_VFX_CUDA_H
#define FAST_VFX_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#include <libavutil/buffer.h>
#include <libavutil/frame.h>

typedef struct {
    const unsigned char *src_y;
    const unsigned char *src_uv;
    unsigned char *dst_y;
    unsigned char *dst_uv;
    int src_pitch_y;
    int src_pitch_uv;
    int dst_pitch_y;
    int dst_pitch_uv;
    int width;          /* bytes per row; identical for both NV12 planes */
    int height;         /* luma rows */
    int chroma_height;  /* interleaved UV rows, normally (height + 1) / 2 */
} vfx_nv12_planes;

/* Launch the fused copy+quantize kernel on raw device pointers. Asynchronous:
 * the caller orders it on `stream` (a CUstream / cudaStream_t). */
int vfx_cuda_quantize_planes(const vfx_nv12_planes *planes, int levels,
                             void *stream, char *error, size_t error_size);

/* Quantize `source` (an NVDEC surface) into `destination` (an encoder-owned
 * surface) on the device context's stream. Never synchronizes the host. */
int vfx_cuda_copy_and_quantize_nv12(AVBufferRef *device_ref,
                                    AVFrame *destination,
                                    const AVFrame *source,
                                    int levels,
                                    char *error,
                                    size_t error_size);

/* FFmpeg CUDA device on the primary context with its own non-blocking stream,
 * so concurrent decode/encode sessions never serialize on the legacy stream. */
int vfx_cuda_device_create(AVBufferRef **device_out, int ordinal,
                           char *error, size_t error_size);
int vfx_cuda_device_sync(AVBufferRef *device_ref, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
