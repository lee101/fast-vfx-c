#ifndef FAST_VFX_CUDA_H
#define FAST_VFX_CUDA_H

#include <stddef.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>

#ifdef __cplusplus
extern "C" {
#endif

int vfx_cuda_copy_and_quantize_nv12(AVBufferRef *device_ref,
                                    AVFrame *destination,
                                    const AVFrame *source,
                                    int levels,
                                    char *error,
                                    size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
