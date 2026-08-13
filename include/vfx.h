#ifndef FAST_VFX_H
#define FAST_VFX_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned long frames;
    double seconds;
    int width;
    int height;
} vfx_metrics;

/* NVDEC -> CUDA banding kernel -> NVENC. Decoded pixels never enter host RAM. */
int vfx_process_video(const char *input, const char *output,
                      int levels, const char *encoder,
                      vfx_metrics *metrics, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
