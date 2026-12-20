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
    int sessions;  /* concurrent NVDEC->CUDA->NVENC sessions actually used */
    int chunks;    /* time ranges the video was split into */
} vfx_metrics;

/* NVDEC -> CUDA banding kernel -> NVENC. Decoded pixels never enter host RAM.
 *
 * Seekable inputs with a keyframe index are split into time ranges that are
 * encoded by up to FAST_VFX_SESSIONS (default 3) concurrent NVENC sessions,
 * each starting with an IDR, then muxed in order. Short clips use fewer
 * sessions unless FAST_VFX_SESSIONS is set. FAST_VFX_SESSIONS=1 forces the
 * sequential path. */
int vfx_process_video(const char *input, const char *output,
                      int levels, const char *encoder,
                      vfx_metrics *metrics, char *error, size_t error_size);

/* Copy a URL (http, https, ...) to a local file so it can be seeked in
 * parallel. Returns 0 on success. */
int vfx_fetch_to_file(const char *url, const char *path,
                      char *error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
