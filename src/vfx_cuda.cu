#include "vfx_cuda.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <stdio.h>

static __global__ void quantize_plane(unsigned char *plane, int pitch,
                                      int width, int height, int levels) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || y >= height) return;
    unsigned char *pixel = plane + (size_t)y * (size_t)pitch + x;
    int intervals = levels - 1;
    int index = ((int)(*pixel) * intervals + 127) / 255;
    *pixel = (unsigned char)((index * 255 + intervals / 2) / intervals);
}

static int set_cuda_error(char *error, size_t error_size,
                          const char *operation, cudaError_t status) {
    (void)snprintf(error, error_size, "%s: %s", operation,
                   cudaGetErrorString(status));
    return -1;
}

extern "C" int vfx_cuda_copy_and_quantize_nv12(AVBufferRef *device_ref,
                                                 AVFrame *destination,
                                                 const AVFrame *source,
                                                 int levels,
                                                 char *error,
                                                 size_t error_size) {
    AVHWDeviceContext *device;
    AVCUDADeviceContext *cuda_device;
    CUcontext previous = NULL;
    cudaStream_t stream;
    cudaError_t status;
    dim3 block(32, 8);
    dim3 luma_grid((unsigned)(source->width + (int)block.x - 1) / block.x,
                   (unsigned)(source->height + (int)block.y - 1) / block.y);
    dim3 chroma_grid((unsigned)(source->width + (int)block.x - 1) / block.x,
                     (unsigned)(source->height / 2 + (int)block.y - 1) / block.y);
    if (device_ref == NULL || destination == NULL || source == NULL ||
        source->data[0] == NULL || source->data[1] == NULL ||
        destination->data[0] == NULL || destination->data[1] == NULL) {
        (void)snprintf(error, error_size, "invalid CUDA frame");
        return -1;
    }
    device = (AVHWDeviceContext *)device_ref->data;
    cuda_device = (AVCUDADeviceContext *)device->hwctx;
    if (cuCtxPushCurrent(cuda_device->cuda_ctx) != CUDA_SUCCESS) {
        (void)snprintf(error, error_size, "cannot activate FFmpeg CUDA context");
        return -1;
    }
    stream = (cudaStream_t)cuda_device->stream;
    status = cudaMemcpy2DAsync(destination->data[0], (size_t)destination->linesize[0],
                               source->data[0], (size_t)source->linesize[0],
                               (size_t)source->width, (size_t)source->height,
                               cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) {
        (void)cuCtxPopCurrent(&previous);
        return set_cuda_error(error, error_size, "CUDA luma copy", status);
    }
    status = cudaMemcpy2DAsync(destination->data[1], (size_t)destination->linesize[1],
                               source->data[1], (size_t)source->linesize[1],
                               (size_t)source->width, (size_t)source->height / 2,
                               cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) {
        (void)cuCtxPopCurrent(&previous);
        return set_cuda_error(error, error_size, "CUDA chroma copy", status);
    }
    quantize_plane<<<luma_grid, block, 0, stream>>>(destination->data[0],
                                                    destination->linesize[0],
                                                    source->width, source->height,
                                                    levels);
    quantize_plane<<<chroma_grid, block, 0, stream>>>(destination->data[1],
                                                      destination->linesize[1],
                                                      source->width, source->height / 2,
                                                      levels);
    status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    (void)cuCtxPopCurrent(&previous);
    if (status != cudaSuccess)
        return set_cuda_error(error, error_size, "CUDA quantization", status);
    return 0;
}
