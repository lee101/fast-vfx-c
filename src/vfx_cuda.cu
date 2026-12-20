#include "vfx_cuda.h"

#include <cuda.h>
#include <cuda_runtime.h>
extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}
#include <stdint.h>
#include <stdio.h>

/* One launch covers both NV12 planes: rows [0, height) are luma and rows
 * [height, height + chroma_height) are interleaved chroma. Each thread maps 16
 * bytes through a 256-entry shared-memory LUT, so the kernel is one coalesced
 * read of the decode surface and one coalesced write of the encoder surface. */
#define VFX_BLOCK_X 32
#define VFX_BLOCK_Y 8
#define VFX_BYTES_PER_THREAD 16

static __device__ __forceinline__ unsigned map4(const unsigned char *lut, unsigned word) {
    return (unsigned)lut[word & 0xffu] |
           ((unsigned)lut[(word >> 8) & 0xffu] << 8) |
           ((unsigned)lut[(word >> 16) & 0xffu] << 16) |
           ((unsigned)lut[word >> 24] << 24);
}

static __global__ void __launch_bounds__(VFX_BLOCK_X * VFX_BLOCK_Y)
quantize_nv12(vfx_nv12_planes planes, int levels) {
    __shared__ unsigned char lut[256];
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    const int intervals = levels - 1;
    for (int v = tid; v < 256; v += (int)(blockDim.x * blockDim.y)) {
        const int index = (v * intervals + 127) / 255;
        lut[v] = (unsigned char)((index * 255 + intervals / 2) / intervals);
    }
    __syncthreads();

    const int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x) * VFX_BYTES_PER_THREAD;
    if (row >= planes.height + planes.chroma_height || x >= planes.width) return;

    const unsigned char *src;
    unsigned char *dst;
    if (row < planes.height) {
        src = planes.src_y + (size_t)row * (size_t)planes.src_pitch_y;
        dst = planes.dst_y + (size_t)row * (size_t)planes.dst_pitch_y;
    } else {
        const int r = row - planes.height;
        src = planes.src_uv + (size_t)r * (size_t)planes.src_pitch_uv;
        dst = planes.dst_uv + (size_t)r * (size_t)planes.dst_pitch_uv;
    }
    src += x;
    dst += x;
    if (x + VFX_BYTES_PER_THREAD <= planes.width &&
        (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0) {
        uint4 v = *reinterpret_cast<const uint4 *>(src);
        v.x = map4(lut, v.x);
        v.y = map4(lut, v.y);
        v.z = map4(lut, v.z);
        v.w = map4(lut, v.w);
        *reinterpret_cast<uint4 *>(dst) = v;
    } else {
        const int end = min(VFX_BYTES_PER_THREAD, planes.width - x);
        for (int i = 0; i < end; ++i) dst[i] = lut[src[i]];
    }
}

static int set_cuda_error(char *error, size_t error_size,
                          const char *operation, cudaError_t status) {
    (void)snprintf(error, error_size, "%s: %s", operation,
                   cudaGetErrorString(status));
    return -1;
}

extern "C" int vfx_cuda_quantize_planes(const vfx_nv12_planes *planes, int levels,
                                         void *stream, char *error, size_t error_size) {
    if (planes == NULL || planes->width <= 0 || planes->height <= 0 ||
        planes->chroma_height < 0 || levels < 2 || levels > 256) {
        (void)snprintf(error, error_size, "invalid NV12 planes");
        return -1;
    }
    const dim3 block(VFX_BLOCK_X, VFX_BLOCK_Y);
    const unsigned threads_x =
        (unsigned)(planes->width + VFX_BYTES_PER_THREAD - 1) / VFX_BYTES_PER_THREAD;
    const dim3 grid((threads_x + block.x - 1) / block.x,
                    (unsigned)(planes->height + planes->chroma_height + (int)block.y - 1) /
                        block.y);
    quantize_nv12<<<grid, block, 0, (cudaStream_t)stream>>>(*planes, levels);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return set_cuda_error(error, error_size, "CUDA quantization launch", status);
    return 0;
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
    vfx_nv12_planes planes;
    int result;
    if (device_ref == NULL || destination == NULL || source == NULL ||
        source->data[0] == NULL || source->data[1] == NULL ||
        destination->data[0] == NULL || destination->data[1] == NULL) {
        (void)snprintf(error, error_size, "invalid CUDA frame");
        return -1;
    }
    device = (AVHWDeviceContext *)device_ref->data;
    cuda_device = (AVCUDADeviceContext *)device->hwctx;
    planes.src_y = source->data[0];
    planes.src_uv = source->data[1];
    planes.dst_y = destination->data[0];
    planes.dst_uv = destination->data[1];
    planes.src_pitch_y = source->linesize[0];
    planes.src_pitch_uv = source->linesize[1];
    planes.dst_pitch_y = destination->linesize[0];
    planes.dst_pitch_uv = destination->linesize[1];
    planes.width = (source->width + 1) & ~1; /* NV12 chroma rows are 2*ceil(w/2) bytes */
    planes.height = source->height;
    planes.chroma_height = (source->height + 1) / 2;
    if (cuCtxPushCurrent(cuda_device->cuda_ctx) != CUDA_SUCCESS) {
        (void)snprintf(error, error_size, "cannot activate FFmpeg CUDA context");
        return -1;
    }
    /* No host synchronization: NVDEC's surface copy, this kernel and NVENC's
     * input read are all ordered on the session's stream. (A separate decode
     * stream was measured: it only moves the wait from NVDEC to NVENC, which
     * is the bottleneck either way.) */
    result = vfx_cuda_quantize_planes(&planes, levels, cuda_device->stream,
                                      error, error_size);
    (void)cuCtxPopCurrent(&previous);
    return result;
}

typedef struct {
    CUdevice device;
    CUstream stream;
} DeviceOwner;

static void free_device(AVHWDeviceContext *device) {
    DeviceOwner *owner = (DeviceOwner *)device->user_opaque;
    AVCUDADeviceContext *cuda_device = (AVCUDADeviceContext *)device->hwctx;
    CUcontext previous = NULL;
    if (owner == NULL) return;
    if (owner->stream != NULL && cuCtxPushCurrent(cuda_device->cuda_ctx) == CUDA_SUCCESS) {
        (void)cuStreamDestroy(owner->stream);
        (void)cuCtxPopCurrent(&previous);
    }
    (void)cuDevicePrimaryCtxRelease(owner->device);
    delete owner;
    device->user_opaque = NULL;
}

extern "C" int vfx_cuda_device_create(AVBufferRef **device_out, int ordinal,
                                       char *error, size_t error_size) {
    CUdevice cu_device;
    CUcontext context = NULL;
    CUcontext previous = NULL;
    CUstream stream = NULL;
    AVBufferRef *ref;
    AVHWDeviceContext *device;
    AVCUDADeviceContext *cuda_device;
    DeviceOwner *owner;
    int status;
    *device_out = NULL;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&cu_device, ordinal) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, cu_device) != CUDA_SUCCESS) {
        (void)snprintf(error, error_size, "cannot open CUDA device %d", ordinal);
        return -1;
    }
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS ||
        cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        (void)cuCtxPopCurrent(&previous);
        (void)cuDevicePrimaryCtxRelease(cu_device);
        (void)snprintf(error, error_size, "cannot create CUDA stream");
        return -1;
    }
    (void)cuCtxPopCurrent(&previous);
    ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    owner = new DeviceOwner{cu_device, stream};
    if (ref == NULL) {
        (void)cuDevicePrimaryCtxRelease(cu_device);
        delete owner;
        (void)snprintf(error, error_size, "cannot allocate CUDA device context");
        return -1;
    }
    device = (AVHWDeviceContext *)ref->data;
    cuda_device = (AVCUDADeviceContext *)device->hwctx;
    cuda_device->cuda_ctx = context;
    cuda_device->stream = stream;
    device->user_opaque = owner;
    device->free = free_device;
    status = av_hwdevice_ctx_init(ref);
    if (status < 0) {
        av_buffer_unref(&ref);
        (void)snprintf(error, error_size, "cannot initialize CUDA device context");
        return -1;
    }
    *device_out = ref;
    return 0;
}

extern "C" int vfx_cuda_device_sync(AVBufferRef *device_ref, char *error, size_t error_size) {
    AVHWDeviceContext *device = (AVHWDeviceContext *)device_ref->data;
    AVCUDADeviceContext *cuda_device = (AVCUDADeviceContext *)device->hwctx;
    CUcontext previous = NULL;
    CUresult status;
    if (cuCtxPushCurrent(cuda_device->cuda_ctx) != CUDA_SUCCESS) {
        (void)snprintf(error, error_size, "cannot activate CUDA context");
        return -1;
    }
    status = cuStreamSynchronize(cuda_device->stream);
    (void)cuCtxPopCurrent(&previous);
    if (status != CUDA_SUCCESS) {
        const char *name = NULL;
        (void)cuGetErrorString(status, &name);
        (void)snprintf(error, error_size, "CUDA stream failed: %s", name ? name : "unknown");
        return -1;
    }
    return 0;
}
