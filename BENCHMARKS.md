# Performance notes

## Pipeline contract

`fast-vfx-c` keeps decoded pixel planes on the GPU:

1. FFmpeg/libavcodec decodes into an `AV_PIX_FMT_CUDA` NV12 surface with NVDEC.
2. A pitched CUDA device-to-device copy moves the frame into an encoder-owned
   surface. This copy is required: H.264/HEVC decoders retain reference surfaces,
   so mutating the decode surface in place can corrupt later frames.
3. Two CUDA kernels quantize luma and interleaved chroma on the FFmpeg CUDA
   stream.
4. NVENC consumes that CUDA surface directly.

There is no RGB conversion, Torch tensor, NumPy array, raw-video pipe, or
device-to-host pixel copy. Container I/O and the final Cog base64 response are
necessarily host-side bytes; "zero CPU frame round-trips" is the precise claim.

## Local validation — 2026-08-13

Host: NVIDIA GeForce RTX 3090 Ti (24 GB), driver 575.57.08, CUDA 12.9,
FFmpeg 9.0.

| input | settings | measured wall throughput | result |
| --- | --- | ---: | --- |
| 888×498, 191 frames, 30 fps | 8 levels, H.264 NVENC | ~390–446 fps | 191/191 display frames |
| 1024×1024, 2 frames, 1 fps | 8 levels, H.264 NVENC | ~8–10 fps | 2/2 display frames |

The 3090 Ti does not contain an AV1 NVENC block. The implementation fails
clearly when `av1_nvenc` is selected on that card and the integration test then
exercises the identical surface path with H.264. Production AV1 requires Ada or
newer hardware such as RTX 4090, L40S, or RTX 5090.

The hosted AV1 demo was made from the verified CUDA-banded H.264 surface output,
then delivery-encoded with libaom because this validation host cannot run AV1
NVENC. That fallback is only for the static demo asset; the service itself never
silently substitutes a CPU encoder.

These are smoke-test measurements, not a cross-GPU benchmark. Decode format,
resolution, encoder preset, clock state, and source complexity all affect
throughput.
