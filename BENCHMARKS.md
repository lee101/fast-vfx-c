# Performance notes

## Pipeline contract

`fast-vfx-c` keeps decoded pixel planes on the GPU:

1. FFmpeg/libavcodec decodes into an `AV_PIX_FMT_CUDA` NV12 surface with NVDEC.
2. One fused CUDA kernel reads the decode surface and writes the quantized
   frame into an encoder-owned surface (both NV12 planes, 16 bytes per thread
   through a shared-memory LUT). Writing to a separate surface is required:
   H.264/HEVC decoders retain reference surfaces, so mutating the decode
   surface in place can corrupt later frames.
3. NVENC consumes that CUDA surface directly. Decode copy, kernel and NVENC
   input are ordered on one CUDA stream per session with no host sync per frame.
4. Long enough inputs are split into time ranges, each encoded by its own
   NVDEC→kernel→NVENC session (default 3) and muxed in order.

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

## Optimization pass — 2026-12-20

Host: NVIDIA GeForce RTX 5090 (32 GB), driver 595.112.07, CUDA 12.9, Ubuntu
24.04 FFmpeg 6.1.1 libraries. Shared machine; each cell is the median of 5
runs, alternating the old and new binary so background load hits both alike.
Wall time covers the whole job (probe, CUDA init, NVENC open, MP4 finalize).

### Where the time went

`FAST_VFX_PROFILE=1` on the old single-session path showed that the kernel and
NVDEC were never the limit:

| measurement (BBB 1080p, 600 frames) | time |
| --- | ---: |
| `ffmpeg` NVDEC decode only | 0.33 s (~1800 fps) |
| `ffmpeg` NVDEC + NVENC p7/hq/qres, no effect | 1.90 s |
| old fast-vfx-c (copy + 2 kernels + sync per frame) | 2.10 s |
| same, 4K: decode only / decode+encode / fast-vfx-c | 1.29 s / 7.29 s / 7.45 s |

So one NVENC session is the ceiling. Concurrent `ffmpeg` processes showed the
GPU has more encode capacity: 1080p aggregate was 1×: 314, 2×: 600, 3×: 720
and 4×: 790 fps. Things tried:

| change | result |
| --- | --- |
| fused copy+quantize kernel, no per-frame `cudaStreamSynchronize` | kept; small win, no longer on the critical path |
| split at input keyframes only | rejected; the test clips have 3–9 s GOPs, so chunks came out badly uneven |
| split anywhere, warm-up decode from the previous keyframe | kept; chunks balanced to ±2 frames |
| several chunks per session (finer balancing) | rejected; warm-up decode cost more than it recovered (K=1 best) |
| wait for all sessions before starting | rejected; NVENC opens are serialized (~0.2 s each at 4K), so sessions now start as soon as their own encoder opens |
| CUDA init overlapped with probing, contexts cached across predictions | kept; server warm request 0.48 s → 0.23 s on the 888×498 sample |
| separate decode/encode CUDA streams linked by events | rejected; blocking moved from NVDEC to NVENC, total unchanged |
| one CUDA context per session instead of shared primary context | rejected; no change |
| NVENC `surfaces` / `delay` tuning | rejected; within noise |
| 3 vs 4 vs 5 sessions | 3 is as fast as 4–5 at 1080p and best at 4K (default 3) |
| single session for short clips (estimated encode < 2 × 0.4 s) | kept; splitting a 6 s 888×498 clip was ~20% slower |

### Throughput (8 levels)

| input | encoder | before | after | speedup |
| --- | --- | ---: | ---: | ---: |
| 888×498, 191 frames | h264_nvenc | 372 fps | 364 fps | 1 session |
| 888×498, 191 frames | av1_nvenc | 404 fps | 393 fps | 1 session |
| BBB 1080p, 600 frames | h264_nvenc | 285 fps | 387 fps | 1.36× |
| BBB 1080p, 600 frames | av1_nvenc | 276 fps | 455 fps | 1.65× |
| Sintel trailer 1080p, 1253 frames | h264_nvenc | 319 fps | 531 fps | 1.67× |
| Sintel trailer 1080p, 1253 frames | av1_nvenc | 317 fps | 619 fps | 1.95× |
| BBB 2160p, 602 frames | h264_nvenc | 80 fps | 140 fps | 1.75× |
| BBB 2160p, 602 frames | av1_nvenc | 81 fps | 174 fps | 2.16× |

### Quality is unchanged

Encoder settings are identical (p7, tune hq, VBR CQ 19, qres multipass, no
B-frames). The one bitstream difference: each range starts with an IDR, and
the encoder no longer forces intra frames wherever the input had I-frames.
`tests/quality.sh` compares against the effect computed on the CPU (FFmpeg
`lutyuv` with the kernel's integer formula):

| input | encoder | PSNR mean before → after | worst frame before → after | kbps before → after |
| --- | --- | --- | --- | --- |
| 888×498 | h264 | 59.04 → 58.83 | 56.98 → 56.98 | 2626 → 2618 |
| 888×498 | av1 | 62.47 → 62.39 | 59.59 → 59.59 | 2830 → 2803 |
| BBB 1080p | h264 | 46.18 → 46.29 | 32.65 → 32.77 | 13317 → 13847 |
| BBB 1080p | av1 | 54.33 → 54.25 | 44.92 → 44.51 | 25566 → 25773 |
| Sintel 1080p | h264 | 61.52 → 61.38 | 40.08 → 40.08 | 8942 → 8887 |
| Sintel 1080p | av1 | 64.59 → 64.11 | 47.01 → 46.97 | 10718 → 10690 |
| BBB 2160p | h264 | 57.99 → 57.64 | 48.79 → 47.21 | 44565 → 43035 |
| BBB 2160p | av1 | 61.40 → 61.10 | 51.52 → 51.52 | 44681 → 43316 |

Frame counts and per-frame presentation timestamps are identical to the old
pipeline on every clip. Audio (AAC, AC-3) is remuxed as before.
`make kernel-test` checks the kernel exhaustively against a scalar reference
(every byte value, levels 2..256, odd widths/heights, unaligned rows).
