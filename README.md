# fast-vfx-c

[![Deploy to app.nz](https://app.nz/deploy-button.svg)](https://app.nz/deploy?image=ghcr.io/lee101/fast-vfx-c:latest&name=fast-vfx-c&hardware=gpu-rtx4090&minVramGb=4)
[![container](https://github.com/lee101/fast-vfx-c/actions/workflows/container.yml/badge.svg)](https://github.com/lee101/fast-vfx-c/actions/workflows/container.yml)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An all-native rewrite of [lee101/FastVFX](https://github.com/lee101/FastVFX):
C17 control plane, CUDA-C frame kernel, FFmpeg libraries, NVDEC input and NVENC
output. There is no Python, PyTorch, OpenCV, NumPy, or raw RGB subprocess pipe.

The included effect reproduces the original colour-banding idea by quantizing
the NV12 luma and chroma bytes to 2–256 levels. It is deliberately small enough
to be a useful base for new CUDA video effects.

On an RTX 5090 it processes 1080p at **390–620 fps** and 4K at **140–175 fps**
end to end (decode → effect → encode, NVENC p7 quality preset), 1.4–2.2× the
previous single-session pipeline at the same quality. See [Performance](#performance).

## Demos

Every right-hand side below is real `fast-vfx-c` output (H.264 NVENC), shown
next to its input.

**Sintel, 5 levels** — sunset gradients collapse into flat poster shapes
([MP4](docs/media/sintel-dragon.mp4)):

![Sintel: input vs 5-level banding](docs/media/sintel-dragon.gif)

**Big Buck Bunny 4K, 4 levels** — chroma quantization turns soft pastels into
pop art. This 3840×2160 clip runs at ~140 fps ([MP4](docs/media/bbb-4k-pop.mp4)):

![Big Buck Bunny 4K: input vs 4-level banding](docs/media/bbb-4k-pop.gif)

**Big Buck Bunny, 6 levels** ([MP4](docs/media/bbb-meadow.mp4)):

![Big Buck Bunny meadow: input vs 6-level banding](docs/media/bbb-meadow.gif)

**Level sweep** — the same Sintel frame at 17, 9, 7, 5 and 3 levels:

![Sintel frame quantized to 17, 9, 7, 5 and 3 levels](docs/media/level-sweep.jpg)

Odd level counts keep neutral chroma (128) neutral, so blacks and greys stay
grey. Even counts shift it, tinting black bars and shadows (e.g. purple at 4,
6 or 8 levels): a stylistic choice, not a bug.

Demo footage: *Sintel* © Blender Foundation | durian.blender.org and *Big Buck
Bunny* © Blender Foundation | peach.blender.org, both
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

## One-click app.nz install

Click **Deploy to app.nz** above. It selects an RTX 4090 and deploys
`ghcr.io/lee101/fast-vfx-c:latest` as a scale-to-zero Cog endpoint. When the
container first starts, app.nz reads its native `/openapi.json` and generates
the video input/output interface.

The explicit install URL is:

```text
https://app.nz/deploy?image=ghcr.io/lee101/fast-vfx-c:latest&name=fast-vfx-c&hardware=gpu-rtx4090&minVramGb=4
```

The reviewed template route is also available in app.nz deployments that carry
the matching catalogue entry:

```text
https://app.nz/cogs?template=fast-vfx-c
```

## Try the result

Input: [sample MP4](https://appstatic.app.nz/cogs/fast-vfx-c/input.mp4)

Output: [8-level banding, AV1 MP4](https://appstatic.app.nz/cogs/fast-vfx-c/banding-8-level-av1.mp4)

```json
{
  "input": {
    "video": "https://appstatic.app.nz/cogs/fast-vfx-c/input.mp4",
    "num_levels": 8,
    "output_codec": "av1_nvenc"
  }
}
```

The generated app.nz form accepts a pasted URL, drag/drop, or browser upload.
It renders the returned `video/mp4` output inline.

## Architecture

```text
                  ┌─ session 0: demux → NVDEC → kernel → NVENC ─┐
input ─ planner ──┼─ session 1: demux → NVDEC → kernel → NVENC ─┼─ ordered mux → MP4
 (time ranges)    └─ session 2: demux → NVDEC → kernel → NVENC ─┘     (+ audio remux)
```

One NVENC session at the p7 quality preset is the bottleneck: NVDEC decodes and
the kernel runs several times faster than one session encodes. Current NVIDIA
GPUs have two or three NVENC engines, so the input is cut into time ranges and
encoded by concurrent sessions:

- **Planner.** Splits the video into equal time ranges. A range may start
  anywhere: its session seeks to a keyframe at or before the start and decodes,
  without encoding, up to it. Boundaries snap to a nearby keyframe to skip that
  warm-up. Short clips stay on one session because opening an NVENC session
  (~0.1–0.25 s, serialized inside libavcodec) would cost more than it saves.
- **Sessions.** Each worker thread owns a demuxer, an NVDEC decoder, a CUDA
  stream and an NVENC session. Each range starts with a forced IDR, so the
  ranges concatenate into one valid stream. Sessions start encoding as soon as
  their own NVENC is open.
- **Kernel.** One fused launch per frame reads the NVDEC surface and writes
  the encoder-owned surface for both NV12 planes. Each thread maps 16 bytes
  through a shared-memory LUT. The copy is still required, since decoders
  keep reference surfaces, but it is now the same pass as the effect. There is
  no per-frame host sync: decode copy, kernel and NVENC input are ordered on
  the session's stream.
- **Mux.** The main thread writes ranges in order as they finish and
  interleaves losslessly remuxed audio.

Pixel planes never enter system RAM. Non-seekable inputs and inputs without an
index use one sequential session. In server mode the CUDA contexts persist
across predictions, and URL inputs are downloaded first so they can be split.

## Cog-compatible native runtime

The reusable [`libappnz-cog`](include/appnz_cog.h) is a small C library that
generates the interfaces app.nz needs:

| endpoint | purpose |
| --- | --- |
| `GET /health-check` | Cog readiness contract |
| `GET /healthz` | simple container health |
| `GET /openapi.json` | typed app.nz input/output schema |
| `POST /predictions` | synchronous Cog prediction contract |

This is the Cog wire protocol in native C rather than a Python `BasePredictor`.
app.nz already runs arbitrary OCI images that implement this contract on port
5000.

## Run locally

An NVIDIA GPU and Container Toolkit are required:

```bash
docker run --rm --gpus all -p 5000:5000 \
  ghcr.io/lee101/fast-vfx-c:latest

curl http://localhost:5000/health-check

curl -sS http://localhost:5000/predictions \
  -H 'content-type: application/json' \
  -d '{"input":{"video":"https://appstatic.app.nz/cogs/fast-vfx-c/input.mp4","num_levels":8,"output_codec":"av1_nvenc"}}' \
  -o prediction.json
```

The prediction output is a `data:video/mp4;base64,...` URI so it survives
scale-to-zero without depending on a temporary pod URL.

For the native CLI:

```bash
make -j"$(nproc)"
build/fast-vfx-c process input.mp4 output.mp4 8 av1_nvenc
make test              # HTTP/JSON runtime unit tests (no GPU)
make kernel-test       # kernel vs scalar reference: all levels 2..256, odd sizes, unaligned rows
make integration-test  # frame count + PSNR vs CPU reference, sequential and chunked
make bench             # tests/bench.sh: 1 session vs default, median of 3
```

| env | effect |
| --- | --- |
| `FAST_VFX_SESSIONS=N` | concurrent NVENC sessions (default 3, max 8; `1` = sequential). Setting it also disables the short-clip heuristic |
| `FAST_VFX_CHUNKS_PER_SESSION=N` | time ranges per session (default 1) |
| `FAST_VFX_PROFILE=1` | per-stage and per-session timings on stderr |
| `FAST_VFX_TRACE=1` | per-frame and per-packet trace |

`tests/quality.sh INPUT OUTPUT LEVELS` reports PSNR of an output against the
same quantization done on the CPU with FFmpeg's `lutyuv`.

## Performance

RTX 5090, driver 595, FFmpeg 6.1, 8 levels, median of 5 alternating runs,
wall time including probe, CUDA init and MP4 finalize:

| input | encoder | before | now | speedup |
| --- | --- | ---: | ---: | ---: |
| 888×498, 6 s | av1_nvenc | 404 fps | 393 fps | 1 session (too short to split) |
| 1080p, 20 s | h264_nvenc | 285 fps | 387 fps | 1.36× |
| 1080p, 20 s | av1_nvenc | 276 fps | 455 fps | 1.65× |
| 1080p, 52 s | h264_nvenc | 319 fps | 531 fps | 1.67× |
| 1080p, 52 s | av1_nvenc | 317 fps | 619 fps | 1.95× |
| 2160p, 20 s | h264_nvenc | 80 fps | 140 fps | 1.75× |
| 2160p, 20 s | av1_nvenc | 81 fps | 174 fps | 2.16× |

Encoder settings are unchanged (p7, hq, VBR CQ 19, qres multipass, no B-frames).
Against a CPU reference of the effect, mean PSNR is within 0.5 dB of the old
pipeline, worst-frame PSNR is unchanged, bitrate is within ±4%, and frame
counts and timestamps are identical. Details in [BENCHMARKS.md](BENCHMARKS.md).

## Supported path

- 8-bit video that NVDEC exposes as NV12 (H.264 is the primary tested input)
- MP4 output via `av1_nvenc` or `h264_nvenc`
- compatible audio streams are remuxed without transcoding
- AV1 NVENC requires Ada or newer (RTX 4090/L40S/RTX 5090); H.264 NVENC works
  on older NVIDIA cards

10-bit/P010 kernels, GPU colourspace conversion, reusing NVENC sessions across
predictions, and durable object-store output are good follow-on contributions.

## License

MIT. Contributions and new CUDA effects are welcome.
