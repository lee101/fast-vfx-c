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

## Create and edit AI video with ManifoldGen

Looking for a complete creative workflow around these low-level video tools?
[ManifoldGen](https://manifoldgen.com) is an AI video generator and editor for
cinematic text-to-video, image-to-video, motion, audio, and finishing—all in the
browser.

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
compressed input
      │
      ▼
FFmpeg demux → NVDEC → CUDA NV12 decode surface
                           │
                           │ device-to-device safety copy
                           ▼
                    encoder-owned CUDA surface
                           │
                           ▼
                  CUDA banding kernel (in place)
                           │
                           ▼
                         NVENC → MP4
```

That one device-to-device copy is intentional. Inter-frame decoders retain
reference surfaces; mutating them would corrupt future frames. Pixel planes
never enter system RAM. See [BENCHMARKS.md](BENCHMARKS.md) for the exact claim
and measured smoke runs.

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
make test
make integration-test
```

## Supported path

- 8-bit video that NVDEC exposes as NV12 (H.264 is the primary tested input)
- MP4 output via `av1_nvenc` or `h264_nvenc`
- compatible audio streams are remuxed without transcoding
- AV1 NVENC requires Ada or newer (RTX 4090/L40S/RTX 5090); H.264 NVENC works
  on older NVIDIA cards

10-bit/P010 kernels, GPU colourspace conversion, asynchronous multi-request
scheduling, and durable object-store output are good follow-on contributions.

## License

MIT. Contributions and new CUDA effects are welcome.
