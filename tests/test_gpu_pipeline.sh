#!/usr/bin/env bash
# End-to-end GPU check: frame count, codec, and PSNR against a CPU reference of
# the effect, for both the sequential and the chunk-parallel pipeline.
set -euo pipefail

input="${1:-../FastVFX/replicate/input.mp4}"
output="${2:-build/test-output.mp4}"
encoder="${TEST_ENCODER:-av1_nvenc}"
expected="${encoder%_nvenc}"
min_psnr="${MIN_PSNR:-35}"

if ! build/fast-vfx-c process "$input" "$output" 8 "$encoder"; then
  if test "$encoder" != "av1_nvenc"; then
    exit 1
  fi
  echo "AV1 NVENC unavailable on this GPU; exercising the same GPU pipeline with H.264" >&2
  encoder="h264_nvenc"
  expected="h264"
fi

input_frames="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nw=1:nk=1 "$input")"
# Sessions=1 is the sequential path; 2 sessions x 3 chunks forces chunk
# seams, warm-up decode, and a forced IDR inside one NVENC session.
for mode in "1 1" "3 1" "2 3"; do
  set -- $mode
  FAST_VFX_SESSIONS="$1" FAST_VFX_CHUNKS_PER_SESSION="$2" \
    build/fast-vfx-c process "$input" "$output" 8 "$encoder"
  codec="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of default=nw=1:nk=1 "$output")"
  quality="$(tests/quality.sh "$input" "$output" 8)"
  psnr_min="$(sed -n 's/.*psnr_min=\([0-9.]*\).*/\1/p' <<<"$quality")"
  test "$codec" = "$expected"
  grep -q "frames=$input_frames/$input_frames" <<<"$quality" || { echo "frame count mismatch: $quality" >&2; exit 1; }
  awk -v p="$psnr_min" -v m="$min_psnr" 'BEGIN { exit !(p >= m) }' || { echo "quality too low: $quality" >&2; exit 1; }
  printf 'GPU integration passed: sessions=%s chunks/session=%s codec=%s %s\n' "$1" "$2" "$codec" "$quality"
done
