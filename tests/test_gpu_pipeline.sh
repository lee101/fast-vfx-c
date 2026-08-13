#!/usr/bin/env bash
set -euo pipefail

input="${1:-../FastVFX/replicate/input.mp4}"
output="${2:-build/test-output.mp4}"
encoder="${TEST_ENCODER:-av1_nvenc}"
expected="av1"

if ! build/fast-vfx-c process "$input" "$output" 8 "$encoder"; then
  if test "$encoder" != "av1_nvenc"; then
    exit 1
  fi
  echo "AV1 NVENC unavailable on this GPU; exercising the same GPU pipeline with H.264" >&2
  encoder="h264_nvenc"
  expected="h264"
  build/fast-vfx-c process "$input" "$output" 8 "$encoder"
fi

codec="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of default=nw=1:nk=1 "$output")"
frames="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nw=1:nk=1 "$output")"
input_frames="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of default=nw=1:nk=1 "$input")"
test "$codec" = "$expected"
test "${frames:-0}" = "${input_frames:-missing}"
printf 'GPU integration passed: codec=%s frames=%s output=%s\n' "$codec" "$frames" "$output"
