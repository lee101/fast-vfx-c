#!/usr/bin/env bash
# Median-of-N wall throughput for each input, sequential (one NVENC session)
# versus the default chunk-parallel pipeline.
#   tests/bench.sh [INPUT...]     env: RUNS=3 LEVELS=8 ENCODERS="h264_nvenc av1_nvenc" BIN=build/fast-vfx-c
set -euo pipefail
bin="${BIN:-build/fast-vfx-c}"
runs="${RUNS:-3}"
levels="${LEVELS:-8}"
encoders="${ENCODERS:-h264_nvenc av1_nvenc}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
[ "$#" -gt 0 ] || set -- ../FastVFX/replicate/input.mp4

median_fps() { # input encoder [sessions; empty = built-in default]
  for _ in $(seq "$runs"); do
    if [ -n "${3:-}" ]; then export FAST_VFX_SESSIONS="$3"; else unset FAST_VFX_SESSIONS; fi
    "$bin" process "$1" "$out/o.mp4" "$levels" "$2" 2>&1 |
      sed -n 's/.*, \([0-9.]*\) fps.*/\1/p'
  done | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'
}

printf '| input | encoder | 1 session fps | default fps | speedup |\n| --- | --- | ---: | ---: | ---: |\n'
for input in "$@"; do
  size="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$input")"
  for encoder in $encoders; do
    one="$(median_fps "$input" "$encoder" 1)"
    many="$(median_fps "$input" "$encoder" "")"
    printf '| %s (%s) | %s | %s | %s | %.2fx |\n' "$(basename "$input")" "$size" "$encoder" \
      "$one" "$many" "$(echo "$many / $one" | bc -l)"
  done
done
