#!/usr/bin/env bash
# Compare an encoded output against a CPU reference of the same effect: the
# input quantized by FFmpeg's lutyuv with the kernel's exact integer formula.
# Prints mean PSNR, worst-frame PSNR, bitrate and frame counts.
#   tests/quality.sh INPUT OUTPUT LEVELS
set -euo pipefail
input="$1"; output="$2"; levels="${3:-8}"
i=$((levels - 1))
q="trunc((trunc((val*$i+127)/255)*255+trunc($i/2))/$i)"
stats="$(mktemp)"
trap 'rm -f "$stats"' EXIT
ffmpeg -v error -i "$output" -i "$input" -lavfi \
  "[1:v]format=yuv420p,lutyuv=y='$q':u='$q':v='$q'[ref];[0:v]format=yuv420p[out];[out][ref]psnr=stats_file=$stats" \
  -f null -
frames_out="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$output")"
frames_in="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$input")"
kbps="$(ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 "$output")"
awk -v fo="$frames_out" -v fi="$frames_in" -v kb="$kbps" '
  { for (f = 1; f <= NF; ++f) if ($f ~ /^psnr_avg:/) { split($f, a, ":"); v = a[2] == "inf" ? 99 : a[2]; s += v; n++; if (min == "" || v < min) min = v } }
  END { printf "psnr_mean=%.2f psnr_min=%.2f video_kbps=%d frames=%s/%s\n", s / n, min, kb / 1000, fo, fi }' "$stats"
