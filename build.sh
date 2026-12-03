#!/usr/bin/env bash
# usage: ./build.sh input.mp4 output.mp4 FONTS_DIR WORK_DIR
set -euo pipefail
IN=$1; OUT=$2; FONTS=$3; WORK=$4; mkdir -p "$WORK"
python3 src/track.py "$IN" "$WORK/track.json"
python3 src/sfx.py "$WORK/sfx.wav"
python3 src/render.py "$IN" "$WORK/track.json" "$FONTS" | \
  ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s 1920x1072 -r 60 -i - -i "$IN" -i "$WORK/sfx.wav" \
    -filter_complex "[1:a]aresample=48000[a0];[2:a]volume=0.55[a1];[a0][a1]amix=inputs=2:normalize=0[a]" \
    -map 0:v -map "[a]" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
