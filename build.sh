#!/usr/bin/env bash
# usage: ./build.sh input.mp4 output.mp4 FONTS_DIR WORK_DIR [config.json]
#   no config  -> first video (red-shirt tracker, default panel settings)
#   config     -> per-video settings; "tracker": "face" uses the face tracker
set -euo pipefail
IN=$1; OUT=$2; FONTS=$3; WORK=$4; CFG=${5:-}; mkdir -p "$WORK"
SIZE=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$IN")
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$IN")
TRACKER=track.py; TS=1.0; OFF=7.45
if [ -n "$CFG" ]; then
  export HOLO_CONFIG=$CFG
  read -r TRACKER TS OFF < <(python3 -c "import json;c=json.load(open('$CFG'));print('track_face.py' if c.get('tracker')=='face' else 'track.py',c.get('time_scale',1.0),c.get('off0',7.45))")
fi
python3 "src/$TRACKER" "$IN" "$WORK/track.json"
python3 src/sfx.py "$WORK/sfx.wav" "$TS" "$OFF" "$DUR"
python3 src/render.py "$IN" "$WORK/track.json" "$FONTS" | \
  ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s "$SIZE" -r 60 -i - -i "$IN" -i "$WORK/sfx.wav" \
    -filter_complex "[1:a]aresample=48000[a0];[2:a]volume=0.55[a1];[a0][a1]amix=inputs=2:normalize=0[a]" \
    -map 0:v -map "[a]" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
    -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
