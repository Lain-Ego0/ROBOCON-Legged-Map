#!/usr/bin/env bash
# Record one complete autonomous run from the web dashboard.
#
# The dashboard is a browser page, so this is a real screen capture: Chrome runs
# full-screen on $DISPLAY, the mission is started through the HTTP API, and the
# screen is grabbed at 60 fps.  Use it only when nobody else needs the desktop —
# any window that covers the page ends up in the video.
#
# The simulator usually runs slower than 50 Hz wall-clock on a busy machine, so
# the capture is re-timed afterwards: the timeline CSV gives the sim/wall ratio
# and the clip is sped up by exactly that factor, which restores real-time
# motion and makes the on-screen match clock advance at 1x.
#
#   ./scripts/record_dashboard.sh                 # record -> build/video/dashboard_1080p60.mp4
#   PORT=8741 ./scripts/record_dashboard.sh       # use another dashboard port
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8733}"
DISPLAY_ID="${DISPLAY_ID:-:1}"
SCREEN="${SCREEN:-2560x1440}"
OUT="${OUT:-$ROOT/build/video/dashboard_1080p60.mp4}"
TAKE="$ROOT/build/video/dashboard_take.mp4"
TIMELINE="$ROOT/build/video/take_timeline.csv"
PROFILE=/tmp/robocon-video-chrome
CHROME_BIN="${CHROME_BIN:-google-chrome}"

FF="$("$ROOT/scripts/with_project_env.sh" python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
PY="$ROOT/scripts/with_project_env.sh"

cleanup() {
  [ -n "${FFPID:-}" ] && kill -INT "$FFPID" 2>/dev/null
  [ -n "${CHROME_PID:-}" ] && kill "$CHROME_PID" 2>/dev/null
  [ -n "${SIM_PID:-}" ] && kill "$SIM_PID" 2>/dev/null
}
trap cleanup EXIT

echo "[dash] starting simulator on port $PORT"
(set -m; "$ROOT/run_sim.sh" --port "$PORT" --no-open >/tmp/robocon-dash.log 2>&1) &
SIM_PID=$!
for _ in $(seq 1 60); do
  sleep 2
  curl -sf -m 2 "http://127.0.0.1:$PORT/api/state" -o /dev/null && break
done

echo "[dash] launching full-screen browser on $DISPLAY_ID"
rm -rf "$PROFILE"
DISPLAY="$DISPLAY_ID" setsid "$CHROME_BIN" --kiosk --no-first-run --no-default-browser-check \
  --disable-infobars --disable-features=Translate,TranslateUI,ChromeWhatsNewUI,MediaRouter \
  --password-store=basic --user-data-dir="$PROFILE" "http://127.0.0.1:$PORT/" >/tmp/robocon-dash-chrome.log 2>&1 &
CHROME_PID=$!
sleep 16

"$PY" python - "$PORT" <<'EOF'
import json, sys, urllib.request
base = f"http://127.0.0.1:{int(sys.argv[1])}"
cfg = json.load(urllib.request.urlopen(base + "/api/config"))
body = {"storage": [{"id": i, "x": p["x"], "y": p["y"]} for i, p in enumerate(cfg["storage"])]}
for path, payload in (("/api/storage-layout", body), ("/api/mission", {"action": "reset"})):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    print(path, urllib.request.urlopen(req).read()[:60])
EOF

echo "[dash] recording $SCREEN at 60 fps"
rm -f "$TIMELINE"
"$FF" -y -loglevel error -f x11grab -framerate 60 -video_size "$SCREEN" -draw_mouse 0 \
  -i "$DISPLAY_ID.0+0,0" -vf "scale=1920:1080:flags=bicubic" \
  -c:v libx264 -preset ultrafast -crf 18 -pix_fmt yuv420p -g 120 "$TAKE" &
FFPID=$!
sleep 3
curl -s -X POST -H "Content-Type: application/json" -d '{"action":"start"}' \
  "http://127.0.0.1:$PORT/api/mission" >/dev/null
echo "[dash] mission started"

"$PY" python - "$PORT" "$TIMELINE" <<'EOF'
import json, sys, time, urllib.request
base = f"http://127.0.0.1:{int(sys.argv[1])}"
log = open(sys.argv[2], "w", buffering=1)
log.write("wall,mission\n")
t0 = time.monotonic()
while time.monotonic() - t0 < 420:
    try:
        s = json.load(urllib.request.urlopen(base + "/api/state", timeout=3))
        d = s.get("decision", {})
        wall = time.monotonic() - t0
        log.write(f"{wall:.2f},{d.get('time', 0.0):.2f}\n")
        if d.get("finished") or d.get("time", 0.0) >= 181:
            print(f"[dash] mission done: {d.get('time'):.1f}s sim in {wall:.1f}s wall")
            break
    except Exception as exc:
        print("[dash] state error", exc)
    time.sleep(0.5)
EOF

sleep 4
kill -INT "$FFPID" 2>/dev/null; wait "$FFPID" 2>/dev/null; unset FFPID

FACTOR="$("$PY" python - "$TIMELINE" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("mission")]
first = next(r for r in rows if float(r["mission"]) > 0.5)
w0, m0 = float(first["wall"]), float(first["mission"])
w1, m1 = float(rows[-1]["wall"]), float(rows[-1]["mission"])
print(f"{(w1 - w0) / max(1e-6, m1 - m0):.4f}")
EOF
)"
echo "[dash] re-timing x$FACTOR to restore real time"

"$FF" -y -loglevel error -i "$TAKE" \
  -vf "setpts=(PTS-STARTPTS)/$FACTOR,fps=60" \
  -c:v libx264 -preset medium -crf 19 -profile:v high -level 4.2 -pix_fmt yuv420p \
  -movflags +faststart -an "$OUT"
echo "[dash] saved $OUT ($(du -h "$OUT" | cut -f1))"
