"""Face-based subject tracker (for subjects without a distinctive shirt colour).

Detects the face (frontal + profile Haar cascades) on the subject's side of the
frame, fills frames where the head is turned away by template-tracking the head
backwards/forwards from the nearest detection, interpolates short gaps, smooths,
and writes the same JSON geometry as track.py.

usage: track_face.py SRC.mp4 OUT.json [XMIN_FRAC]
"""
import cv2, numpy as np, json, sys

src, out = sys.argv[1], sys.argv[2]
XMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.45
cap = cv2.VideoCapture(src); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(cv2.resize(f, (960, f.shape[0] * 960 // f.shape[1])), cv2.COLOR_BGR2GRAY))
W, H = int(cap.get(3)), int(cap.get(4)); N = len(frames); S = W / 960
fc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
pc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

det = [None] * N  # (cx, cy, size) in 960-scale
prev = None; lastdet = 0
for i, g in enumerate(frames):
    e = cv2.equalizeHist(g); c = []
    for r in fc.detectMultiScale(e, 1.08, 4, minSize=(35, 35), maxSize=(110, 110)): c.append((r, 0))
    for r in pc.detectMultiScale(e, 1.08, 4, minSize=(35, 35), maxSize=(110, 110)): c.append((r, 8))
    best, bs = None, 1e9
    for (x, y, w, h), pen in c:
        cx, cy = x + w / 2, y + h / 2
        if cx < 960 * XMIN or cy > g.shape[0] * 0.5: continue
        sc = pen + (0 if prev is None else abs(cx - prev[0]) + abs(cy - prev[1]))
        if sc < bs: bs, best = sc, (cx, cy, float(w))
    if best and (prev is None or bs < 40 + 4 * (i - lastdet)):
        det[i] = best; prev = best; lastdet = i

# template-track into long gaps at the start (head turned away)
def track_from(i0, step, n):
    cx, cy, sz = det[i0]; R = int(sz * 0.9)
    tpl = frames[i0][int(cy - R):int(cy + R), int(cx - R):int(cx + R)]
    i = i0 + step; k = 0
    while 0 <= i < N and det[i] is None and k < n:
        g = frames[i]; m = 30
        y0, x0 = max(int(cy - R - m), 0), max(int(cx - R - m), 0)
        win = g[y0:int(cy + R + m), x0:int(cx + R + m)]
        if win.shape[0] <= tpl.shape[0] or win.shape[1] <= tpl.shape[1]: break
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc = cv2.minMaxLoc(res)
        cx, cy = x0 + loc[0] + R, y0 + loc[1] + R
        det[i] = (cx, cy, sz)
        tpl = g[int(cy - R):int(cy + R), int(cx - R):int(cx + R)]
        i += step; k += 1

first = next(i for i in range(N) if det[i])
print('first detection', first)
track_from(first, -1, first)
print('tracked back to', min(i for i in range(N) if det[i]))
# interpolate interior gaps, hold/extrapolate the tail
idx = [i for i in range(N) if det[i]]
arr = np.array([det[i] for i in idx])
full = np.stack([np.interp(range(N), idx, arr[:, j]) for j in range(3)], 1)
last = idx[-1]
if last < N - 1:
    v = (arr[-1] - arr[-6]) / max(idx[-1] - idx[-6], 1)
    for i in range(last + 1, N): full[i] = arr[-1] + v * (i - last) * np.array([1, 0, 0])

def smooth(col, k):
    pad = np.pad(col, (k, k), mode='edge')
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(col))])
    pad = np.pad(med, (k, k), mode='edge')
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), 'valid')
sm = np.stack([smooth(full[:, j], 6) for j in range(3)], 1)
res = []
for cx, cy, sz in sm:
    cx, cy, f = cx * S, cy * S, sz * S          # face box size ~ face height
    head = cy - 0.75 * f
    res.append(dict(cx=cx, head=head, shoulder=cy + 1.2 * f, chest=cy + 1.9 * f,
                    feet=head + 8.6 * f, sw=2.3 * f))
json.dump(dict(W=W, H=H, frames=res), open(out, 'w'))
print(N, 'frames, detections:', len(idx))
for i in range(0, N, 40): print(i, {k: round(v) for k, v in res[i].items()})
