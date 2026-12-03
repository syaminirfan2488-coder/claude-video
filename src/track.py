"""Track the subject per frame -> smoothed person geometry, saved as JSON.

The subject wears a red shirt and dark trousers. The red mask also catches the
big red heart of the sign behind them (often merged through the face), so the
torso is split off at the narrowest "neck" row below the heart. Feet are the
lowest dark-trouser pixels under the torso.
"""
import cv2, numpy as np, json, sys

src, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src)
W = int(cap.get(3)); H = int(cap.get(4)); SC = 4
raw = []; prev = None
while True:
    ok, f = cap.read()
    if not ok:
        break
    s = cv2.resize(f, (W // SC, H // SC), interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 110) & (hsv[..., 2] > 45)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(red)
    best, bs = None, -1e9
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 40 or y + hh < h * 0.45:
            continue  # must reach below the sign top
        low = int((lab[int(h * 0.56):] == i).sum())  # torso pixels; the heart has none this low
        sc = low - (0 if prev is None else 2 * abs(cen[i][0] - prev))
        if sc > bs:
            bs, best = sc, i
    if best is None:
        raw.append(raw[-1] if raw else None); continue
    comp = lab == best
    rows = comp.sum(1).astype(float)
    ys = np.nonzero(rows)[0]; top, bot = ys[0], ys[-1]
    sm = np.convolve(rows, np.ones(3) / 3, 'same')
    if top < h * 0.36:  # merged with heart -> cut at the neck
        span = bot - top
        rmax = top + int(np.argmax(sm[top: top + int(span * 0.5)]))
        lo, hi = rmax + 2, top + int(span * 0.75)
        neck = lo + int(np.argmin(sm[lo:hi]))
    else:
        neck = top
    body = sm[neck:bot + 1]
    shirt_top = neck + int(np.argmax(body > 0.5 * body.max()))
    sub = comp[shirt_top:bot + 1]
    yy, xx = np.nonzero(sub)
    cx = float(np.median(xx)); sw = float(np.percentile(xx, 90) - np.percentile(xx, 10))
    prev = cx
    # feet: dark pixels in a band under the torso
    dark = (hsv[..., 2] < 70) & (hsv[..., 1] < 110)
    x0, x1 = int(max(0, cx - 0.6 * sw)), int(min(w, cx + 0.6 * sw))
    cnt = dark[:, x0:x1].sum(1)
    feet = bot; gap = 0
    for r in range(bot, h):
        if cnt[r] >= 2:
            feet = r; gap = 0
        else:
            gap += 1
            if gap > 4:
                break
    raw.append([cx * SC, shirt_top * SC, bot * SC, feet * SC, sw * SC])

a = np.array(raw, float)
# robust temporal smoothing: median then moving average
def smooth(col, k):
    pad = np.pad(col, (k, k), mode='edge')
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(len(col))])
    pad = np.pad(med, (k, k), mode='edge')
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), 'valid')
sm = np.stack([smooth(a[:, j], 8) for j in range(a.shape[1])], 1)
res = []
for cx, st_, sb, ft, sw in sm:
    head = ft - (ft - st_) / 0.80
    res.append(dict(cx=cx, head=head, shoulder=st_, chest=st_ + 0.25 * (sb - st_), feet=ft, sw=sw))
json.dump(dict(W=W, H=H, frames=res), open(out, 'w'))
print(len(res), 'frames')
for i in range(0, len(res), 60):
    print(i, {k: round(v) for k, v in res[i].items()})
