"""JARVIS-style holographic character introduction compositor.

usage: python3 render.py SRC.mp4 TRACK.json FONTS_DIR OUT_FRAMES_PIPE_CMD...
(see build.sh) -- writes raw BGR24 frames to stdout.
"""
import sys, os, json, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

SRC, TRACK, FONTS = sys.argv[1], sys.argv[2], sys.argv[3]
PREVIEW = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None

# per-video settings (JSON via HOLO_CONFIG); defaults reproduce the first video
CFG = json.load(open(os.environ['HOLO_CONFIG'])) if os.environ.get('HOLO_CONFIG') else {}
NAME1 = CFG.get('name1', "MUHAMMAD SYAMIN IRFAN"); NAME2 = CFG.get('name2', "BIN MOHAMAD ROSLI")
CODE = CFG.get('code', "AS125"); MATRIC = CFG.get('matric', "2026218608")
SIDE = CFG.get('side', 'right')          # which side of the subject the panel floats on
TS = CFG.get('time_scale', 1.0)          # <1 plays the intro animation faster (short clips)
PANEL_K = CFG.get('panel_k')             # fixed panel scale (else from subject height)
GAP = CFG.get('gap', 170)

tr = json.load(open(TRACK)); TF = tr['frames']
W, H = tr['W'], tr['H']; FPS = 60.0; N = len(TF)
rng = np.random.default_rng(7); random.seed(7)

# ----------------------------------------------------------------- helpers
def clamp01(x): return max(0.0, min(1.0, x))
def lin(t, a, b): return clamp01((t - a) / (b - a)) if b != a else float(t >= a)
def ease(x): x = clamp01(x); return x * x * (3 - 2 * x)
def eout(x): x = clamp01(x); return 1 - (1 - x) ** 3
def ein(x): x = clamp01(x); return x ** 3

_fc = {}
def font(name, size):
    k = (name, size)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FONTS}/{name}.ttf", size)
    return _fc[k]

_sc = {}
def sprite(text, name, size, track=0):
    """white-on-black float mask of text (cached)."""
    k = (text, name, size, track)
    if k in _sc: return _sc[k]
    f = font(name, size)
    adv = [f.getlength(c) + track for c in text]
    w = int(sum(adv) + size); h = int(size * 1.45)
    im = Image.new('L', (max(w, 1), h)); d = ImageDraw.Draw(im); x = 0
    for c, a in zip(text, adv):
        d.text((x, size * 0.12), c, font=f, fill=255); x += a
    arr = np.asarray(im, np.float32) / 255
    cols = np.nonzero(arr.max(0))[0]
    arr = arr[:, : (cols[-1] + 2 if len(cols) else 1)]
    _sc[k] = arr; return arr

def blit(dst, m, x, y, color, a=1.0):
    """additive blit of mask m (float) into float image dst at top-left x,y."""
    x, y = int(round(x)), int(round(y)); h, w = m.shape
    x0, y0 = max(x, 0), max(y, 0); x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x1 <= x0 or y1 <= y0 or a <= 0: return
    sub = m[y0 - y:y1 - y, x0 - x:x1 - x][..., None] * (np.array(color, np.float32) * a)
    dst[y0:y1, x0:x1, :3] += sub

# colours (BGR, float)
C_CORE = (1.0, 0.98, 0.80)   # near-white cyan for text
C_CYAN = (1.0, 0.86, 0.38)
C_BLUE = (1.0, 0.58, 0.14)
C_DIM = (0.55, 0.36, 0.10)

# ----------------------------------------------------------------- timeline (s)
T_SCAN0, T_SCAN1 = 0.55, 2.15
T_BRK0, T_BRK1 = 0.40, 3.10
T_PART0, T_PART1 = 1.65, 2.85
T_OUT0, T_OUT1 = 2.05, 2.60       # outline draw
T_GLASS0, T_GLASS1 = 2.35, 2.90
T_REV0, T_REV1 = 2.45, 3.25       # content sweep reveal
T_CONN0, T_CONN1 = 2.70, 3.15
T_NAME0, T_NAME1 = 3.15, 4.25
T_DES0 = 4.15
T_OFF0, T_OFF1 = 7.45, 8.30       # disappearance
if 'off0' in CFG:  # given in real seconds; animation clock runs at 1/TS
    T_OFF0 = CFG['off0'] / TS; T_OFF1 = T_OFF0 + 0.85

# ----------------------------------------------------------------- track smoothing / panel follow
cx = np.array([f['cx'] for f in TF]); head = np.array([f['head'] for f in TF])
sh = np.array([f['shoulder'] for f in TF]); chest = np.array([f['chest'] for f in TF])
feet = np.array([f['feet'] for f in TF]); sw = np.array([f['sw'] for f in TF])
sw = np.clip(sw, 110, 170)
fol = np.zeros(N); fol[0] = cx[0]
for i in range(1, N): fol[i] = fol[i - 1] + 0.07 * (cx[i] - fol[i - 1])
hs = (feet - head) / 600.0

# ----------------------------------------------------------------- 3D projection
F = 1750.0; Z0 = 1750.0
def rot(yaw, pitch, roll=0.0):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    cr, sr = math.cos(roll), math.sin(roll)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz

class Plane:
    def __init__(s, P, R, k, cw, ch):
        s.P, s.R, s.k, s.cw, s.ch = P, R, k, cw, ch
    def proj(s, u, v, dz=0.0, sx=1.0, sy=1.0):
        loc = np.array([(u - s.cw / 2) * s.k * sx, (v - s.ch / 2) * s.k * sy, dz])
        X = s.P + s.R @ loc
        return np.array([W / 2 + F * X[0] / X[2], H / 2 + F * X[1] / X[2]])

def warp_layer(canvas, plane, dz, acc_e, acc_g, ox=0, oy=0, cw=None, ch=None, sx=1.0, sy=1.0, gain=1.0):
    """canvas: float32 HxWx4 (BGR emission + glass alpha) placed at panel coords
    (ox,oy) with size (cw,ch), floating at depth offset dz."""
    h, w = canvas.shape[:2]; cw = cw or w; ch = ch or h
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([plane.proj(ox + a, oy + b, dz, sx, sy) for a, b in [(0, 0), (cw, 0), (cw, ch), (0, ch)]])
    x0, y0 = np.floor(dst.min(0)).astype(int) - 2; x1, y1 = np.ceil(dst.max(0)).astype(int) + 2
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W), min(y1, H)
    if x1 <= x0 + 1 or y1 <= y0 + 1: return dst
    M = cv2.getPerspectiveTransform(src, dst - np.float32([x0, y0]))
    out = cv2.warpPerspective(canvas, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
    acc_e[y0:y1, x0:x1] += out[..., :3] * gain
    np.maximum(acc_g[y0:y1, x0:x1], out[..., 3] * gain, out=acc_g[y0:y1, x0:x1])
    return dst

# ----------------------------------------------------------------- panel canvas
CW, CH = 1000, 700
POLY = np.array([(56, 0), (CW, 0), (CW, CH - 56), (CW - 56, CH), (0, CH), (0, 56)], np.int32)
def perim_points(poly, n):
    seg = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
    L = np.array([np.linalg.norm(b - a) for a, b in seg]); cum = np.concatenate([[0], np.cumsum(L)])
    pts = []
    for d in np.linspace(0, cum[-1], n, endpoint=False):
        j = np.searchsorted(cum, d, 'right') - 1; a, b = seg[j]
        pts.append(a + (b - a) * (d - cum[j]) / L[j])
    return np.array(pts), cum[-1]

def draw_text(img, text, x, y, name, size, color, track=0, a=1.0):
    blit(img, sprite(text, name, size, track), x, y, color, a)

def build_static():
    """frame chrome that does not animate (rendered once)."""
    img = np.zeros((CH, CW, 4), np.float32)
    mask = np.zeros((CH, CW), np.uint8); cv2.fillPoly(mask, [POLY], 255)
    m = mask.astype(np.float32) / 255
    # inner glass gradient + fine grid
    grad = np.linspace(1.0, 0.65, CH)[:, None] * m
    img[..., 3] = grad * 0.85
    g = np.zeros((CH, CW), np.float32)
    for x in range(20, CW, 40): g[:, x] = 1
    for y in range(20, CH, 40): g[y, :] = 1
    g = cv2.GaussianBlur(g, (0, 0), 0.6) * m
    img[..., :3] += g[..., None] * np.array(C_BLUE, np.float32) * 0.10
    # soft edge glow on glass
    edge = cv2.GaussianBlur(cv2.polylines(np.zeros((CH, CW), np.float32), [POLY], True, 1.0, 14), (0, 0), 10) * m
    img[..., :3] += edge[..., None] * np.array(C_BLUE, np.float32) * 0.22
    # header
    draw_text(img, "J.A.R.V.I.S  //  IDENTITY PROTOCOL", 70, 18, 'ShareTechMono', 22, C_CYAN, 2, 0.95)
    draw_text(img, "SYS 7.2 // SECURE LINK", 700, 18, 'ShareTechMono', 20, C_BLUE, 2, 0.8)
    ln = np.zeros((CH, CW), np.float32)
    cv2.line(ln, (30, 62), (970, 62), 1.0, 1, cv2.LINE_AA)
    for x in range(30, 971, 20): cv2.line(ln, (x, 62), (x, 66 if x % 100 else 72), 1.0, 1, cv2.LINE_AA)
    # section rule + name rule
    cv2.line(ln, (30, 322), (970, 322), 1.0, 1, cv2.LINE_AA)
    cv2.line(ln, (30, 500), (970, 500), 0.7, 1, cv2.LINE_AA)
    cv2.line(ln, (520, 515), (520, 595), 0.7, 1, cv2.LINE_AA)
    # bottom ruler
    cv2.line(ln, (30, 688), (900, 688), 0.8, 1, cv2.LINE_AA)
    for x in range(30, 901, 10): cv2.line(ln, (x, 688), (x, 683 if x % 50 else 678), 0.8, 1, cv2.LINE_AA)
    img[..., :3] += ln[..., None] * np.array(C_CYAN, np.float32) * 0.75
    # diamond nodes on rules
    for (x, y) in [(320, 322), (30, 500), (970, 322)]:
        d = np.array([(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)], np.int32)
        t = np.zeros((CH, CW), np.float32); cv2.fillPoly(t, [d], 1.0, cv2.LINE_AA)
        img[..., :3] += t[..., None] * np.array(C_CORE, np.float32)
    # labels
    draw_text(img, "SUBJECT IDENTIFIED", 330, 84, 'Rajdhani-600', 34, C_CORE, 7)
    draw_text(img, "BIOMETRIC SYNC", 330, 182, 'ShareTechMono', 18, C_CYAN, 2, 0.85)
    draw_text(img, "FACIAL GEOMETRY", 330, 224, 'ShareTechMono', 18, C_CYAN, 2, 0.85)
    draw_text(img, "GAIT ANALYSIS", 330, 266, 'ShareTechMono', 18, C_CYAN, 2, 0.85)
    for y in (188, 230, 272):
        t = np.zeros((CH, CW), np.float32); cv2.rectangle(t, (560, y), (880, y + 12), 1.0, 1, cv2.LINE_AA)
        img[..., :3] += t[..., None] * np.array(C_BLUE, np.float32) * 0.8
    draw_text(img, "FULL NAME", 40, 334, 'ShareTechMono', 18, C_BLUE, 4, 0.95)
    draw_text(img, "MATRIC NUMBER", 40, 512, 'ShareTechMono', 18, C_BLUE, 4, 0.95)
    draw_text(img, "ID CODE", 550, 512, 'ShareTechMono', 18, C_BLUE, 4, 0.95)
    return img

def build_frame_lines(prog):
    """outline + corner brackets, drawn up to perimeter fraction prog."""
    img = np.zeros((CH, CW), np.float32)
    pts, _ = perim_points(POLY.astype(float), 600)
    k = int(len(pts) * clamp01(prog))
    if k > 1:
        p = pts[:k].astype(np.int32)
        cv2.polylines(img, [p], prog >= 1, 1.0, 2, cv2.LINE_AA)
    if prog >= 1:
        for (x, y, dx, dy) in [(CW - 4, 4, -1, 1), (4, CH - 4, 1, -1)]:
            cv2.line(img, (x, y), (x + dx * 90, y), 1.0, 5, cv2.LINE_AA)
            cv2.line(img, (x, y), (x, y + dy * 90), 1.0, 5, cv2.LINE_AA)
        # chamfer accent
        cv2.line(img, (60, 10), (10, 60), 1.0, 4, cv2.LINE_AA)
        cv2.line(img, (CW - 10, CH - 60), (CW - 60, CH - 10), 1.0, 4, cv2.LINE_AA)
    return img

STATIC = build_static()
FRAME_FULL = build_frame_lines(1.0)
PERIM_SAMPLES, _ = perim_points(POLY.astype(float), 400)

def name_size():
    for s in range(55, 20, -1):  # 55 = largest size the layout was designed for
        if max(sprite(n, 'Orbitron-700', s, 3).shape[1] for n in (NAME1, NAME2)) <= 920: return s
    return 30
NS = name_size()
GLYPHS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#%&@$"

def decode(text, p, seed):
    """scramble/decode reveal: fraction p of chars resolved, a few scrambled ahead."""
    n = len(text); k = int(p * n); r = random.Random(seed); out = []
    for i, c in enumerate(text):
        if i < k or c == ' ': out.append(c)
        elif i < k + 4: out.append(r.choice(GLYPHS))
        else: break
    return ''.join(out)

def draw_dynamic(img, t, fi):
    """animated panel content (bars, name decode, readouts, waveform)."""
    tl = t - T_REV0
    # match chip
    a = ease(lin(t, 3.0, 3.25)); blink = 0.75 + 0.25 * math.sin(t * 9)
    if a > 0:
        tt = np.zeros((CH, CW), np.float32)
        cv2.rectangle(tt, (330, 132), (590, 164), 1.0, 1, cv2.LINE_AA)
        cv2.circle(tt, (348, 148), 6, 1.0, -1, cv2.LINE_AA)
        img[..., :3] += tt[..., None] * np.array(C_CYAN, np.float32) * a * blink
        draw_text(img, "MATCH CONFIRMED", 364, 135, 'ShareTechMono', 20, C_CORE, 3, a)
        draw_text(img, f"CONF {99.7 * ease(lin(t, 3.0, 3.9)):05.1f}%", 620, 135, 'ShareTechMono', 20, C_CYAN, 2, a * 0.9)
    # bars
    for j, (y, target) in enumerate([(188, 0.97), (230, 0.94), (272, 0.88)]):
        p = eout(lin(t, 3.05 + 0.18 * j, 3.75 + 0.18 * j)) * target
        p += 0.006 * math.sin(t * 7 + j) if p > 0 else 0
        if p > 0:
            x1 = int(562 + 316 * p)
            img[y + 2:y + 11, 562:x1, :3] += np.array(C_CYAN, np.float32) * 0.85
            img[y + 2:y + 11, max(562, x1 - 4):x1, :3] += np.array(C_CORE, np.float32) * 0.6
            # segment notches
            for x in range(570, x1, 16): img[y + 2:y + 11, x:x + 2, :3] *= 0.35
            draw_text(img, f"{p * 100:4.1f}", 895, y - 6, 'ShareTechMono', 18, C_CORE, 1, 0.95)
    # name decode
    pn = lin(t, T_NAME0, T_NAME1)
    if pn > 0:
        seed = fi // 3
        p1 = clamp01(pn / 0.62); p2 = clamp01((pn - 0.38) / 0.62)
        for txt, p, y in [(NAME1, p1, 362), (NAME2, p2, 362 + int(NS * 1.32))]:
            if p <= 0: continue
            s = txt if p >= 1 else decode(txt, p, seed + y)
            draw_text(img, s, 40, y, 'Orbitron-700', NS, C_CORE, 3, 1.0)
    # matric number + code
    for (txt, x, t0) in [(MATRIC, 40, T_DES0), (CODE, 550, T_DES0 + 0.22)]:
        p = lin(t, t0, t0 + 0.45)
        if p > 0:
            s = txt if p >= 1 else decode(txt, p, fi // 3 + x)
            draw_text(img, s, 40 if x == 40 else 550, 538, 'Orbitron-700', 44, C_CORE, 4, ease(lin(t, t0, t0 + 0.15)))
    # waveform
    if tl > 0.3:
        wv = np.zeros((CH, CW), np.float32)
        xs = np.arange(40, 500, 3)
        ys = 640 + 22 * np.sin(xs * 0.045 + t * 6) * np.sin(xs * 0.011 - t * 1.7) * (0.6 + 0.4 * np.sin(t * 3.1))
        cv2.polylines(wv, [np.stack([xs, ys], 1).astype(np.int32)], False, 1.0, 2, cv2.LINE_AA)
        for k, x in enumerate(range(540, 900, 12)):
            hgt = 6 + 26 * abs(math.sin(k * 1.7 + t * (3 + (k % 5))))
            cv2.rectangle(wv, (x, int(666 - hgt)), (x + 6, 666), 0.75, -1)
        img[..., :3] += wv[..., None] * np.array(C_CYAN, np.float32) * 0.85
        r = random.Random(fi // 6)
        hexs = ' '.join(f"{r.randrange(256):02X}" for _ in range(8))
        draw_text(img, hexs, 540, 604, 'ShareTechMono', 16, C_BLUE, 2, 0.9)
        draw_text(img, f"T+{t:05.2f}", 905, 655, 'ShareTechMono', 16, C_CYAN, 1, 0.9)
    # roaming scan band inside panel
    by = ((t * 260) % (CH + 300)) - 150
    band = np.exp(-((np.arange(CH) - by) / 18.0) ** 2)[:, None, None]
    img[..., :3] += band * img[..., 3:4] * np.array(C_BLUE, np.float32) * 0.18

# ----------------------------------------------------------------- floating ring cluster
RW = 320
def draw_rings(t):
    img = np.zeros((RW, RW, 4), np.float32); c = (RW // 2, RW // 2)
    L = np.zeros((RW, RW), np.float32); Lb = np.zeros((RW, RW), np.float32)
    spin = ease(lin(t, 2.35, 3.0))
    a0 = math.degrees(t * 0.9) * spin; a1 = -math.degrees(t * 1.6) * spin; a2 = math.degrees(t * 0.35)
    for k in range(24):  # dashed outer ring
        s = a0 + k * 15
        cv2.ellipse(L, c, (148, 148), 0, s, s + 9, 1.0, 2, cv2.LINE_AA)
    cv2.circle(Lb, c, 134, 1.0, 1, cv2.LINE_AA)
    for k, (st, ln) in enumerate([(0, 70), (130, 40), (215, 95)]):
        cv2.ellipse(L, c, (120, 120), 0, a1 + st, a1 + st + ln, 1.0, 7, cv2.LINE_AA)
    for k in range(72):
        ang = math.radians(a2 + k * 5); r0 = 92 if k % 6 else 84
        p0 = (int(c[0] + r0 * math.cos(ang)), int(c[1] + r0 * math.sin(ang)))
        p1 = (int(c[0] + 100 * math.cos(ang)), int(c[1] + 100 * math.sin(ang)))
        cv2.line(Lb, p0, p1, 1.0, 1, cv2.LINE_AA)
    cv2.circle(L, c, 72, 1.0, 1, cv2.LINE_AA)
    # radar sweep wedge
    sweep = np.zeros((RW, RW), np.float32); base = math.degrees(t * 2.2)
    for k in range(30):
        cv2.ellipse(sweep, c, (70, 70), 0, base - k * 2, base - k * 2 - 2, (1 - k / 30) ** 2, -1)
    img[..., :3] += L[..., None] * np.array(C_CYAN, np.float32)
    img[..., :3] += Lb[..., None] * np.array(C_BLUE, np.float32) * 0.85
    img[..., :3] += sweep[..., None] * np.array(C_BLUE, np.float32) * 0.35
    pct = 99.7 * ease(lin(t, 2.6, 3.8))
    s = sprite(f"{pct:04.1f}%", 'Orbitron-700', 30, 1)
    blit(img, s, c[0] - s.shape[1] / 2, c[1] - 26, C_CORE)
    s = sprite("MATCH", 'ShareTechMono', 16, 4)
    blit(img, s, c[0] - s.shape[1] / 2, c[1] + 12, C_CYAN, 0.9)
    img[..., 3] = np.clip(L + Lb, 0, 1) * 0.0  # rings add light only
    return img

# ----------------------------------------------------------------- particles
NP = 1100
P_SRC = rng.random((NP, 2)); P_DEL = rng.random(NP) * 0.55; P_SPD = 0.45 + rng.random(NP) * 0.4
P_TGT = rng.integers(0, len(PERIM_SAMPLES), NP); P_TJ = rng.normal(0, 1, (NP, 2))
P_INNER = rng.random(NP) < 0.45
P_INNER_PTS = np.stack([rng.uniform(40, CW - 40, NP), rng.uniform(40, CH - 40, NP)], 1)
P_CURV = rng.normal(0, 1, NP); P_BR = 0.4 + rng.random(NP) * 0.6
P_OUTV = rng.normal(0, 1, (NP, 2))

def particles(E, t, fi, plane, body):
    """materialise: from the subject's torso to the panel; dematerialise: scatter."""
    bx0, by0, bx1, by1 = body
    if T_PART0 <= t <= T_PART1 + 0.2:
        for i in range(0, NP):
            p = (t - T_PART0 - P_DEL[i]) / P_SPD[i]
            if p <= 0 or p >= 1.15: continue
            q = ease(min(p, 1.0))
            s = np.array([bx0 + (bx1 - bx0) * P_SRC[i, 0], by0 + (by1 - by0) * P_SRC[i, 1]])
            tu, tv = (P_INNER_PTS[i] if P_INNER[i] else PERIM_SAMPLES[P_TGT[i]])
            d = plane.proj(tu, tv)
            mid = (s + d) / 2 + np.array([0, -1]) * (60 + 50 * P_CURV[i])
            pos = (1 - q) ** 2 * s + 2 * (1 - q) * q * mid + q * q * d
            a = P_BR[i] * (math.sin(math.pi * min(p, 1.0)) * 0.8 + 0.2) * (1 - lin(p, 1.0, 1.15))
            r = 1 if P_BR[i] < 0.8 else 2
            cv2.circle(E, (int(pos[0]), int(pos[1])), r, tuple(float(c) * a * 1.4 for c in C_CORE), -1)
    if T_OFF0 + 0.15 <= t <= T_OFF1 + 0.4:
        p0 = lin(t, T_OFF0 + 0.15, T_OFF1 + 0.4)
        for i in range(0, NP, 2):
            p = clamp01((p0 - P_DEL[i] * 0.4) / 0.6)
            if p <= 0 or p >= 1: continue
            tu, tv = PERIM_SAMPLES[P_TGT[i]] if not P_INNER[i] else P_INNER_PTS[i]
            d = plane.proj(tu, tv)
            pos = d + P_OUTV[i] * 160 * eout(p) + np.array([0, -90]) * p * P_BR[i]
            a = P_BR[i] * (1 - p) ** 1.5
            cv2.circle(E, (int(pos[0]), int(pos[1])), 1 if P_BR[i] < 0.8 else 2, tuple(float(c) * a * 1.3 for c in C_CORE), -1)

# ----------------------------------------------------------------- colour grade
def make_lut():
    x = np.linspace(0, 1, 256)
    y = x + 0.22 * (x * x * (3 - 2 * x) - x)            # gentle S-curve
    sh_, hi = (1 - y) ** 2, y ** 2
    b = y + 0.030 * sh_ - 0.022 * hi
    g = y + 0.012 * sh_ - 0.004 * hi
    r = y - 0.012 * sh_ + 0.018 * hi
    return [np.clip(c * 255, 0, 255).astype(np.uint8) for c in (b, g, r)]
LUT = make_lut()
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
VIG = (1 - 0.30 * rr ** 2.2)[..., None].astype(np.float32)

def grade(f):
    f = cv2.merge([cv2.LUT(c, l) for c, l in zip(cv2.split(f), LUT)])
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = (hsv[..., 1].astype(np.float32) * 0.93).astype(np.uint8)
    f = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255
    return f * VIG

# ----------------------------------------------------------------- overlay pieces in screen space
def glow_line(E, pts, color, a, thick=2):
    if a <= 0 or len(pts) < 2: return
    cv2.polylines(E, [np.array(pts, np.int32)], False, tuple(float(c) * a for c in color), thick, cv2.LINE_AA)

def scan_fx(E, t, i):
    p = lin(t, T_SCAN0, T_SCAN1)
    if p <= 0 or p >= 1: return
    env = ease(lin(t, T_SCAN0, T_SCAN0 + 0.2)) * (1 - ease(lin(t, T_SCAN1 - 0.25, T_SCAN1)))
    top, bot = head[i] - 25, min(feet[i] + 8, H - 12)
    ys = top + (bot - top) * ease(p)
    c = cx[i]; rx = sw[i] * 0.95 + 45; ry = rx * 0.14
    # trail of scan lines above beam
    y0 = int(max(top, ys - 220)); y1 = int(ys)
    if y1 > y0:
        x0, x1 = int(c - rx), int(c + rx)
        rows = np.arange(y0, y1)
        fade = np.exp(-(ys - rows) / 70.0) * ((rows % 6) < 1) * 0.35 + np.exp(-(ys - rows) / 25.0) * 0.10
        xsn = np.linspace(-1, 1, x1 - x0); prof = np.clip(1 - xsn ** 4, 0, 1)
        E[y0:y1, x0:x1] += (fade[:, None] * prof[None, :])[..., None] * np.array(C_BLUE, np.float32) * env
    # 3D ring around body (back half dim, front half bright)
    cv2.ellipse(E, (int(c), int(ys)), (int(rx), int(ry)), 0, 180, 360, tuple(v * 0.35 * env for v in C_CYAN), 2, cv2.LINE_AA)
    cv2.ellipse(E, (int(c), int(ys)), (int(rx), int(ry)), 0, 0, 180, tuple(v * 1.0 * env for v in C_CORE), 3, cv2.LINE_AA)
    # extended beam plane
    for k in range(1, 30):
        f = (1 - k / 30) ** 2
        xa, xb = c + rx + (k - 1) * 9, c + rx + k * 9
        cv2.line(E, (int(xa), int(ys)), (int(xb), int(ys)), tuple(v * f * 0.7 * env for v in C_CYAN), 1, cv2.LINE_AA)
        xa, xb = c - rx - (k - 1) * 9, c - rx - k * 9
        cv2.line(E, (int(xa), int(ys)), (int(xb), int(ys)), tuple(v * f * 0.7 * env for v in C_CYAN), 1, cv2.LINE_AA)
    s = sprite(f"SCANNING  {int(p * 100):03d}%", 'ShareTechMono', 18, 2)
    blit(E, s, c + rx + 30, ys - 26, C_CORE, env * 0.95)

def brackets(E, t, i):
    a = ease(lin(t, T_BRK0, T_BRK0 + 0.3)) * (1 - ease(lin(t, T_BRK1 - 0.4, T_BRK1)))
    if a <= 0: return
    if t < T_BRK0 + 0.35: a *= 0.5 + 0.5 * (int(t * 40) % 2)
    k = 1 + 0.25 * (1 - eout(lin(t, T_BRK0, T_BRK0 + 0.5)))
    c = cx[i]; mx = (sw[i] * 1.15 + 50) * k; cy_ = (head[i] + feet[i]) / 2; my = ((feet[i] - head[i]) / 2 + 30) * k
    x0, x1, y0, y1 = c - mx, c + mx, cy_ - my, min(cy_ + my, H - 50); L = 34
    col = tuple(v * a for v in C_CYAN)
    for (x, y, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        cv2.line(E, (int(x), int(y)), (int(x + dx * L), int(y)), col, 2, cv2.LINE_AA)
        cv2.line(E, (int(x), int(y)), (int(x), int(y + dy * L)), col, 2, cv2.LINE_AA)
    blit(E, sprite("TARGET 01 // TRACKING", 'ShareTechMono', 16, 2), x0, y1 + 8, C_CYAN, a * 0.9)
    lock = lin(t, 2.15, 2.3)
    if lock > 0:
        blit(E, sprite("LOCKED", 'ShareTechMono', 16, 3), x1 - 70, y1 + 8, C_CORE, a * (0.6 + 0.4 * (int(t * 12) % 2)))

def connectors(E, t, i, plane, amp):
    p = ease(lin(t, T_CONN0, T_CONN1)) * (1 - ease(lin(t, T_OFF0, T_OFF0 + 0.25)))
    if p <= 0: return
    sd = 1 if SIDE == 'right' else -1
    c = cx[i]; ex = c + sd * (sw[i] * 0.5 + 34)
    for (v, ey, br) in [(205, chest[i] + 10, 1.0), (560, sh[i] + 0.42 * (feet[i] - sh[i]), 0.55)]:
        S = plane.proj(0 if sd > 0 else CW, v); Ept = np.array([ex, ey]); M = np.array([S[0] - sd * 70, S[1]])
        pts = [S, M, Ept]
        seg1 = np.linalg.norm(M - S); seg2 = np.linalg.norm(Ept - M); tot = seg1 + seg2; d = p * tot
        if d <= seg1: path = [S, S + (M - S) * d / seg1]
        else: path = [S, M, M + (Ept - M) * (d - seg1) / seg2]
        glow_line(E, path, C_CYAN, 0.9 * br * amp, 2)
        cv2.circle(E, tuple(S.astype(int)), 4, tuple(v_ * br * amp for v_ in C_CORE), -1, cv2.LINE_AA)
        if p >= 0.999:
            pul = 0.5 + 0.5 * math.sin(t * 6)
            cv2.circle(E, tuple(Ept.astype(int)), 5, tuple(v_ * br * amp for v_ in C_CORE), -1, cv2.LINE_AA)
            cv2.circle(E, tuple(Ept.astype(int)), int(11 + 6 * pul), tuple(v_ * br * amp * (1 - pul * 0.6) for v_ in C_CYAN), 1, cv2.LINE_AA)
            # data pulse travelling to the subject
            q = (t * 0.9 + v * 0.001) % 1.0; dd = q * tot
            pp = S + (M - S) * dd / seg1 if dd <= seg1 else M + (Ept - M) * (dd - seg1) / seg2
            cv2.circle(E, tuple(pp.astype(int)), 3, tuple(v_ * br * amp * 1.5 for v_ in C_CORE), -1, cv2.LINE_AA)

def environment_light(base, quad, amp, i):
    """cyan spill on the scene + floor emitter under the projection."""
    if amp <= 0: return base
    s = 8; w, h = W // s, H // s
    ctr = quad.mean(0)
    gx = (np.arange(w) * s - ctr[0]) / 650.0; gy = (np.arange(h) * s - ctr[1]) / 520.0
    spill = np.exp(-(gx[None, :] ** 2 + gy[:, None] ** 2))
    fy = feet[i] + 6; fx = (quad[2, 0] + quad[3, 0]) / 2
    ex = (np.arange(w) * s - fx) / 260.0; ey = (np.arange(h) * s - fy) / 26.0
    floor = np.exp(-(ex[None, :] ** 2 + ey[:, None] ** 2) * 1.5)
    # faint projection cone from floor emitter up to the panel's lower edge
    cone = np.zeros((h, w), np.float32)
    tri = np.array([[fx - 120, fy], [fx + 120, fy], quad[2], quad[3]]) / s
    cv2.fillPoly(cone, [tri.astype(np.int32)], 1.0)
    vy = np.clip((np.arange(h) * s - quad[2:, 1].mean()) / max(fy - quad[2:, 1].mean(), 1), 0, 1)[:, None]
    cone *= vy ** 1.5
    cone = cv2.GaussianBlur(cone, (0, 0), 3)
    L = spill * 0.07 + floor * 0.30 + cone * 0.06
    L = cv2.resize(L.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return base + L * np.array(C_BLUE, np.float32) * amp

# ----------------------------------------------------------------- main loop
cap = cv2.VideoCapture(SRC)
out = sys.stdout.buffer
for fi in range(N):
    ok, frame = cap.read()
    if not ok: break
    if PREVIEW and fi not in PREVIEW: continue
    t = fi / FPS / TS   # animation clock
    base = grade(frame)
    E = np.zeros((H, W, 3), np.float32); G = np.zeros((H, W), np.float32)

    # ---- panel placement (3D)
    k = PANEL_K if PANEL_K else 0.80 * hs[fi]
    pw = CW * k
    if SIDE == 'right':
        Px = fol[fi] + sw[fi] * 0.5 + GAP + pw * 0.40
    else:
        Px = fol[fi] - sw[fi] * 0.5 - GAP - pw * 0.40
    Py = sh[fi] + 35 * hs[fi] + 7 * math.sin(t * 1.4)
    yaw = (-0.62 if SIDE == 'right' else 0.62) + 0.04 * math.sin(t * 0.8); pitch = 0.05 + 0.02 * math.sin(t * 0.63 + 1)
    X = np.array([(Px - W / 2) * Z0 / F, (Py - H / 2) * Z0 / F, Z0])
    plane = Plane(X, rot(yaw, pitch, -0.01), k, CW, CH)

    # ---- envelope
    on = t >= T_OUT0 - 0.05 and t <= T_OFF1
    amp = ease(lin(t, T_OUT0, T_GLASS1)) * (1 - ein(lin(t, T_OFF1 - 0.15, T_OFF1)))
    flick = 1.0
    if T_GLASS0 - 0.1 < t < T_GLASS0 + 0.35: flick = 0.35 + 0.65 * (random.random() > 0.35)
    if T_OFF0 < t < T_OFF0 + 0.35: flick = 0.5 + 0.5 * (random.random() > 0.3)
    flick *= 0.94 + 0.06 * math.sin(t * 47) * math.sin(t * 13)
    sy = 1.0; sx = 1.0
    if t > T_OFF0 + 0.2:
        q = lin(t, T_OFF0 + 0.2, T_OFF1 - 0.2); sy = max(0.012, 1 - ein(q) ** 0.8)
        sx = 1 - ein(lin(t, T_OFF1 - 0.3, T_OFF1)) * 0.98

    quad = np.array([plane.proj(u, v) for u, v in [(0, 0), (CW, 0), (CW, CH), (0, CH)]])
    body = (cx[fi] - sw[fi] * 0.45, sh[fi], cx[fi] + sw[fi] * 0.45, sh[fi] + (feet[fi] - sh[fi]) * 0.45)

    if on and amp > 0:
        canvas = np.zeros((CH, CW, 4), np.float32)
        rev = ease(lin(t, T_REV0, T_REV1))
        content = STATIC.copy()
        draw_dynamic(content, t, fi)
        # sweep reveal of content
        ry_ = rev * (CH + 60) - 30
        m = np.clip((ry_ - np.arange(CH)) / 30.0, 0, 1)[:, None]
        content[..., :3] *= m[..., None]
        canvas[..., :3] += content[..., :3]
        canvas[..., 3] = STATIC[..., 3] * ease(lin(t, T_GLASS0, T_GLASS1))
        canvas[..., :3] *= ease(lin(t, T_GLASS0, T_GLASS1))
        band = np.exp(-((np.arange(CH) - ry_) / 6.0) ** 2)[:, None] * (0 < rev < 1)
        canvas[..., :3] += (band * (STATIC[..., 3] > 0))[..., None] * np.array(C_CORE, np.float32) * 0.9
        # outline drawing
        fl = FRAME_FULL if t >= T_OUT1 else build_frame_lines(ease(lin(t, T_OUT0, T_OUT1)))
        canvas[..., :3] += fl[..., None] * np.array(C_CYAN, np.float32) * 1.1
        # glitch slices
        gl = (T_GLASS0 < t < T_GLASS0 + 0.45) or (T_OFF0 < t < T_OFF0 + 0.4)
        if gl and random.random() < 0.6:
            for _ in range(random.randint(1, 3)):
                y0 = random.randint(0, CH - 40); hh = random.randint(6, 40)
                canvas[y0:y0 + hh] = np.roll(canvas[y0:y0 + hh], random.randint(-40, 40), axis=1)
        canvas = cv2.GaussianBlur(canvas, (0, 0), 0.7)
        canvas[..., :3] *= amp * flick; canvas[..., 3] *= amp
        # back plate (depth) -> sense of thickness
        back = np.zeros((CH, CW, 4), np.float32)
        back[..., :3] = FRAME_FULL[..., None] * np.array(C_BLUE, np.float32) * 0.35 * amp * flick
        warp_layer(back, plane, 38, E, G, sx=sx, sy=sy)
        warp_layer(canvas, plane, 0, E, G, sx=sx, sy=sy)
        # floating ring cluster, nearer to camera than the glass
        if rev > 0.05:
            rings = draw_rings(t) * (amp * flick * ease(lin(t, 2.4, 2.9)))
            warp_layer(rings, plane, -85, E, G, ox=5 + (1 - sx) * 400, oy=40 + (1 - sy) * 180, cw=RW * sx, ch=RW * sy)
    connectors(E, t, fi, plane, amp)
    particles(E, t, fi, plane, body)
    scan_fx(E, t, fi)
    brackets(E, t, fi)

    # ---- composite
    base = environment_light(base, quad, amp * (sy if t > T_OFF0 else 1.0), fi)
    G3 = G[..., None]
    ys_, xs_ = np.nonzero(G > 0.01)
    if len(ys_):  # frosted holographic glass: blur what is seen through the panel
        y0, y1, x0, x1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
        roi = base[y0:y1, x0:x1]
        base[y0:y1, x0:x1] = roi + (cv2.GaussianBlur(roi, (0, 0), 7) - roi) * np.clip(G3[y0:y1, x0:x1] * 1.3, 0, 1)
    base = base * (1 - 0.70 * G3) + G3 * np.array(C_DIM, np.float32) * 0.06
    small = cv2.resize(E, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(small, (0, 0), 2.5); b2 = cv2.GaussianBlur(small, (0, 0), 10)
    bloom = cv2.resize(b1 * 0.9 + b2 * 0.8, (W, H), interpolation=cv2.INTER_LINEAR)
    Et = E + bloom * np.array([1.0, 0.85, 0.55], np.float32)
    # slight chromatic aberration on the hologram light only
    Et[..., 2] = np.roll(Et[..., 2], 2, axis=1); Et[..., 0] = np.roll(Et[..., 0], -2, axis=1)
    Et = np.clip(Et, 0, None)
    res = 1 - (1 - np.clip(base, 0, 1)) * np.exp(-Et * 1.15)   # soft-screen (filmic additive)
    o = np.clip(res * 255 + rng.normal(0, 0.6, (H, W, 1)), 0, 255).astype(np.uint8)
    if PREVIEW:
        cv2.imwrite(f"{sys.argv[5]}/p{fi:03d}.jpg", o, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        out.write(o.tobytes())
    if fi % 30 == 0: print(f"frame {fi}/{N}", file=sys.stderr, flush=True)
