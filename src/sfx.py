"""Synthesised sci-fi sound design (scan hum, materialise shimmer, UI blips, power-down)."""
import sys, numpy as np, wave
SR = 48000; DUR = 8.72; out = sys.argv[1]
t = np.arange(int(SR * DUR)) / SR; mix = np.zeros_like(t); rng = np.random.default_rng(3)
def env(a, b, att=0.05, rel=0.2):
    e = np.clip((t - a) / att, 0, 1) * np.clip((b - t) / rel, 0, 1); e[(t < a) | (t > b)] = 0; return e
def lp(x, k):  # one-pole low-pass
    y = np.empty_like(x); acc = 0.0; a = 1 / k
    for i in range(len(x)): acc += (x[i] - acc) * a; y[i] = acc
    return y
noise = rng.normal(0, 1, len(t))
# scan sweep 0.55-2.15
ph = np.cumsum(220 + 500 * np.clip((t - 0.55) / 1.6, 0, 1)) / SR * 2 * np.pi
mix += 0.10 * env(0.55, 2.2, 0.15, 0.3) * np.sin(ph) * (0.7 + 0.3 * np.sin(2 * np.pi * 14 * t))
mix += 0.05 * env(0.55, 2.2, 0.15, 0.3) * np.sin(ph * 2.01)
# materialise shimmer 1.7-3.0
sh = sum(np.sin(2 * np.pi * f * t + rng.random() * 6) for f in rng.uniform(2500, 6000, 14)) / 14
mix += 0.16 * env(1.7, 3.1, 0.9, 0.4) * sh * (0.5 + 0.5 * np.sin(2 * np.pi * 23 * t))
hp = noise - lp(noise, 6)
mix += 0.07 * env(1.9, 3.0, 0.8, 0.25) * hp
# lock thump 2.3 & panel open 2.55
for t0, f0, a in [(2.3, 110, 0.5), (2.6, 80, 0.45)]:
    e = np.where(t >= t0, np.exp(-(t - t0) * 9), 0)
    mix += a * e * np.sin(2 * np.pi * f0 * (t - t0) * (1 + 0.5 * e))
# UI blips
for t0, f in [(3.0, 1900), (3.05, 2400), (3.25, 2400), (3.43, 2400), (3.61, 2400), (4.25, 3000), (4.6, 2200), (4.82, 2600)]:
    e = np.where(t >= t0, np.exp(-(t - t0) * 60), 0)
    mix += 0.10 * e * np.sin(2 * np.pi * f * (t - t0))
# decode chatter 3.15-4.25
for t0 in np.arange(3.15, 4.25, 0.033):
    e = np.where(t >= t0, np.exp(-(t - t0) * 300), 0)
    mix += 0.05 * e * np.sin(2 * np.pi * rng.uniform(3000, 5000) * (t - t0))
# power-down 7.45-8.4
ph2 = np.cumsum(900 * np.exp(-np.clip(t - 7.45, 0, None) * 2.5)) / SR * 2 * np.pi
mix += 0.10 * env(7.45, 8.4, 0.05, 0.4) * np.sin(ph2)
mix += 0.08 * env(7.6, 8.5, 0.3, 0.5) * hp
mix = np.tanh(mix * 1.2) * 0.5
st = np.stack([mix * (1 + 0.1 * np.sin(2 * np.pi * 0.3 * t)), mix * (1 - 0.1 * np.sin(2 * np.pi * 0.3 * t))], 1)
with wave.open(out, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(st, -1, 1) * 32767).astype(np.int16).tobytes())
