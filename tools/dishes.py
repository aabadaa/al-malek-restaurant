#!/usr/bin/env python3
"""Top-down renders of the menu dishes, built as lit height fields.
Usage: dishes.py OUTDIR [SIZE] [id,id,...]"""
import sys, math, os
import numpy as np, cv2

OUTDIR = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 512
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else None

N = 1200; C = N / 2; SH = 3; SC = 1 << SH
RT = 597.0
TAU = 2 * math.pi
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
dx, dy = xx - C, yy - C
rad = np.hypot(dx, dy); ang = np.arctan2(dy, dx)

rng = None
H = A8 = MAT = GL = SP = None
V = {}


def c3(r, g, b):
    return np.array([r, g, b], np.float32) / 255


def new_scene(seed):
    global rng, H, A8, MAT, GL, SP, V
    rng = np.random.default_rng(seed)
    H = np.zeros((N, N), np.float32); A8 = np.zeros((N, N, 3), np.uint8)
    MAT = np.zeros((N, N), np.uint8); GL = np.zeros((N, N), np.float32); SP = np.full((N, N), 48, np.float32)
    V = {}


def lowfreq(sigma, n=N):
    s = max(1, int(sigma / 4)); m = n // s + 2
    a = rng.standard_normal((m, m)).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), max(0.3, sigma / s))
    a = cv2.resize(a, (n, n), interpolation=cv2.INTER_CUBIC)
    a = (a - a.mean()) / (a.std() + 1e-6)
    return np.clip(a / 2.5, -1, 1)


def noise1d(n, smooth):
    a = rng.standard_normal(n).astype(np.float32)
    w = int(3 * smooth) + 1
    k = np.exp(-0.5 * (np.arange(-w, w + 1) / smooth) ** 2); k /= k.sum()
    a = np.convolve(np.concatenate([a[-w:], a, a[:w]]), k, mode="same")[w:-w]
    a = (a - a.mean()) / (a.std() + 1e-6)
    return np.clip(a / 2.5, -1, 1).astype(np.float32)


def fibers(S, angle, sx=18, sy=1.4):
    n = rng.standard_normal((2 * S, 2 * S)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=sx, sigmaY=sy)
    M = cv2.getRotationMatrix2D((S, S), math.degrees(angle), 1)
    n = cv2.warpAffine(n, M, (2 * S, 2 * S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    n = n[S // 2:S // 2 + S, S // 2:S // 2 + S]
    return np.clip((n - n.mean()) / (n.std() + 1e-6) / 2.2, -1, 1)


def wavy(n, S, amp=9):
    gy_, gx_ = np.mgrid[0:S, 0:S].astype(np.float32)
    return cv2.remap(n, gx_ + amp * lowfreq(22, S), gy_ + amp * lowfreq(22, S), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def poly_mask(S, pts):
    m = np.zeros((S, S), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts) * SC).astype(np.int32)], 255, cv2.LINE_AA, SH)
    return m


def dist(m):
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(dt / (dt.max() + 1e-6), 0, 1)


# ------------------------------------------------------------------ vessels
def vessel_brass():
    R_LIP, R_WELL, H_RIM = 14.0, RT - 78, 28.0
    inside = rad <= RT
    flange = np.clip((rad - R_WELL) / (RT - R_LIP - R_WELL), 0, 1)
    h = H_RIM * flange ** 1.3
    lip_c = RT - R_LIP / 2
    lip = np.sqrt(np.clip((R_LIP / 2) ** 2 - (rad - lip_c) ** 2, 0, None))
    h = np.where(rad > RT - R_LIP, H_RIM + lip, h)
    for rg, depth, wd in [(R_WELL + 4, 2.2, 2.2), (RT - R_LIP - 3, 2.0, 2.0), (R_WELL + 30, 1.3, 1.5), (R_WELL + 36, 1.3, 1.5), (R_WELL - 20, 1.0, 1.6)]:
        h = h - depth * np.exp(-0.5 * ((rad - rg) / wd) ** 2)
    h = h.astype(np.float32)
    H[inside] = h[inside]; MAT[inside] = 1
    ring = noise1d(1400, 1.2)[np.clip((rad * 2).astype(np.int32), 0, 1399)]
    streak = noise1d(4096, 2.0)[((ang + np.pi) / TAU * 4095).astype(np.int32)]
    patina = lowfreq(70)
    A = c3(204, 153, 69)[None, None, :] * (1 + 0.07 * ring + 0.035 * streak + 0.07 * patina)[..., None]
    A[..., 2] *= (1 - 0.10 * np.clip(patina, 0, 1))
    V.update(kind="brass", h=h, A=A, well=R_WELL, rr=R_WELL - 38)


def vessel_plate():
    R_WELL = RT - 120
    inside = rad <= RT
    fl = np.clip((rad - R_WELL) / (RT - R_WELL), 0, 1)
    h = 20 * fl ** 1.5
    h = h * np.clip((RT - rad) / 7.0, 0, 1) ** 0.5
    h = h - 1.2 * np.exp(-0.5 * ((rad - (R_WELL - 6)) / 2.0) ** 2)
    h = h.astype(np.float32)
    H[inside] = h[inside]; MAT[inside] = 1
    A = c3(240, 238, 232)[None, None, :] * (1 + 0.012 * lowfreq(60))[..., None]
    V.update(kind="plate", h=h, A=A, well=R_WELL, rr=R_WELL)


# ------------------------------------------------------------------ placing
def place(piece, cx, cy, gloss, sp, seat="pct", sink=0.0, mat=4):
    S, m, h, alb = piece[:4]
    x0 = int(round(cx - S / 2)); y0 = int(round(cy - S / 2))
    if x0 < 0 or y0 < 0 or x0 + S > N or y0 + S > N:
        return False
    sl = np.s_[y0:y0 + S, x0:x0 + S]
    mk = m > 127
    if not mk.any():
        return False
    if seat == "blur":
        base = cv2.GaussianBlur(H[sl], (0, 0), 14) - sink
    else:
        base = float(np.percentile(H[sl][mk], 72)) - sink
    newH = base + h
    win = mk & (newH > H[sl] - 1)
    H[sl] = np.where(win, newH, H[sl])
    mf = (m / 255.0)[..., None] * win[..., None]
    A8[sl] = (A8[sl] * (1 - mf) + alb * 255 * mf).astype(np.uint8)
    MAT[sl] = np.where(win, mat, MAT[sl]); GL[sl] = np.where(win, gloss, GL[sl]); SP[sl] = np.where(win, sp, SP[sl])
    return True


def scatter(count, maker, rlim, gloss, sp, rmin=0.0, maxtry=6000):
    placed = tries = 0
    while placed < count and tries < maxtry:
        tries += 1
        r = math.sqrt(rng.uniform((rmin / rlim) ** 2, 1)) * rlim; th = rng.random() * TAU
        cx, cy = C + r * math.cos(th), C + r * math.sin(th)
        piece = maker(); S, m = piece[0], piece[1]
        x0 = int(round(cx - S / 2)); y0 = int(round(cy - S / 2))
        if (MAT[y0:y0 + S, x0:x0 + S][m > 127] == 4).mean() > 0.25:
            continue
        if place(piece, cx, cy, gloss, sp):
            placed += 1


# ------------------------------------------------------------------ rice / grain
RICE = ([[246, 230, 174], [240, 213, 134], [250, 242, 208], [233, 197, 106], [230, 215, 168], [222, 172, 82]], [.34, .24, .16, .12, .11, .03])
MANDI = ([[250, 240, 205], [246, 216, 120], [242, 190, 70], [236, 158, 48], [248, 228, 160]], [.30, .24, .20, .10, .16])
KABSA = ([[234, 152, 72], [224, 130, 56], [240, 172, 92], [212, 112, 48], [244, 192, 122]], [.30, .24, .20, .12, .14])
BUKHARI = ([[216, 152, 86], [198, 132, 70], [228, 172, 106], [186, 118, 60], [236, 190, 128]], [.30, .26, .18, .14, .12])
FREEKEH = ([[150, 132, 78], [128, 112, 62], [168, 150, 92], [110, 98, 54], [184, 164, 108], [96, 104, 52]], [.26, .22, .18, .14, .12, .08])


def draw_grains(px, py, z, pal, Lr, Wr):
    P = np.array(pal[0], np.float32); n = len(px)
    a = rng.random(n) * 180
    L = rng.uniform(Lr[0], Lr[1], n) / 2; W = rng.uniform(Wr[0], Wr[1], n) / 2
    col = np.clip(P[rng.choice(len(P), n, p=pal[1])] * (1 + 0.05 * rng.standard_normal((n, 1))), 0, 255)
    for i in np.argsort(z):
        c = (int(px[i] * SC), int(py[i] * SC))
        ax = (int(L[i] * SC), int(W[i] * SC))
        ai = (max(1, int((L[i] - 1.6) * SC)), max(1, int((W[i] - 1.2) * SC)))
        cv2.ellipse(A8, c, ax, a[i], 0, 360, tuple(float(v) for v in col[i]), -1, cv2.LINE_AA, SH)
        cv2.ellipse(H, c, ax, a[i], 0, 360, float(z[i]), -1, cv2.LINE_8, SH)
        cv2.ellipse(H, c, ai, a[i], 0, 360, float(z[i] + 1.9), -1, cv2.LINE_8, SH)
        cv2.ellipse(MAT, c, ax, a[i], 0, 360, 2, -1, cv2.LINE_8, SH)


def rice(pal, Lr=(15, 23), Wr=(4.6, 6.2), hmax=60, cover=6.0):
    RR = V["rr"]
    edge_n = noise1d(720, 7)
    rmax = lambda th: RR + 12 * edge_n[((th + np.pi) / TAU * 719).astype(np.int32)]
    lump = lowfreq(70) * 7 + lowfreq(26) * 3
    dome = lambda r, th: hmax * np.clip(1 - (r / rmax(th)) ** 2, 0, 1) ** 0.72
    d0 = dome(rad, ang); b = d0 > 0
    H[b] = np.maximum(H[b], d0[b] + lump[b] - 3)
    A8[b] = (np.average(np.array(pal[0], np.float32), axis=0, weights=pal[1]) * 0.72).astype(np.uint8)
    MAT[b] = 2
    ng = int(cover * math.pi * RR * RR / (math.pi * (sum(Lr) / 4) * (sum(Wr) / 4)))
    r = (RR + 10) * np.sqrt(rng.random(ng)); th = rng.random(ng) * TAU
    px = C + r * np.cos(th); py = C + r * np.sin(th)
    hd = dome(r, np.arctan2(py - C, px - C))
    keep = (hd > 0) | (rng.random(ng) < 0.10)
    px, py, hd = px[keep], py[keep], hd[keep]
    z = hd + lump[py.astype(int), px.astype(int)] + rng.random(len(px)) * 7 + 1
    draw_grains(px, py, z, pal, Lr, Wr)
    nl = 230
    r = rng.uniform(RR - 4, V["well"] - 10, nl); th = rng.random(nl) * TAU
    draw_grains(C + r * np.cos(th), C + r * np.sin(th), rng.random(nl) + 1.5, pal, Lr, Wr)
    V["pal"] = pal; V["Lr"] = Lr; V["Wr"] = Wr


def settle():
    """Juices around the meat and a few grains lapping onto it."""
    meat = (MAT == 3).astype(np.uint8)
    if not meat.any():
        return
    mdt = cv2.distanceTransform(meat, cv2.DIST_L2, 5)
    halo = cv2.GaussianBlur(meat.astype(np.float32), (0, 0), 16) * (1 - meat)
    A8[:] = np.clip(A8.astype(np.float32) * (1 - 0.16 * halo)[..., None] * np.array([1, .985, .94], np.float32), 0, 255).astype(np.uint8)
    for lo, hi, n in [(0, 9, 170), (9, 1e9, 26)]:
        ys, xs = np.nonzero((mdt > lo) & (mdt < hi))
        if len(xs) > n:
            sel = rng.choice(len(xs), n, replace=False)
            draw_grains(xs[sel].astype(np.float32), ys[sel].astype(np.float32), H[ys[sel], xs[sel]] + 2 + rng.random(n) * 2, V["pal"], V["Lr"], V["Wr"])
    GL[MAT == 2] = np.maximum(GL[MAT == 2], 0.16); SP[MAT == 2] = 48


# ------------------------------------------------------------------ meat and chicken pieces
LAMB = dict(base=(152, 98, 56), light=(200, 156, 108), dark=(84, 46, 24), fatc=(226, 200, 150), fib=1.0, skin=0.0, crust=0.68, fat=0.8, gloss=0.50, sp=30, rag=0.17)
CHICK = dict(base=(212, 146, 60), light=(240, 196, 112), dark=(130, 68, 22), fatc=(244, 212, 140), fib=0.22, skin=1.0, crust=0.62, fat=0.25, gloss=0.58, sp=26, rag=0.09)


def chunk(S, hz, st):
    m = np.zeros((S, S), np.uint8)
    for _ in range(int(rng.integers(3, 5))):
        cx = S / 2 + rng.uniform(-.16, .16) * S; cy = S / 2 + rng.uniform(-.16, .16) * S
        ax = rng.uniform(.20, .30) * S; ay = rng.uniform(.14, .23) * S
        cv2.ellipse(m, (int(cx * SC), int(cy * SC)), (int(ax * SC), int(ay * SC)), rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA, SH)
    mf = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 7) + st["rag"] * lowfreq(11, S) + 0.4 * st["rag"] * lowfreq(4, S)
    m = cv2.GaussianBlur(((mf > 0.5) * 255).astype(np.uint8), (0, 0), 1.0)
    dm = dist(m) ** 0.42
    lf = lowfreq(24, S); lf2 = lowfreq(9, S); lf3 = lowfreq(4, S)
    fa = rng.uniform(0, np.pi)
    f = wavy(fibers(S, fa, 20, 1.6), S); f2 = wavy(fibers(S, fa + rng.uniform(-.3, .3), 8, 1.0), S, 5)
    fb, sk = st["fib"], st["skin"]
    h = hz * dm * (0.78 + 0.28 * lf + 0.10 * lf2) + (fb * (3.0 * f + 1.4 * f2) + 1.0 * lf3 + sk * (1.4 * lowfreq(2.5, S) + 2.0 * lowfreq(7, S))) * np.clip(dm * 3, 0, 1)
    tint = np.array([1 + rng.uniform(-.07, .07), 1 + rng.uniform(-.05, .05), 1 + rng.uniform(-.08, .08)], np.float32)
    basec = c3(*st["base"]) * tint
    alb = basec[None, None, :] * (1 + fb * (0.10 * f + 0.07 * f2) + 0.16 * lf + 0.08 * lf3)[..., None]
    w_l = np.clip((f - 0.35) * 1.5, 0, 1)[..., None] * 0.7 * fb + sk * np.clip(lf2 * 1.4 - 0.2, 0, 1)[..., None] * 0.45
    alb = alb * (1 - w_l) + c3(*st["light"]) * w_l
    crust = np.clip(lowfreq(20, S) * 1.7 + 0.40 * (dm - 0.6), 0, 1)[..., None] * st["crust"]
    alb = alb * (1 - crust) + c3(*st["dark"]) * crust
    fat = np.clip((lowfreq(12, S) + 0.5 * (1 - dm) - 0.66) * 4, 0, 1) * st["fat"]
    alb = alb * (1 - fat[..., None]) + c3(*st["fatc"]) * fat[..., None]
    gl = st["gloss"] * (1 + 0.35 * fat + 0.25 * np.clip(lf2, 0, 1))
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1), gl.astype(np.float32)


def pile(chunks, st):
    for (ox, oy, S, hz) in chunks:
        p = chunk(S, hz, st)
        place(p, C + ox, C + oy, p[4], st["sp"], seat="blur", sink=2, mat=3)


LAMB_PILE = [(-236, 22, 204, 60), (242, 34, 198, 58), (12, -226, 238, 70), (4, 232, 230, 68),
             (-152, -126, 294, 88), (138, -102, 300, 90), (-130, 118, 300, 90), (118, 132, 308, 94), (-26, -12, 356, 108)]
CHICK_PILE = [(-210, -150, 250, 70), (200, -160, 244, 68), (-200, 170, 250, 70), (0, 250, 236, 66),
              (-40, -40, 330, 96), (170, 80, 300, 90)]


# ------------------------------------------------------------------ long pieces: kebab, kibbeh, rolls, drumsticks, strips
def elong(L, W, hz, st, taper=None, curve=0.0, ridges=0, ridge_amp=0.0, rot=None, prof="round"):
    S = int(L + W * 0.4 + 30); S += S % 2
    rot = rng.random() * TAU if rot is None else rot
    t = np.linspace(-1, 1, 72)
    tw = taper(t) if taper else np.sqrt(np.clip(1 - np.abs(t) ** 2.6, 0, 1))
    ph = rng.random() * TAU
    half = W / 2 * tw * (1 + ridge_amp * np.sin(ridges * np.pi * t + ph))
    cx_ = t * L / 2; cy_ = curve * L * (t * t - 0.33)
    X = np.concatenate([cx_, cx_[::-1]]); Y = np.concatenate([cy_ + half, (cy_ - half)[::-1]])
    cr, sr = math.cos(rot), math.sin(rot)
    m = poly_mask(S, np.stack([S / 2 + X * cr - Y * sr, S / 2 + X * sr + Y * cr], 1))
    dm = dist(m)
    pr = np.sqrt(np.clip(1 - (1 - dm) ** 2, 0, 1)) if prof == "round" else dm ** 0.35
    ly, lx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = ((lx - S / 2) * cr + (ly - S / 2) * sr) / (L / 2)
    wave = np.sin(ridges * np.pi * u + ph) if ridges else 0.0
    lf = lowfreq(st.get("s1", 14), S); lf2 = lowfreq(st.get("s2", 3), S)
    h = hz * pr * (1 + 0.6 * ridge_amp * wave) + st.get("rough", 1.0) * (1.4 * lf2 + 0.8 * lowfreq(1.4, S)) * np.clip(dm * 4, 0, 1)
    base = c3(*st["base"]) * (1 + 0.06 * rng.standard_normal())
    alb = base[None, None, :] * (1 + st.get("v1", .10) * lf + st.get("v2", .07) * lf2)[..., None]
    if "light" in st:
        li = np.clip(lf2 * 1.5 - 0.4, 0, 1)[..., None] * st.get("lm", 0.4)
        alb = alb * (1 - li) + c3(*st["light"]) * li
    if "dark" in st:
        ch = np.clip(lowfreq(st.get("sc", 10), S) * st.get("ck", 1.5) + st.get("cb", -0.2) + st.get("ce", 0.0) * (1 - dm) + st.get("cr", 0.0) * wave, 0, 1)[..., None] * st.get("cm", 0.7)
        alb = alb * (1 - ch) + c3(*st["dark"]) * ch
    if st.get("veins"):
        vm = np.zeros((S, S), np.uint8)
        def P(a, b):
            return (int((S / 2 + a * cr - b * sr) * SC), int((S / 2 + a * sr + b * cr) * SC))
        cv2.line(vm, P(-L / 2, 0), P(L / 2, 0), 255, 2, cv2.LINE_AA, SH)
        for k in np.linspace(-0.8, 0.8, 9):
            for sgn in (-1, 1):
                cv2.line(vm, P(k * L / 2, 0), P(k * L / 2 + L * 0.09, sgn * W * 0.5), 200, 1, cv2.LINE_AA, SH)
        vmf = cv2.GaussianBlur(vm, (0, 0), 0.9).astype(np.float32) / 255 * 0.5 * (m > 127)
        alb = alb * (1 - vmf[..., None]) + c3(*st["veins"]) * vmf[..., None]
        h = h + 1.0 * vmf
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1)


KEBAB = dict(base=(108, 62, 34), light=(156, 100, 58), dark=(36, 20, 13), s1=10, s2=2.5, v1=.14, v2=.10, sc=9, ck=1.7, cb=-0.12, cr=0.22, cm=.78, rough=1.7, lm=.35)
FRIED = dict(base=(134, 78, 36), light=(176, 116, 58), dark=(70, 36, 16), s1=12, s2=2.2, v1=.12, v2=.10, sc=12, ck=1.5, cb=-0.25, ce=0.5, cm=.6, rough=1.8, lm=.4)
BAKED = dict(FRIED, base=(150, 92, 48), light=(190, 132, 74), dark=(86, 46, 22), cb=-0.35, ce=0.6)
LEAF = dict(base=(66, 70, 30), light=(98, 100, 48), dark=(34, 38, 18), s1=12, s2=3, v1=.14, v2=.06, sc=10, ck=1.4, cb=-0.3, ce=0.35, cm=.55, rough=0.7, lm=.3, veins=(126, 128, 70))
LEAF_OIL = dict(LEAF, base=(82, 82, 34), light=(122, 118, 54), veins=(146, 144, 80))
DRUM = dict(base=(212, 146, 60), light=(240, 196, 112), dark=(130, 68, 22), s1=14, s2=4, v1=.12, v2=.06, sc=14, ck=1.6, cb=-0.2, cm=.6, rough=1.3, lm=.45)
CARROT = dict(base=(234, 122, 32), light=(248, 160, 70), s1=8, s2=2, v1=.08, v2=.05, rough=0.4, lm=.3)
RAISIN = dict(base=(74, 40, 30), light=(120, 70, 46), s1=4, s2=1.6, v1=.15, v2=.12, rough=1.2, lm=.4)
RAISIN_G = dict(RAISIN, base=(176, 112, 40), light=(214, 158, 74))
PEPPER = dict(base=(104, 140, 52), light=(150, 178, 84), dark=(40, 34, 20), s1=12, s2=3, v1=.10, v2=.05, sc=9, ck=1.8, cb=-0.35, cm=.75, rough=0.8, lm=.3)
drum_taper = lambda t: np.sqrt(np.clip(1 - np.abs(t) ** 2.4, 0, 1)) * (0.66 - 0.34 * t)
torpedo = lambda t: np.clip(1 - np.abs(t) ** 2.0, 0, 1) ** 0.75
log_taper = lambda t: np.clip(1 - np.abs(t) ** 6, 0, 1) ** 0.5
roll_taper = lambda t: np.clip(1 - np.abs(t) ** 8, 0, 1) ** 0.5


# ------------------------------------------------------------------ small things
def nut(S, L, W, taper, hz, col, flat):
    t = np.linspace(-1, 1, 40)
    wv = W / 2 * np.sqrt(np.clip(1 - t ** 2, 0, 1)) * (1 - taper * t)
    xs_ = np.concatenate([t * L / 2, t[::-1] * L / 2]); ys_ = np.concatenate([wv, -wv[::-1]])
    rot = rng.random() * TAU; cr, sr = math.cos(rot), math.sin(rot)
    m = poly_mask(S, np.stack([S / 2 + xs_ * cr - ys_ * sr, S / 2 + xs_ * sr + ys_ * cr], 1))
    dm = dist(m) ** (0.35 if flat else 0.6)
    c = c3(*col) * (1 + 0.09 * rng.standard_normal())
    sp_ = lowfreq(3, S); lf = lowfreq(10, S)
    alb = c[None, None, :] * (0.80 + 0.26 * dm + 0.06 * sp_ + 0.08 * lf)[..., None]
    toast = np.clip(lf * 1.6 - 0.3, 0, 1)[..., None] * (0.0 if flat else 0.35)
    alb = alb * (1 - toast) + c3(150, 92, 40) * toast
    return S, m, (hz * dm).astype(np.float32), np.clip(alb, 0, 1)


def nuts(whole=34, halves=26, pine=96):
    rr = V["rr"]
    if whole: scatter(whole, lambda: nut(72, rng.uniform(40, 48), rng.uniform(22, 26), 0.22, 11, (206, 150, 76), False), rr - 34, 0.40, 48)
    if halves: scatter(halves, lambda: nut(72, rng.uniform(40, 47), rng.uniform(21, 25), 0.22, 6, (236, 208, 152), True), rr - 34, 0.30, 48)
    if pine: scatter(pine, lambda: nut(40, rng.uniform(19, 24), rng.uniform(8, 10.5), 0.30, 5, (238, 212, 154) if rng.random() < .7 else (214, 168, 98), False), rr - 22, 0.35, 48)


def parsley(clusters, rlim, spread=13, size=(3.5, 9)):
    GREENS = [(36, 82, 28), (52, 104, 34), (78, 132, 48), (44, 92, 30), (96, 150, 60)]
    for _ in range(clusters):
        r = rlim * math.sqrt(rng.random()); th = rng.random() * TAU
        cx, cy = C + r * math.cos(th), C + r * math.sin(th)
        for _k in range(int(rng.integers(1, 5))):
            fx, fy = cx + rng.uniform(-spread, spread), cy + rng.uniform(-spread, spread)
            k = int(rng.integers(5, 8)); t = np.sort(rng.random(k)) * TAU
            rr_ = rng.uniform(size[0], size[1], k)
            x0, y0 = int(fx) - 14, int(fy) - 14
            if x0 < 0 or y0 < 0 or x0 + 28 > N or y0 + 28 > N:
                continue
            pts = np.stack([fx - x0 + rr_ * np.cos(t), fy - y0 + rr_ * np.sin(t)], 1)
            mk = poly_mask(28, pts)
            sl = np.s_[y0:y0 + 28, x0:x0 + 28]
            w = mk > 127; mf = (mk / 255.0)[..., None]
            g = np.array(GREENS[int(rng.integers(len(GREENS)))], np.float32)
            A8[sl] = (A8[sl] * (1 - mf) + g * mf).astype(np.uint8)
            H[sl] = np.where(w, cv2.GaussianBlur(H[sl], (0, 0), 2) + 1.6, H[sl])
            MAT[sl] = np.where(w, 5, MAT[sl]); GL[sl] = np.where(w, 0.25, GL[sl]); SP[sl] = np.where(w, 40, SP[sl])


def citrus(r, rind, flesh, spoke_c, n=10):
    S = int(2 * r + 16); S += S % 2
    ly, lx = np.mgrid[0:S, 0:S].astype(np.float32)
    d = np.hypot(lx - S / 2, ly - S / 2); th = np.arctan2(ly - S / 2, lx - S / 2) + rng.random() * TAU
    m = (np.clip(r - d + 0.5, 0, 1) * 255).astype(np.uint8)
    spoke = np.clip(1 - np.abs(np.sin(th * n / 2)) / 0.16, 0, 1) * (d < r * 0.84) * (d > r * 0.10)
    alb = np.empty((S, S, 3), np.float32); alb[:] = c3(*flesh)
    alb *= (1 + 0.10 * lowfreq(3, S) + 0.05 * np.cos(th * n))[..., None]
    alb = alb * (1 - spoke[..., None] * 0.75) + c3(*spoke_c) * spoke[..., None] * 0.75
    alb = np.where(((d >= r * 0.84) & (d < r * 0.90))[..., None], c3(*spoke_c), alb)
    alb = np.where((d >= r * 0.90)[..., None], c3(*rind), alb)
    alb = np.where((d < r * 0.10)[..., None], c3(*spoke_c), alb)
    h = 4.5 * np.clip((r - d) / 3, 0, 1) + 0.6 * lowfreq(3, S)
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1)


def round_blob(r, wob=0.04, n=120):
    S = int(2 * r * (1 + wob) + 26); S += S % 2
    t = np.linspace(0, TAU, n, endpoint=False)
    rr_ = r * (1 + wob * noise1d(n, 9))
    return S, poly_mask(S, np.stack([S / 2 + rr_ * np.cos(t), S / 2 + rr_ * np.sin(t)], 1))


def tomato(r):
    S, m = round_blob(r, 0.05)
    dm = dist(m); pr = np.sqrt(np.clip(1 - (1 - dm) ** 2, 0, 1))
    h = 0.55 * r * pr * (1 + 0.08 * lowfreq(12, S)) + 1.2 * lowfreq(3, S)
    alb = c3(206, 54, 34)[None, None, :] * (1 + 0.10 * lowfreq(10, S) + 0.05 * lowfreq(3, S))[..., None]
    char = np.clip(lowfreq(9, S) * 1.9 - 0.2 + 0.3 * (dm - 0.5), 0, 1)[..., None] * 0.78
    alb = alb * (1 - char) + c3(50, 26, 20) * char
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1)


def kdisc(r):
    S, m = round_blob(r, 0.02)
    dm = dist(m); pr = np.sqrt(np.clip(1 - (1 - dm) ** 2, 0, 1))
    ly, lx = np.mgrid[0:S, 0:S].astype(np.float32)
    a = rng.random() * np.pi; ca, sa = math.cos(a), math.sin(a)
    u = (lx - S / 2) * ca + (ly - S / 2) * sa; v = -(lx - S / 2) * sa + (ly - S / 2) * ca
    p = r * 0.24
    du = np.abs((u % p) - p / 2); dv = np.abs((v % p) - p / 2)
    groove = np.maximum(np.exp(-(du / 3.0) ** 2), np.exp(-(dv / 3.0) ** 2)) * np.clip(dm * 5, 0, 1)
    h = 0.2 * r * pr - 3.4 * groove + 1.0 * lowfreq(1.6, S) + 1.5 * lowfreq(8, S)
    alb = c3(162, 104, 54)[None, None, :] * (1 + 0.09 * lowfreq(1.5, S) + 0.10 * lowfreq(12, S))[..., None]
    alb = alb * (1 - 0.38 * groove[..., None])
    char = np.clip(lowfreq(14, S) * 1.7 - 0.05 + 0.45 * (0.5 - dm), 0, 1)[..., None] * 0.62
    alb = alb * (1 - char) + c3(66, 36, 20) * char
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1)


CUBE_CH = dict(base=(228, 158, 74), light=(248, 216, 150), dark=(92, 46, 20), cb=-0.55, ce=1.15, cm=.72)
CUBE_LAMB = dict(base=(120, 70, 40), light=(170, 112, 70), dark=(40, 22, 14), cb=-0.35, ce=0.9, cm=.75)


def cube(sz, st):
    S = int(sz * 1.5 + 18); S += S % 2
    n = 96; t = np.linspace(0, TAU, n, endpoint=False); e = 2 / 4.0
    a = sz / 2 * (1 + 0.05 * noise1d(n, 8)); asp = rng.uniform(0.86, 1.08)
    x = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e * a; y = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e * a * asp
    rot = rng.uniform(-0.3, 0.3); cr, sr = math.cos(rot), math.sin(rot)
    m = poly_mask(S, np.stack([S / 2 + x * cr - y * sr, S / 2 + x * sr + y * cr], 1))
    dm = dist(m)
    h = sz * 0.40 * dm ** 0.3 * (1 + 0.10 * lowfreq(10, S)) + 1.3 * lowfreq(3, S)
    lf = lowfreq(8, S); lf2 = lowfreq(2.5, S)
    alb = (c3(*st["base"]) * (1 + 0.06 * rng.standard_normal()))[None, None, :] * (1 + 0.10 * lf + 0.06 * lf2)[..., None]
    li = np.clip(lf * 1.4 - 0.3, 0, 1)[..., None] * 0.4; alb = alb * (1 - li) + c3(*st["light"]) * li
    ch = np.clip(lowfreq(8, S) * 1.5 + st["cb"] + st["ce"] * (1 - dm ** 0.5), 0, 1)[..., None] * st["cm"]
    alb = alb * (1 - ch) + c3(*st["dark"]) * ch
    return S, m, h.astype(np.float32), np.clip(alb, 0, 1)


def bread(r):
    S, m = round_blob(r, 0.035, 160)
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    h = 5 * np.clip(dt / 10, 0, 1) ** 0.6 + 2.0 * lowfreq(30, S) + 0.8 * lowfreq(8, S)
    alb = c3(236, 210, 164)[None, None, :] * (1 + 0.05 * lowfreq(20, S) + 0.03 * lowfreq(3, S))[..., None]
    bl = np.clip(lowfreq(9, S) * 2.0 - 0.85, 0, 1)[..., None] * 0.7
    alb = alb * (1 - bl) + c3(150, 96, 48) * bl
    return S, m, np.clip(h, 0, None).astype(np.float32), np.clip(alb, 0, 1)


# ------------------------------------------------------------------ light and save
def normals(h, k):
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    nz = 1.0 / np.sqrt(1 + (k * gx) ** 2 + (k * gy) ** 2)
    return -k * gx * nz, -k * gy * nz, nz


def finish(name):
    A = A8.astype(np.float32) / 255
    A = A * (1 + 0.05 * lowfreq(40) + 0.03 * lowfreq(9))[..., None]
    nx, ny, nz = normals(cv2.GaussianBlur(H, (0, 0), 1.1), 0.75)
    Lv = np.array([-0.30, -0.40, 1.0]); Lv /= np.linalg.norm(Lv)
    diff = np.clip(nx * Lv[0] + ny * Lv[1] + nz * Lv[2], 0, 1)
    ao1 = np.clip(1 - 0.055 * np.maximum(cv2.GaussianBlur(H, (0, 0), 3) - H, 0), 0.50, 1)
    ao2 = np.clip(1 - 0.020 * np.maximum(cv2.GaussianBlur(H, (0, 0), 9) - H, 0), 0.50, 1)
    ao3 = np.clip(1 - 0.011 * np.maximum(cv2.GaussianBlur(H, (0, 0), 28) - H, 0), 0.42, 1)
    occ = np.zeros_like(H); Hc = cv2.GaussianBlur(H, (0, 0), 1.5)
    for t in range(2, 64, 2):
        M = np.float32([[1, 0, 0.6 * t], [0, 1, 0.8 * t]])
        Ht = cv2.warpAffine(Hc, M, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        occ = np.maximum(occ, np.clip((Ht - Hc - 1.55 * t) / 7.0, 0, 1))
    occ = cv2.GaussianBlur(occ, (0, 0), 2.2)
    shade = (0.40 + 0.74 * diff) * ao1 * ao2 * ao3 * (1 - 0.42 * occ)
    shade = shade * (1 - 0.14 * np.clip(rad / V["rr"], 0, 1) ** 3)
    img = A * shade[..., None] * np.array([1.05, 1.0, 0.92], np.float32)
    Hh = Lv + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
    ndh = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1)
    img += ((ndh ** SP) * GL * ao1)[..., None] * np.array([0.55, 0.52, 0.44], np.float32)

    tx, ty, tz = normals(cv2.GaussianBlur(V["h"], (0, 0), 0.8), 1.0)
    tdiff = np.clip(tx * Lv[0] + ty * Lv[1] + tz * Lv[2], 0, 1)
    tndh = np.clip(tx * Hh[0] + ty * Hh[1] + tz * Hh[2], 0, 1)
    if V["kind"] == "brass":
        ves = V["A"] * (0.26 + 0.52 * tz ** 6 + 0.42 * tdiff ** 3)[..., None]
        ves += (tndh ** 90)[..., None] * np.array([0.38, 0.34, 0.22], np.float32)
    else:
        ves = V["A"] * (0.50 + 0.52 * tdiff ** 1.5)[..., None]
        ves += (tndh ** 140)[..., None] * 0.30
    ves *= (ao2 * ao3 * (1 - 0.36 * occ))[..., None]
    img = np.where((MAT == 1)[..., None], ves, img)

    img += cv2.GaussianBlur(np.clip(img - 0.82, 0, 1), (0, 0), 7) * 0.7
    img = cv2.GaussianBlur(img, (0, 0), 0.75)
    img = np.clip(img, 0, 1)
    img = np.clip(0.5 + (img - 0.5) * 1.14 + 0.012, 0, 1)
    gray = img.mean(axis=2, keepdims=True)
    img = np.clip(gray + (img - gray) * 1.10, 0, 1)
    edge = np.clip(RT - rad + 0.5, 0, 1)[..., None]
    img = img * edge + c3(24, 14, 10) * (1 - edge)
    out = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    out = out + rng.standard_normal(out.shape).astype(np.float32) * 0.010
    out = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    path = os.path.join(OUTDIR, name + ".jpg")
    cv2.imwrite(path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


# ------------------------------------------------------------------ the dishes
def chicken_pile():
    pile(CHICK_PILE, CHICK)
    for (ox, oy, rot) in [(-285, 20, 1.9), (270, -40, -0.5), (60, -250, 0.3)]:
        place(elong(250, 116, 56, DRUM, taper=drum_taper, curve=0.03, rot=rot), C + ox, C + oy, 0.55, 26, seat="blur", sink=2, mat=3)


def rice_dish(pal, protein, garnish, Lr=(15, 23), Wr=(4.6, 6.2), cover=6.0):
    vessel_brass(); rice(pal, Lr, Wr, cover=cover)
    if protein == "lamb": pile(LAMB_PILE, LAMB)
    elif protein == "chicken": chicken_pile()
    settle(); garnish()


def raisins(n, golden=0.3):
    scatter(n, lambda: elong(rng.uniform(24, 30), rng.uniform(15, 19), 6, RAISIN_G if rng.random() < golden else RAISIN), V["rr"] - 24, 0.6, 36)


def carrots(n):
    scatter(n, lambda: elong(rng.uniform(56, 86), rng.uniform(8, 11), 4, CARROT, taper=roll_taper, curve=rng.uniform(-.08, .08)), V["rr"] - 30, 0.3, 40)


def oranges(n, r=84, ring=345):
    for i in range(n):
        a = i / n * TAU + 0.3
        place(citrus(r, (226, 104, 16), (240, 132, 24), (252, 196, 120), 10), C + ring * math.cos(a), C + ring * math.sin(a), 0.6, 44, seat="blur", sink=-2, mat=4)


def grill_base():
    vessel_plate()
    place(bread(442), C, C, 0.06, 20, mat=2)


def kebab_log(rot):
    return elong(rng.uniform(430, 460), rng.uniform(84, 94), 40, KEBAB, taper=log_taper, curve=rng.uniform(-.015, .015), ridges=7, ridge_amp=0.07, rot=rot)


def rolls(st, gloss):
    for i in range(12):
        a = i / 12 * TAU
        place(elong(rng.uniform(270, 296), rng.uniform(86, 96), 40, st, taper=roll_taper, curve=rng.uniform(-.02, .02), rot=a + rng.uniform(-.08, .08)),
              C + 302 * math.cos(a), C + 302 * math.sin(a), gloss, 30, mat=3)
    for oy in (-92, 0, 92):
        place(elong(rng.uniform(250, 280), rng.uniform(86, 96), 40, st, taper=roll_taper, rot=rng.uniform(-.1, .1)), C + rng.uniform(-10, 10), C + oy, gloss, 30, mat=3)


def d_mansaf_lamb():   rice_dish(RICE, "lamb", lambda: (nuts(), parsley(95, V["rr"] - 16)))
def d_mansaf_chicken(): rice_dish(RICE, "chicken", lambda: (nuts(), parsley(95, V["rr"] - 16)))
def d_freekeh_chicken(): rice_dish(FREEKEH, "chicken", lambda: (nuts(30, 20, 70), parsley(30, V["rr"] - 16)), Lr=(8, 12), Wr=(5, 7.5), cover=5.0)
def d_freekeh_lamb():  rice_dish(FREEKEH, "lamb", lambda: (nuts(30, 20, 70), parsley(30, V["rr"] - 16)), Lr=(8, 12), Wr=(5, 7.5), cover=5.0)
def d_mandi():         rice_dish(MANDI, "chicken", lambda: (raisins(60), nuts(0, 30, 40), parsley(40, V["rr"] - 16)), Lr=(18, 27), Wr=(4.2, 5.6))
def d_kabsa():         rice_dish(KABSA, "chicken", lambda: (raisins(70), nuts(26, 10, 30), parsley(60, V["rr"] - 16)), Lr=(18, 27), Wr=(4.2, 5.6))
def d_kabsa_orange():  rice_dish(KABSA, "chicken", lambda: (oranges(7), raisins(50), nuts(20, 10, 24), parsley(60, V["rr"] - 16)), Lr=(18, 27), Wr=(4.2, 5.6))
def d_bukhari_lamb():  rice_dish(BUKHARI, "lamb", lambda: (carrots(170), raisins(90, 0.15), nuts(0, 24, 0)), Lr=(18, 27), Wr=(4.2, 5.6))
def d_bukhari_chicken(): rice_dish(BUKHARI, "chicken", lambda: (carrots(170), raisins(90, 0.15), nuts(0, 24, 0)), Lr=(18, 27), Wr=(4.2, 5.6))


def d_kebab():
    grill_base()
    for i in range(8):
        place(kebab_log(rng.uniform(-.05, .05)), C + rng.uniform(-18, 18), C - 329 + i * 94, 0.5, 34, mat=3)
    place(kebab_log(0.9), C - 40, C - 30, 0.5, 34, mat=3)
    place(kebab_log(-0.8), C + 50, C + 110, 0.5, 34, mat=3)
    for (ox, oy) in [(-372, -40), (368, 60)]:
        place(tomato(60), C + ox, C + oy, 0.8, 40)
    place(elong(300, 52, 26, PEPPER, taper=drum_taper, curve=0.05, rot=1.2), C + 300, C - 240, 0.7, 40)
    parsley(70, 430, 16, (5, 12))


def d_shish():
    grill_base()
    for r_ in range(5):
        for c_ in range(6):
            place(cube(rng.uniform(96, 108), CUBE_CH), C - 290 + c_ * 116 + rng.uniform(-6, 6), C - 232 + r_ * 116 + rng.uniform(-6, 6), 0.55, 30, mat=3)
    for (ox, oy) in [(-398, 0), (398, 20)]:
        place(tomato(58), C + ox, C + oy, 0.8, 40)
    place(elong(290, 50, 26, PEPPER, taper=drum_taper, curve=0.05, rot=0.1), C, C - 368, 0.7, 40)
    parsley(60, 430, 16, (5, 12))


def d_mixed_grill():
    grill_base()
    for i in range(5):
        place(kebab_log(rng.uniform(-.05, .05)), C + rng.uniform(-16, 16), C - 338 + i * 92, 0.5, 34, mat=3)
    for r_ in range(2):
        for c_ in range(6 if r_ == 0 else 5):
            x = C - (290 if r_ == 0 else 232) + c_ * 116
            place(cube(rng.uniform(96, 108), CUBE_CH), x + rng.uniform(-6, 6), C + 148 + r_ * 112 + rng.uniform(-5, 5), 0.55, 30, mat=3)
    for c_ in range(4):
        place(cube(rng.uniform(92, 104), CUBE_LAMB), C - 165 + c_ * 110 + rng.uniform(-5, 5), C + 368 + rng.uniform(-4, 4), 0.5, 30, mat=3)
    for (ox, oy) in [(-392, 70), (392, 60)]:
        place(tomato(58), C + ox, C + oy, 0.8, 40)
    parsley(70, 430, 16, (5, 12))


def d_kibbeh_grilled():
    vessel_plate()
    for (ox, oy) in [(-186, -186), (186, -186), (-186, 186), (186, 186)]:
        place(kdisc(204), C + ox + rng.uniform(-8, 8), C + oy + rng.uniform(-8, 8), 0.22, 30, mat=3)
    place(citrus(70, (240, 206, 60), (246, 232, 150), (255, 248, 210), 9), C, C, 0.6, 44, sink=-2)
    parsley(40, 440, 18, (6, 13))


def d_kibbeh():
    vessel_plate()
    for i in range(6):
        a = i / 6 * TAU + 0.2
        place(elong(rng.uniform(336, 360), rng.uniform(172, 188), 78, FRIED, taper=torpedo, rot=a), C + 262 * math.cos(a), C + 262 * math.sin(a), 0.32, 30, mat=3)
    place(citrus(66, (240, 206, 60), (246, 232, 150), (255, 248, 210), 9), C, C, 0.6, 44, sink=-2)
    parsley(40, 440, 18, (6, 13))


def pistachio(L=None):
    """A chopped pistachio: mostly green, some with the purple skin."""
    L = L or rng.uniform(20, 30)
    col = [(134, 150, 52), (158, 168, 72), (112, 130, 44), (120, 78, 70)][rng.choice(4, p=[.4, .3, .2, .1])]
    return nut(int(L) + 16, L, L * rng.uniform(.5, .72), 0.15, 9, col, False)


def d_kibbeh_mabroumeh():
    """Kibbeh rolled around pistachios, baked, then cut: whole rolls in the middle, slices around them."""
    vessel_plate()
    R_OUT = 352
    for i in range(11):
        a = i / 11 * TAU + rng.uniform(-.03, .03)
        x, y = C + R_OUT * math.cos(a), C + R_OUT * math.sin(a)
        L = rng.uniform(166, 178)
        place(elong(L, L * rng.uniform(.94, 1.0), 46, BAKED, rot=rng.random() * TAU, prof="flat"), x, y, 0.34, 30, mat=3)
        for k in range(34):                                  # the pistachio filling on the cut face
            r, th = 46 * math.sqrt(rng.random()), rng.random() * TAU
            place(pistachio(rng.uniform(20, 27)), x + r * math.cos(th), y + r * math.sin(th), 0.42, 44)
    for i, oy in enumerate((-124, 0, 124)):
        for k in (-1, 1):
            L = rng.uniform(186, 198) if oy == 0 else rng.uniform(150, 160)
            place(elong(L, rng.uniform(104, 112), 46, BAKED, taper=roll_taper, rot=rng.uniform(-.04, .04)), C + k * (L / 2 + 13), C + oy, 0.36, 30, mat=3)
        for k in range(16):                                  # filling seen where each roll is cut
            place(pistachio(rng.uniform(18, 24)), C + rng.uniform(-9, 9), C + oy + rng.uniform(-36, 36), 0.42, 44)
    scatter(60, lambda: pistachio(rng.uniform(9, 16)), 440, 0.4, 44)
    parsley(16, 440, 16, (5, 10))


def d_yabraq():
    vessel_plate(); rolls(LEAF, 0.55)


def d_yalanji():
    vessel_plate(); rolls(LEAF_OIL, 0.85)
    for (ox, oy) in [(0, -150), (-135, 80), (135, 80)]:
        place(citrus(64, (240, 206, 60), (246, 232, 150), (255, 248, 210), 9), C + ox, C + oy, 0.6, 44, sink=-3)
    parsley(26, 300, 14, (5, 11))


DISHES = [("mansaf-lamb", d_mansaf_lamb, 11), ("mansaf-chicken", d_mansaf_chicken, 12), ("freekeh-chicken", d_freekeh_chicken, 13),
          ("freekeh-lamb", d_freekeh_lamb, 14), ("mandi", d_mandi, 15), ("kabsa", d_kabsa, 16), ("kabsa-orange", d_kabsa_orange, 17),
          ("bukhari-lamb", d_bukhari_lamb, 18), ("bukhari-chicken", d_bukhari_chicken, 19), ("mixed-grill", d_mixed_grill, 20),
          ("kebab", d_kebab, 21), ("shish", d_shish, 22), ("kibbeh-grilled-pieces", d_kibbeh_grilled, 23), ("kibbeh-fried-pieces", d_kibbeh, 24),
          ("yabraq", d_yabraq, 25), ("yalanji", d_yalanji, 26), ("kibbeh-mabroumeh", d_kibbeh_mabroumeh, 27)]

if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    tiles = []
    for name, fn, seed in DISHES:
        if ONLY and name not in ONLY:
            continue
        new_scene(seed); fn()
        tiles.append(cv2.resize(finish(name), (300, 300), interpolation=cv2.INTER_AREA))
        print("ok", name, flush=True)
    cols = 4; rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * 300, cols * 300, 3), np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // cols) * 300:(i // cols) * 300 + 300, (i % cols) * 300:(i % cols) * 300 + 300] = t
    cv2.imwrite(os.path.join(OUTDIR, "_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
