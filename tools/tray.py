#!/usr/bin/env python3
"""Render a top-down mansaf tray (rice, lamb, fried nuts, parsley on a brass tray)
as a lit height field. Usage: tray.py out.jpg [size]"""
import sys, math
import numpy as np, cv2

rng = np.random.default_rng(11)
OUT = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 960

N = 1200; C = N / 2
RT, R_LIP, R_WELL, H_RIM, RR = 590.0, 14.0, 512.0, 28.0, 474.0
SH = 3; SC = 1 << SH                      # sub-pixel shift for cv2 drawing

yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
dx, dy = xx - C, yy - C
rad = np.hypot(dx, dy); ang = np.arctan2(dy, dx)


def lowfreq(sigma, n=N):
    s = max(1, int(sigma / 4)); m = n // s + 2
    a = rng.standard_normal((m, m)).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), sigma / s)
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


H = np.zeros((N, N), np.float32)           # height, px
A8 = np.zeros((N, N, 3), np.uint8)         # albedo RGB
MAT = np.zeros((N, N), np.uint8)           # 1 metal 2 rice 3 meat 4 nut 5 herb
GL = np.zeros((N, N), np.float32)          # gloss

# ---------------------------------------------------------------- brass tray
inside = rad <= RT
flange = np.clip((rad - R_WELL) / (RT - R_LIP - R_WELL), 0, 1)
h_tray = H_RIM * flange ** 1.3
lip_c = RT - R_LIP / 2
lip = np.sqrt(np.clip((R_LIP / 2) ** 2 - (rad - lip_c) ** 2, 0, None))
h_tray = np.where(rad > RT - R_LIP, H_RIM + lip, h_tray)
flz = np.clip((rad - R_WELL - 8) / 20, 0, 1) * np.clip((RT - R_LIP - 6 - rad) / 14, 0, 1)
for rg, depth, wd in [(R_WELL + 4, 2.2, 2.2), (RT - R_LIP - 3, 2.0, 2.0), (R_WELL + 30, 1.3, 1.5), (R_WELL + 36, 1.3, 1.5), (R_WELL - 20, 1.0, 1.6)]:
    h_tray = h_tray - depth * np.exp(-0.5 * ((rad - rg) / wd) ** 2)   # engraved rings
h_tray = h_tray.astype(np.float32)
H[inside] = h_tray[inside]
MAT[inside] = 1

ring = noise1d(1400, 1.2)[np.clip((rad * 2).astype(np.int32), 0, 1399)]            # lathe marks
streak = noise1d(4096, 2.0)[((ang + np.pi) / (2 * np.pi) * 4095).astype(np.int32)]  # brushed
patina = lowfreq(70)
brass = np.array([0.80, 0.60, 0.27], np.float32)
A_metal = brass[None, None, :] * (1 + 0.07 * ring + 0.035 * streak + 0.07 * patina)[..., None]
A_metal[..., 2] *= (1 - 0.10 * np.clip(patina, 0, 1))                  # warmer where tarnished

# ---------------------------------------------------------------- rice mound
edge_n = noise1d(720, 7)
def rmax(theta):
    return RR + 12 * edge_n[((theta + np.pi) / (2 * np.pi) * 719).astype(np.int32)]
lump = lowfreq(70) * 7 + lowfreq(26) * 3
def dome(r, theta):
    return 60 * np.clip(1 - (r / rmax(theta)) ** 2, 0, 1) ** 0.72

d0 = dome(rad, ang)
base = d0 > 0
H[base] = np.maximum(H[base], d0[base] + lump[base] - 3)
A8[base] = (176, 142, 74)
MAT[base] = 2

PAL = np.array([[246, 230, 174], [240, 213, 134], [250, 242, 208], [233, 197, 106], [230, 215, 168], [222, 172, 82]], np.float32)
PROB = np.array([.34, .24, .16, .12, .11, .03])

def draw_grains(px, py, z, Lr=(15, 23), Wr=(4.6, 6.2)):
    n = len(px)
    a = rng.random(n) * 180
    L = rng.uniform(Lr[0], Lr[1], n) / 2; W = rng.uniform(Wr[0], Wr[1], n) / 2
    col = PAL[rng.choice(len(PAL), n, p=PROB)] * (1 + 0.05 * rng.standard_normal((n, 1)))
    col = np.clip(col, 0, 255)
    for i in np.argsort(z):
        c = (int(px[i] * SC), int(py[i] * SC))
        ax = (int(L[i] * SC), int(W[i] * SC))
        ai = (max(1, int((L[i] - 1.6) * SC)), max(1, int((W[i] - 1.2) * SC)))
        cv2.ellipse(A8, c, ax, a[i], 0, 360, tuple(float(v) for v in col[i]), -1, cv2.LINE_AA, SH)
        cv2.ellipse(H, c, ax, a[i], 0, 360, float(z[i]), -1, cv2.LINE_8, SH)
        cv2.ellipse(H, c, ai, a[i], 0, 360, float(z[i] + 1.9), -1, cv2.LINE_8, SH)
        cv2.ellipse(MAT, c, ax, a[i], 0, 360, 2, -1, cv2.LINE_8, SH)

ng = 52000
r = (RR + 10) * np.sqrt(rng.random(ng)); th = rng.random(ng) * 2 * np.pi
px = C + r * np.cos(th); py = C + r * np.sin(th)
hd = dome(r, np.arctan2(py - C, px - C))
keep = (hd > 0) | (rng.random(ng) < 0.10)
px, py, hd = px[keep], py[keep], hd[keep]
z = hd + lump[py.astype(int), px.astype(int)] + rng.random(len(px)) * 7 + 1
draw_grains(px, py, z)
nl = 230                                                             # loose grains on the tray
r = rng.uniform(RR - 4, R_WELL - 10, nl); th = rng.random(nl) * 2 * np.pi
draw_grains(C + r * np.cos(th), C + r * np.sin(th), rng.random(nl) + 1.5)

# ---------------------------------------------------------------- lamb
def wavy(n, S, amp=9):
    mx = (np.mgrid[0:S, 0:S][1] + amp * lowfreq(22, S)).astype(np.float32)
    my = (np.mgrid[0:S, 0:S][0] + amp * lowfreq(22, S)).astype(np.float32)
    return cv2.remap(n, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def chunk(S, hz):
    m = np.zeros((S, S), np.uint8)
    for _ in range(int(rng.integers(3, 5))):
        cx = S / 2 + rng.uniform(-.16, .16) * S; cy = S / 2 + rng.uniform(-.16, .16) * S
        ax = rng.uniform(.20, .30) * S; ay = rng.uniform(.14, .23) * S
        cv2.ellipse(m, (int(cx * SC), int(cy * SC)), (int(ax * SC), int(ay * SC)), rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA, SH)
    mf = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 7) + 0.17 * lowfreq(11, S) + 0.07 * lowfreq(4, S)
    m = cv2.GaussianBlur(((mf > 0.5) * 255).astype(np.uint8), (0, 0), 1.0)
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    dm = (dt / (dt.max() + 1e-6)) ** 0.42
    lf = lowfreq(24, S); lf2 = lowfreq(9, S); lf3 = lowfreq(4, S)
    fa = rng.uniform(0, np.pi)
    f = wavy(fibers(S, fa, 20, 1.6), S); f2 = wavy(fibers(S, fa + rng.uniform(-.3, .3), 8, 1.0), S, 5)
    h = hz * dm * (0.78 + 0.28 * lf + 0.10 * lf2) + (3.0 * f + 1.4 * f2 + 1.0 * lf3) * np.clip(dm * 3, 0, 1)
    tint = np.array([1 + rng.uniform(-.07, .07), 1 + rng.uniform(-.05, .05), 1 + rng.uniform(-.08, .08)], np.float32)
    basec = np.array([152, 98, 56], np.float32) / 255 * tint
    light = np.array([200, 156, 108], np.float32) / 255
    dark = np.array([84, 46, 24], np.float32) / 255
    alb = basec[None, None, :] * (1 + 0.10 * f + 0.07 * f2 + 0.16 * lf + 0.08 * lf3)[..., None]
    w_l = np.clip((f - 0.35) * 1.5, 0, 1)[..., None] * 0.7; alb = alb * (1 - w_l) + light * w_l
    crust = np.clip(lowfreq(20, S) * 1.7 + 0.40 * (dm - 0.6), 0, 1)[..., None] * 0.68
    alb = alb * (1 - crust) + dark * crust
    fat = np.clip((lowfreq(12, S) + 0.5 * (1 - dm) - 0.66) * 4, 0, 1)
    fatc = np.array([226, 200, 150], np.float32) / 255
    alb = alb * (1 - 0.8 * fat[..., None]) + fatc * 0.8 * fat[..., None]
    gl = 0.85 + 0.30 * fat + 0.20 * np.clip(lf2, 0, 1)
    return m, h.astype(np.float32), np.clip(alb, 0, 1), gl.astype(np.float32)

CHUNKS = [(-236, 22, 204, 60), (242, 34, 198, 58), (12, -226, 238, 70), (4, 232, 230, 68),
          (-152, -126, 294, 88), (138, -102, 300, 90), (-130, 118, 300, 90), (118, 132, 308, 94),
          (-26, -12, 356, 108)]
for (ox, oy, S, hz) in CHUNKS:
    m, h, alb, gl = chunk(S, hz)
    x0 = int(C + ox - S / 2); y0 = int(C + oy - S / 2)
    sl = np.s_[y0:y0 + S, x0:x0 + S]
    seat = cv2.GaussianBlur(H[sl], (0, 0), 14)
    newH = seat - 2 + h
    win = (m > 127) & (newH > H[sl])
    H[sl] = np.where(win, newH, H[sl])
    A8[sl] = np.where(win[..., None], (alb * 255).astype(np.uint8), A8[sl])
    MAT[sl] = np.where(win, 3, MAT[sl]); GL[sl] = np.where(win, gl, GL[sl])

meat = (MAT == 3).astype(np.uint8)
mdt = cv2.distanceTransform(meat, cv2.DIST_L2, 5)
halo = cv2.GaussianBlur(meat.astype(np.float32), (0, 0), 16) * (1 - meat)          # juices in the rice
A8[:] = np.clip(A8.astype(np.float32) * (1 - 0.16 * halo)[..., None] * np.array([1, .985, .94], np.float32), 0, 255).astype(np.uint8)
ys, xs = np.nonzero((mdt > 0) & (mdt < 9))                            # a few grains lapping onto the meat
sel = rng.choice(len(xs), 170, replace=False)
draw_grains(xs[sel].astype(np.float32), ys[sel].astype(np.float32), H[ys[sel], xs[sel]] + 2 + rng.random(170) * 2)
ys, xs = np.nonzero(mdt >= 9)
sel = rng.choice(len(xs), 26, replace=False)
draw_grains(xs[sel].astype(np.float32), ys[sel].astype(np.float32), H[ys[sel], xs[sel]] + 2)

# ---------------------------------------------------------------- fried almonds, pine nuts
def nut(S, L, W, taper, hz, col, flat):
    t = np.linspace(-1, 1, 40)
    wv = W / 2 * np.sqrt(np.clip(1 - t ** 2, 0, 1)) * (1 - taper * t)
    xs_ = np.concatenate([t * L / 2, t[::-1] * L / 2]); ys_ = np.concatenate([wv, -wv[::-1]])
    rot = rng.random() * 2 * np.pi; cr, sr = math.cos(rot), math.sin(rot)
    pts = np.stack([S / 2 + xs_ * cr - ys_ * sr, S / 2 + xs_ * sr + ys_ * cr], 1)
    m = np.zeros((S, S), np.uint8)
    cv2.fillPoly(m, [np.round(pts * SC).astype(np.int32)], 255, cv2.LINE_AA, SH)
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    dm = np.clip(dt / (dt.max() + 1e-6), 0, 1) ** (0.35 if flat else 0.6)
    c = np.array(col, np.float32) / 255 * (1 + 0.09 * rng.standard_normal())
    sp = lowfreq(3, S); lf = lowfreq(10, S)
    alb = c[None, None, :] * (0.80 + 0.26 * dm + 0.06 * sp + 0.08 * lf)[..., None]
    toast = np.clip(lf * 1.6 - 0.3, 0, 1)[..., None] * (0.0 if flat else 0.35)
    alb = alb * (1 - toast) + np.array([150, 92, 40], np.float32) / 255 * toast
    return m, (hz * dm).astype(np.float32), np.clip(alb, 0, 1)

def scatter(count, S, maker, rlim, gloss):
    placed = 0
    while placed < count:
        r = rlim * math.sqrt(rng.random()); th = rng.random() * 2 * math.pi
        cx, cy = C + r * math.cos(th), C + r * math.sin(th)
        m, h, alb = maker()
        x0 = int(cx - S / 2); y0 = int(cy - S / 2); sl = np.s_[y0:y0 + S, x0:x0 + S]
        mk = m > 127
        if (MAT[sl][mk] == 4).mean() > 0.25:
            continue
        seat = np.percentile(H[sl][mk], 72)
        newH = seat + h
        win = mk & (newH > H[sl] - 1)
        H[sl] = np.where(win, newH, H[sl])
        mf = (m / 255.0)[..., None] * win[..., None]
        A8[sl] = (A8[sl] * (1 - mf) + alb * 255 * mf).astype(np.uint8)
        MAT[sl] = np.where(win, 4, MAT[sl]); GL[sl] = np.where(win, gloss, GL[sl])
        placed += 1

scatter(34, 72, lambda: nut(72, rng.uniform(40, 48), rng.uniform(22, 26), 0.22, 11, (206, 150, 76), False), RR - 34, 0.40)
scatter(26, 72, lambda: nut(72, rng.uniform(40, 47), rng.uniform(21, 25), 0.22, 6, (236, 208, 152), True), RR - 34, 0.30)
scatter(96, 40, lambda: nut(40, rng.uniform(19, 24), rng.uniform(8, 10.5), 0.30, 5,
                           (238, 212, 154) if rng.random() < .7 else (214, 168, 98), False), RR - 22, 0.35)

# ---------------------------------------------------------------- chopped parsley
GREENS = [(36, 82, 28), (52, 104, 34), (78, 132, 48), (44, 92, 30), (96, 150, 60)]
for _ in range(95):
    r = (RR - 16) * math.sqrt(rng.random()); th = rng.random() * 2 * math.pi
    cx, cy = C + r * math.cos(th), C + r * math.sin(th)
    for _k in range(int(rng.integers(1, 5))):
        fx, fy = cx + rng.uniform(-13, 13), cy + rng.uniform(-13, 13)
        k = int(rng.integers(5, 8)); t = np.sort(rng.random(k)) * 2 * np.pi
        rr_ = rng.uniform(3.5, 9, k)
        pts = np.stack([fx + rr_ * np.cos(t), fy + rr_ * np.sin(t)], 1)
        pi = [np.round(pts * SC).astype(np.int32)]
        g = GREENS[int(rng.integers(len(GREENS)))]
        mk = np.zeros((N, N), np.uint8)
        x0, y0 = max(0, int(fx) - 12), max(0, int(fy) - 12)
        cv2.fillPoly(A8, pi, tuple(float(v) for v in g), cv2.LINE_AA, SH)
        cv2.fillPoly(mk, pi, 1, cv2.LINE_8, SH)
        sl = np.s_[y0:y0 + 24, x0:x0 + 24]
        w = mk[sl] > 0
        if w.any():
            H[sl] = np.where(w, cv2.GaussianBlur(H[sl], (0, 0), 2) + 1.6, H[sl])
            MAT[sl] = np.where(w, 5, MAT[sl]); GL[sl] = np.where(w, 0.25, GL[sl])

GL[MAT == 2] = np.maximum(GL[MAT == 2], 0.16)

# ---------------------------------------------------------------- light it
A = A8.astype(np.float32) / 255
A = A * (1 + 0.05 * lowfreq(40) + 0.03 * lowfreq(9))[..., None]        # uneven ghee and colour

def normals(h, k):
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    nz = 1.0 / np.sqrt(1 + (k * gx) ** 2 + (k * gy) ** 2)
    return -k * gx * nz, -k * gy * nz, nz

nx, ny, nz = normals(cv2.GaussianBlur(H, (0, 0), 1.1), 0.75)
Lv = np.array([-0.30, -0.40, 1.0]); Lv /= np.linalg.norm(Lv)
diff = np.clip(nx * Lv[0] + ny * Lv[1] + nz * Lv[2], 0, 1)
ao1 = np.clip(1 - 0.055 * np.maximum(cv2.GaussianBlur(H, (0, 0), 3) - H, 0), 0.50, 1)
ao2 = np.clip(1 - 0.020 * np.maximum(cv2.GaussianBlur(H, (0, 0), 9) - H, 0), 0.50, 1)
ao3 = np.clip(1 - 0.011 * np.maximum(cv2.GaussianBlur(H, (0, 0), 28) - H, 0), 0.42, 1)
occ = np.zeros_like(H)
Hc = cv2.GaussianBlur(H, (0, 0), 1.5)
for t in range(2, 64, 2):                                              # light comes from the upper left
    M = np.float32([[1, 0, 0.6 * t], [0, 1, 0.8 * t]])
    Ht = cv2.warpAffine(Hc, M, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    occ = np.maximum(occ, np.clip((Ht - Hc - 1.55 * t) / 7.0, 0, 1))
occ = cv2.GaussianBlur(occ, (0, 0), 2.2)
shade = (0.40 + 0.74 * diff) * ao1 * ao2 * ao3 * (1 - 0.42 * occ)
shade = shade * (1 - 0.14 * np.clip(rad / RR, 0, 1) ** 3)
img = A * shade[..., None] * np.array([1.05, 1.0, 0.92], np.float32)

Hh = Lv + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
ndh = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1)
spec = (ndh ** np.where(MAT == 3, 30.0, 48.0)) * GL * ao1 * np.where(MAT == 3, 0.55, 1.0)
img += spec[..., None] * np.array([0.55, 0.52, 0.44], np.float32)

# metal: its own smoother shading, then the food's contact shadow on it
tx, ty, tz = normals(cv2.GaussianBlur(h_tray, (0, 0), 0.8), 1.0)
tdiff = np.clip(tx * Lv[0] + ty * Lv[1] + tz * Lv[2], 0, 1)
metal = A_metal * (0.26 + 0.52 * tz ** 6 + 0.42 * tdiff ** 3)[..., None]
metal += (np.clip(tx * Hh[0] + ty * Hh[1] + tz * Hh[2], 0, 1) ** 90)[..., None] * np.array([0.38, 0.34, 0.22], np.float32)
metal *= (ao2 * ao3)[..., None]
ism = (MAT == 1)[..., None]
img = np.where(ism, metal, img)

bright = np.clip(img - 0.82, 0, 1)
img += cv2.GaussianBlur(bright, (0, 0), 7) * 0.7                       # a little bloom
img = cv2.GaussianBlur(img, (0, 0), 0.75)
edge = np.clip(RT - rad + 0.5, 0, 1)[..., None]
wine = np.array([42, 12, 22], np.float32) / 255
img = img * edge + wine * (1 - edge)

img = np.clip(img, 0, 1)
img = np.clip(0.5 + (img - 0.5) * 1.14 + 0.012, 0, 1)
gray = img.mean(axis=2, keepdims=True)
img = np.clip(gray + (img - gray) * 1.10, 0, 1)
img = img * edge + wine * (1 - edge)
out = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
out = out + rng.standard_normal(out.shape).astype(np.float32) * 0.010   # sensor grain
out = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
cv2.imwrite(OUT, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
print("wrote", OUT, out.shape)
