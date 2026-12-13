import sys, numpy as np, cv2
rng = np.random.default_rng(5)
W, Hh, ph = 1600, 1000, 250
img = np.zeros((Hh, W, 3), np.float32)
base = np.array([96, 58, 34], np.float32) / 255
dark = np.array([50, 29, 17], np.float32) / 255
light = np.array([142, 94, 56], np.float32) / 255
yy, xx = np.mgrid[0:ph, 0:W].astype(np.float32)
def band(sx, sy):
    g = cv2.GaussianBlur(rng.standard_normal((ph, W)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
    return g / (g.std() + 1e-6)
for i in range(Hh // ph):
    g1, g2, g3 = band(110, 1.2), band(220, 7), band(30, 0.7)
    wav = 6 * np.sin(xx / W * 2 * np.pi * rng.uniform(0.6, 1.4) + rng.uniform(0, 6.28))
    g1 = cv2.remap(g1, xx, yy + wav, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    v = np.clip(0.5 + 0.22 * g1 + 0.14 * g2 + 0.06 * g3, 0, 1)[..., None]
    img[i * ph:(i + 1) * ph] = ((dark * (1 - v) + light * v) * 0.55 + base * 0.45) * (1 + 0.07 * rng.standard_normal())
for i in range(1, Hh // ph):
    y = i * ph; img[y - 2:y + 2] *= 0.45; img[y + 2:y + 4] *= 1.08
for i in range(Hh // ph):
    for _ in range(int(rng.integers(1, 3))):
        x = int(rng.uniform(150, W - 150)); img[i * ph:(i + 1) * ph, x - 1:x + 2] *= 0.5
img = cv2.GaussianBlur(img, (0, 0), 0.8)
Y, X = np.mgrid[0:Hh, 0:W].astype(np.float32)
img *= (1.08 - 0.22 * ((X / W - 0.4) ** 2 + (Y / Hh - 0.35) ** 2))[..., None]
img += rng.standard_normal(img.shape).astype(np.float32) * 0.008
cv2.imwrite(sys.argv[1], cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 76])
