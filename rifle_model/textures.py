"""Procedural, seamlessly tiling PBR textures for the rifle (numpy only).

Every material gets four maps, the same set Roblox SurfaceAppearance uses:
  color (sRGB), normal (OpenGL / glTF convention), roughness, metalness.
Noise is made by filtering white noise in the frequency domain, which makes
every map tile perfectly with no seams.
"""
import numpy as np

SIZE = 512


def _freq(n):
    f = np.fft.fftfreq(n) * n
    fy, fx = np.meshgrid(f, f, indexing="ij")
    return fx, fy


def noise(rng, lo, hi, aniso=1.0, n=SIZE):
    """Band-limited tiling noise between spatial frequencies lo..hi (cycles per tile).
    aniso > 1 stretches the noise along X (brushed-metal streaks)."""
    fx, fy = _freq(n)
    r = np.sqrt((fx / aniso) ** 2 + (fy * 1.0) ** 2)
    band = np.exp(-((np.log(np.maximum(r, 1e-6)) - np.log(np.sqrt(lo * hi))) ** 2)
                  / (2 * (np.log(hi / lo) / 2.2) ** 2))
    band[0, 0] = 0
    w = rng.standard_normal((n, n))
    out = np.real(np.fft.ifft2(np.fft.fft2(w) * band))
    return out / (out.std() + 1e-12)


def scratches(rng, count, length, n=SIZE, horizontal_bias=0.0):
    """Thin tiling scratch lines (values 0..1)."""
    img = np.zeros((n, n))
    for _ in range(count):
        x, y = rng.uniform(0, n, 2)
        ang = rng.normal(0, 0.25) if rng.random() < horizontal_bias else rng.uniform(0, np.pi)
        L = rng.uniform(0.3, 1.0) * length
        t = np.linspace(0, L, int(L * 2))
        bend = rng.normal(0, 0.002)
        xs = (x + np.cos(ang + bend * t) * t).astype(int) % n
        ys = (y + np.sin(ang + bend * t) * t).astype(int) % n
        strength = rng.uniform(0.3, 1.0)
        img[ys, xs] = np.maximum(img[ys, xs], strength)
    # soften by one pixel (tiling blur)
    return (img + np.roll(img, 1, 0) * 0.35 + np.roll(img, 1, 1) * 0.35) / 1.7


def normal_from_height(h, strength):
    """Tangent-space normal map from a height field (periodic gradients)."""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    nx, ny, nz = -dx * strength, dy * strength, np.ones_like(h)
    l = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    return np.stack([nx / l, ny / l, nz / l], -1) * 0.5 + 0.5


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def make(name, base_lin, metal, rough, seed):
    """Return dict of uint8 maps: color(RGB), normal(RGB), roughness(L), metalness(L)."""
    rng = np.random.default_rng(seed)
    base = np.array(base_lin)
    n = SIZE
    if name == "polymer":
        # injection-moulded pistol frame: very fine matte grain, faint flow marks
        grain = noise(rng, 110, 240)
        flow = noise(rng, 2, 7, aniso=4.0)
        height = grain * 0.5
        col = base * (1 + 0.05 * grain + 0.05 * flow)[..., None]
        r = rough + 0.04 * grain - 0.03 * flow
        nrm = normal_from_height(height, 0.3)
    elif name == "stipple":
        # grip panel: dense raised pebble texture
        peb = np.tanh(noise(rng, 26, 44) * 1.8)
        fine = noise(rng, 120, 240)
        height = peb * 1.6 + fine * 0.2
        col = base * (1 + 0.10 * peb + 0.04 * fine)[..., None]
        r = rough + 0.06 * peb
        nrm = normal_from_height(height, 1.5)
    elif name == "stock":
        # moulded synthetic stock: fine pebbled/stippled surface + gentle mottling
        pebble = noise(rng, 90, 200)
        pebble = np.tanh(pebble * 1.4)
        mottle = noise(rng, 2, 6)
        speck = (noise(rng, 90, 200) > 2.6).astype(float)
        height = pebble * 0.8 + noise(rng, 18, 40) * 0.08
        col = base * 0.7 * (1 + 0.03 * mottle + 0.04 * pebble)[..., None] + speck[..., None] * 0.012
        r = rough + 0.05 * pebble - 0.02 * mottle
        nrm = normal_from_height(height, 0.35)
    elif name == "rubber":
        # recoil pad: matte rubber, soft fine grain, slight dust
        grain = noise(rng, 50, 140)
        dust = np.clip(noise(rng, 3, 10), 0, None)
        height = grain
        col = base * (1 + 0.08 * grain)[..., None] + dust[..., None] * 0.012
        r = rough + 0.03 * grain + 0.03 * dust
        nrm = normal_from_height(height, 0.35)
    elif name == "metal":
        # parkerized / bead-blasted steel: crisp grain, light handling wear, scratches
        grain = noise(rng, 70, 200)
        blotch = noise(rng, 3, 9)
        wear = np.clip(noise(rng, 4, 12) - 1.3, 0, None)
        scr = scratches(rng, 45, 140)
        height = grain * 0.5 - scr * 0.6
        col = base * (1 + 0.08 * grain + 0.05 * blotch)[..., None]
        col = col + (wear * 0.05 + scr * 0.07)[..., None] * np.array([0.9, 0.92, 1.0])
        r = rough + 0.08 * grain - 0.12 * scr - 0.08 * wear
        m = metal + 0.2 * scr + 0.1 * wear
        nrm = normal_from_height(height, 0.28)
    elif name == "scope":
        # anodized aluminium tube: very fine satin grain, faint fingerprint smudges
        grain = noise(rng, 90, 220, aniso=3.0)
        smudge = np.clip(noise(rng, 5, 14), 0, None)
        scr = scratches(rng, 8, 110)
        height = grain * 0.4 - scr * 0.5
        col = base * (1 + 0.06 * grain)[..., None] + (scr * 0.05)[..., None]
        r = rough + 0.02 * grain + 0.06 * smudge - 0.08 * scr
        m = metal + 0.25 * scr
        nrm = normal_from_height(height, 0.12)
    elif name == "steel":
        # polished bolt / screws: brushed hairline streaks along U
        brush = noise(rng, 30, 220, aniso=25.0)
        streak = noise(rng, 2, 8, aniso=12.0)
        height = brush * 0.7
        col = base * (1 + 0.10 * brush + 0.07 * streak)[..., None]
        r = rough + 0.06 * brush + 0.05 * streak
        nrm = normal_from_height(height, 0.4)
    else:  # lens: coated glass, faint blue/purple bloom gradient + light dust
        fx, fy = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False),
                             np.linspace(0, 2 * np.pi, n, endpoint=False))
        tint = 0.5 + 0.5 * np.sin(fx) * np.cos(fy)
        dust = (noise(rng, 70, 180) > 2.8).astype(float)
        col = base * (1 + 0.3 * tint)[..., None] + np.array([0.04, 0.0, 0.06]) * tint[..., None]
        col = col + dust[..., None] * 0.05
        r = rough + dust * 0.4
        nrm = np.full((n, n, 3), [0.5, 0.5, 1.0])
    if name not in ("metal", "scope"):
        m = np.full((n, n), metal)
    return {
        "color": u8(to_srgb(col)),
        "normal": u8(nrm),
        "roughness": u8(r),
        "metalness": u8(m),
    }
