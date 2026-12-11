"""One-piece skinned human hand + forearm for the first-person view.

The hand is modelled as a single smooth solid (a signed distance field built from
tapered bones, palm pads and a forearm), meshed, and bound to a skeleton so the
fingers bend like a real hand instead of being separate rigid pieces.

Hand space (right hand, metres): wrist at the origin, +X pinky side, +Y back of the
hand, +Z toward the elbow. Fingers point along -Z, the palm faces -Y.
Output: ../sniper_game/hand_mesh.json  (vertices, normals, colours, skin weights, bones, colliders)
"""
import base64, json, os, sys
import numpy as np
from skimage import measure
import fast_simplification

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sniper_game", "hand_mesh.json")
H = 0.0007                                   # voxel size
rng = np.random.default_rng(7)


def norm(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


# ----------------------------------------------------------------- skeleton
# four fingers: knuckle position, yaw (fan-out, degrees), phalanx lengths, radii at knuckle / joints / tip
FINGERS = {
    "index":  dict(mcp=(-0.0305, 0.0010, -0.0940), yaw=-5.0, L=(0.044, 0.026, 0.023), r=(0.0102, 0.0092, 0.0083, 0.0072)),
    "middle": dict(mcp=(-0.0095, 0.0015, -0.0990), yaw=-1.0, L=(0.048, 0.030, 0.024), r=(0.0104, 0.0094, 0.0084, 0.0073)),
    "ring":   dict(mcp=( 0.0115, 0.0010, -0.0950), yaw= 3.5, L=(0.044, 0.028, 0.023), r=(0.0098, 0.0088, 0.0079, 0.0069)),
    "pinky":  dict(mcp=( 0.0305, 0.0000, -0.0860), yaw= 9.0, L=(0.034, 0.020, 0.021), r=(0.0088, 0.0078, 0.0071, 0.0062)),
}
THUMB = dict(cmc=(-0.0250, -0.0050, -0.0230), dir=norm((-0.60, -0.20, -0.77)), back=(-0.55, 0.80, 0.10),
             L=(0.044, 0.032, 0.027), r=(0.0128, 0.0108, 0.0097, 0.0084))


def frame(direction, back):
    """Rotation whose -Z runs along the bone and +Y is the back (nail) side."""
    z = -norm(direction); y = np.asarray(back, float); y = norm(y - z * np.dot(y, z)); x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


BONES = []          # name, parent, 3x3 rest rotation, head position


def add_bone(name, parent, R, head):
    BONES.append(dict(name=name, parent=parent, R=np.asarray(R, float), head=np.asarray(head, float)))
    return len(BONES) - 1


add_bone("hand", -1, np.eye(3), (0, 0, 0))
add_bone("forearm", 0, np.eye(3), (0, 0, 0.004))
CHAINS = {}         # finger name -> list of (bone index, head, tail, r_head, r_tail)
for name, f in FINGERS.items():
    a = np.radians(f["yaw"]); d = np.array([np.sin(a), 0, -np.cos(a)]); R = frame(d, (0, 1, 0))
    p = np.array(f["mcp"], float); parent = 0; chain = []
    for j in range(3):
        b = add_bone(f"{name}{j + 1}", parent, R, p); q = p + d * f["L"][j]
        chain.append((b, p.copy(), q.copy(), f["r"][j], f["r"][j + 1])); p = q; parent = b
    CHAINS[name] = chain
R = frame(THUMB["dir"], THUMB["back"]); p = np.array(THUMB["cmc"], float); parent = 0; chain = []
for j in range(3):
    b = add_bone(f"thumb{j + 1}", parent, R, p); q = p + THUMB["dir"] * THUMB["L"][j]
    chain.append((b, p.copy(), q.copy(), THUMB["r"][j], THUMB["r"][j + 1])); p = q; parent = b
CHAINS["thumb"] = chain


# ------------------------------------------------------------ distance field
x = np.arange(-0.105, 0.062, H, dtype=np.float32)
y = np.arange(-0.060, 0.052, H, dtype=np.float32)
z = np.arange(-0.200, 0.262, H, dtype=np.float32)
X, Y, Z = x[:, None, None], y[None, :, None], z[None, None, :]


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cone(a, b, ra, rb, px=None, py=None, pz=None):
    """Capsule from a to b whose radius goes from ra to rb."""
    px = X if px is None else px; py = Y if py is None else py; pz = Z if pz is None else pz
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32); ab = b - a
    t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1] + (pz - a[2]) * ab[2]) / float(ab @ ab), 0, 1)
    dx = px - (a[0] + t * ab[0]); dy = py - (a[1] + t * ab[1]); dz = pz - (a[2] + t * ab[2])
    return np.sqrt(dx * dx + dy * dy + dz * dz) - (ra + (rb - ra) * t)


def ellipsoid(c, r, px=None, py=None, pz=None):
    px = X if px is None else px; py = Y if py is None else py; pz = Z if pz is None else pz
    k = np.sqrt(((px - c[0]) / r[0]) ** 2 + ((py - c[1]) / r[1]) ** 2 + ((pz - c[2]) / r[2]) ** 2)
    return (k - 1) * min(r)


def palm_sd(px=None, py=None, pz=None):
    """Flat rounded slab: narrow and thin at the wrist, wide at the knuckles, slightly arched."""
    px = X if px is None else px; py = Y if py is None else py; pz = Z if pz is None else pz
    t = np.clip(-pz / 0.094, 0, 1)
    hx = 0.0290 + 0.0125 * t; hy = 0.0120 + 0.0022 * np.sin(t * np.pi) + 0.0005 * t; r = 0.0105
    arch = 0.0030 * (px / 0.04) ** 2                       # edges of the palm curl toward the palmar side
    qx = np.abs(px - 0.0005) - hx + r; qy = np.abs(py + arch) - hy + r
    dxy = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    front = -0.0935 - 0.012 * (1 - ((px + 0.008) / 0.046) ** 2)   # knuckle line is an arc, furthest at the middle finger
    dz = np.maximum(front - pz, pz - 0.012)
    return np.maximum(dxy, dz - 0.004) + 0.0 * dz


def fingers_sd(px=None, py=None, pz=None, only=None):
    out = None
    for name, chain in CHAINS.items():
        if only and name != only: continue
        if not only and name == "thumb": continue
        d = None
        for (_, a, b, ra, rb) in chain:
            c = cone(a, b, ra, rb, px, py, pz); d = c if d is None else np.minimum(d, c)
        # joints are a little thicker than the shafts; the pad under the fingertip is fuller
        back = BONES[chain[0][0]]["R"][:, 1]
        for k, (_, a, b, ra, rb) in enumerate(chain[1:]):
            d = smin(d, ellipsoid(a + back * 0.0006, (ra * 1.06, ra * 1.04, ra * 1.25), px, py, pz), 0.002)
        _, a, b, ra, rb = chain[2]
        d = smin(d, ellipsoid(a + (b - a) * 0.62 - back * 0.0012, (rb * 1.12, rb * 0.95, rb * 1.7), px, py, pz), 0.002)
        out = d if out is None else np.minimum(out, d)
    return out


def nail_centres():
    """(name, centre, half-width, half-length, across axis, along axis, back axis)"""
    res = []
    for name, chain in CHAINS.items():
        _, a, b, ra, rb = chain[2]; Rm = BONES[chain[0][0]]["R"]
        res.append((name, a + (b - a) * 0.70 + Rm[:, 1] * rb * 0.86, rb * 0.80, np.linalg.norm(b - a) * 0.36, Rm[:, 0], -Rm[:, 2], Rm[:, 1]))
    return res


def nails_sd(px=None, py=None, pz=None):
    px = X if px is None else px; py = Y if py is None else py; pz = Z if pz is None else pz
    out = None
    for (_, c, hw, hl, ax, al, bk) in nail_centres():
        u = (px - c[0]) * ax[0] + (py - c[1]) * ax[1] + (pz - c[2]) * ax[2]
        v = (px - c[0]) * al[0] + (py - c[1]) * al[1] + (pz - c[2]) * al[2]
        w = (px - c[0]) * bk[0] + (py - c[1]) * bk[1] + (pz - c[2]) * bk[2]
        w = w + 0.35 * u * u / hw                                    # the plate curves round the finger
        k = np.sqrt((u / hw) ** 2 + (v / hl) ** 2 + (w / 0.0016) ** 2)
        d = (k - 1) * 0.0016
        out = d if out is None else np.minimum(out, d)
    return out


def forearm_sd(px=None, py=None, pz=None):
    px = X if px is None else px; py = Y if py is None else py; pz = Z if pz is None else pz
    t = np.clip(pz / 0.25, 0, 1); s = t * t * (3 - 2 * t)
    a = 0.0290 + 0.0150 * s; b = 0.0190 + 0.0180 * s
    k = np.sqrt((px / a) ** 2 + (py / b) ** 2)
    d = (k - 1) * np.minimum(a, b)
    return np.maximum(d, np.maximum(-0.012 - pz, pz - 0.2555))


def hand_sd(px=None, py=None, pz=None):
    args = (px, py, pz)
    d = palm_sd(*args)
    # pads: thumb ball, little-finger edge, the row under the knuckles; knuckles on the back; wrist bone
    tc = np.array(THUMB["cmc"]) + THUMB["dir"] * 0.020 + np.array([0.004, -0.006, 0.0])
    d = smin(d, ellipsoid(tc, (0.0175, 0.0135, 0.0290), *args), 0.010)
    d = smin(d, ellipsoid((0.0290, -0.0080, -0.0400), (0.0125, 0.0115, 0.0330), *args), 0.008)
    d = smin(d, ellipsoid((0.0010, -0.0100, -0.0860), (0.0370, 0.0075, 0.0110), *args), 0.006)
    for name, f in FINGERS.items():
        m = np.array(f["mcp"]); d = smin(d, ellipsoid(m + (0, 0.0075, 0.002), (0.0092, 0.0070, 0.0105), *args), 0.006)
    hollow = ellipsoid((-0.004, -0.0195, -0.050), (0.0200, 0.0085, 0.0300), *args)        # the cup of the palm
    d = -smin(-d, hollow, 0.006)
    d = smin(d, fingers_sd(*args), 0.0075)
    d = smin(d, fingers_sd(*args, only="thumb"), 0.0085)
    d = smin(d, forearm_sd(*args), 0.014)
    d = smin(d, ellipsoid((0.0255, 0.0125, 0.0100), (0.0085, 0.0070, 0.0100), *args), 0.006)
    return np.minimum(d, nails_sd(*args))


print("field", len(x), len(y), len(z)); sys.stdout.flush()
SD = hand_sd()
V, F, _, _ = measure.marching_cubes(SD, 0.0, spacing=(H, H, H))
V = V + np.array([x[0], y[0], z[0]])
print("raw", len(V), len(F)); sys.stdout.flush()
V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=46000, agg=5)
V = V.astype(np.float64); print("mesh", len(V), len(F))


# normals from the field itself: smooth, no faceting
def grad(P, e=0.0006):
    g = np.zeros_like(P)
    for i in range(3):
        d = np.zeros(3); d[i] = e
        g[:, i] = hand_sd(P[:, 0] + d[0], P[:, 1] + d[1], P[:, 2] + d[2]) - hand_sd(P[:, 0] - d[0], P[:, 1] - d[1], P[:, 2] - d[2])
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


N = grad(V)


# ------------------------------------------------------------- skin weights
def sstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


NB = len(BONES); W = np.zeros((len(V), NB))
# which finger does each vertex sit on, and how far along it
chain_d = {}; chain_s = {}
for name, chain in CHAINS.items():
    a0 = chain[0][1]; d = norm(chain[0][2] - chain[0][1])
    chain_s[name] = (V - a0) @ d
    dd = None
    for (_, a, b, ra, rb) in chain:
        c = cone(a, b, ra, rb, V[:, 0], V[:, 1], V[:, 2]); dd = c if dd is None else np.minimum(dd, c)
    chain_d[name] = dd
names4 = list(FINGERS); names5 = names4 + ["thumb"]
own = np.argmin(np.stack([chain_d[n] for n in names5], 1), 1)      # nearest digit (4 = thumb)
for fi, name in enumerate(names4):
    chain = CHAINS[name]; s = chain_s[name]; m = own == fi
    L1 = FINGERS[name]["L"][0]; L2 = L1 + FINGERS[name]["L"][1]; r0 = FINGERS[name]["r"][0]
    w1 = sstep(-r0 * 1.15, r0 * 0.75, s)              # hand -> first phalanx across the knuckle
    w2 = sstep(L1 - r0 * 0.9, L1 + r0 * 0.9, s)
    w3 = sstep(L2 - r0 * 0.8, L2 + r0 * 0.8, s)
    W[m, chain[0][0]] = (w1 * (1 - w2))[m]; W[m, chain[1][0]] = (w2 * (1 - w3))[m]; W[m, chain[2][0]] = w3[m]
finger_w = W.sum(1)
# thumb: its first bone lives inside the ball of the thumb, so influence falls off with distance from the bone
chain = CHAINS["thumb"]; s = chain_s["thumb"]; L1 = THUMB["L"][0]; L2 = L1 + THUMB["L"][1]
dT = chain_d["thumb"] + 0.0105                       # roughly distance from the bone axis
infl = np.where(own == 4, 1.0, 1 - sstep(0.0125, 0.0250, dT)) * sstep(-0.004, 0.012, s) * (1 - finger_w)
w2 = sstep(L1 - 0.010, L1 + 0.008, s); w3 = sstep(L2 - 0.008, L2 + 0.008, s)
W[:, chain[0][0]] = infl * (1 - w2); W[:, chain[1][0]] = infl * w2 * (1 - w3); W[:, chain[2][0]] = infl * w3
rest = 1 - W.sum(1)
wf = sstep(-0.014, 0.022, V[:, 2])                    # hand -> forearm across the wrist
W[:, 1] = rest * wf; W[:, 0] = rest * (1 - wf)
idx = np.argsort(-W, 1)[:, :4]; wt = np.take_along_axis(W, idx, 1); wt = wt / wt.sum(1, keepdims=True)


# ------------------------------------------------------------------ colours
def lin(c): return np.array(c, float) ** 2.2


def noise3(P, f, seed):
    r = np.random.default_rng(seed); out = np.zeros(len(P))
    for _ in range(6):
        k = r.normal(size=3) * f; out += np.sin(P @ k + r.uniform(0, 6.28))
    return out / 6


base = lin((0.74, 0.52, 0.405)); palm_c = lin((0.83, 0.59, 0.51)); red = lin((0.74, 0.44, 0.38)); nail_c = lin((0.90, 0.74, 0.69))
dark = lin((0.56, 0.37, 0.30))
C = np.tile(base, (len(V), 1))
palmar = sstep(-0.15, 0.55, -N[:, 1]) * (1 - wf)
C = C + (palm_c - C) * palmar[:, None] * 0.85
C = C * (1 + 0.07 * noise3(V, 130, 1)[:, None]) * (1 + 0.04 * noise3(V, 420, 2)[:, None])
flush = np.zeros(len(V))                              # knuckles, joints and fingertips are redder
for fi, name in enumerate(names4 + ["thumb"]):
    chain = CHAINS[name]; s = chain_s[name]; on = (own == fi)
    Ls = np.cumsum([0] + [np.linalg.norm(c[2] - c[1]) for c in chain])
    for j, sj in enumerate(Ls[:3] if name != "thumb" else Ls[1:3]):
        band = np.exp(-((s - sj) / 0.0065) ** 2) * on
        flush += band * 0.55 * (1 - palmar)
        for off in (-0.0022, 0.0, 0.0022):               # skin folds over the joint (back) and flexion creases (palm side)
            line = np.exp(-((s - sj - off) / 0.00055) ** 2) * on * (0.0 if (j == 0 and name != "thumb") else 1.0)
            C = C * (1 - 0.30 * line * (1 - palmar))[:, None]
        crease = np.exp(-((s - sj + 0.001) / 0.0007) ** 2) * on * palmar
        C = C * (1 - 0.22 * crease)[:, None]
    flush += sstep(Ls[3] - 0.014, Ls[3], s) * on * 0.45 * palmar
C = C + (red - C) * np.clip(flush, 0, 1)[:, None] * 0.38
# palm lines
for (p0, p1, wd) in [((-0.036, -0.074), (0.036, -0.066), 0.0009), ((-0.034, -0.062), (0.022, -0.040), 0.0009), ((-0.030, -0.066), (-0.006, -0.008), 0.0010)]:
    p0 = np.array(p0); p1 = np.array(p1); ab = p1 - p0; q = V[:, [0, 2]] - p0
    t = np.clip(q @ ab / (ab @ ab), 0, 1); dist = np.linalg.norm(q - t[:, None] * ab, axis=1)
    C = C * (1 - 0.20 * np.exp(-(dist / wd) ** 2) * palmar * sstep(-0.1, 0.02, -V[:, 2] - 0.0))[:, None]
nd = nails_sd(V[:, 0], V[:, 1], V[:, 2]); nailm = 1 - sstep(0.00025, 0.0007, nd)
C = C + (nail_c - C) * nailm[:, None]
rim = np.exp(-((nd - 0.0007) / 0.0004) ** 2) * (1 - palmar); C = C * (1 - 0.22 * rim)[:, None]     # cuticle shadow
# soft shading baked in: creases between the fingers, round the knuckles and in the cup of the palm are darker and redder
occ = np.clip(hand_sd(*(V + N * 0.0045).T) / 0.0045, 0, 1) * np.clip(hand_sd(*(V + N * 0.011).T) / 0.011, 0, 1) ** 0.5
C = C * (0.5 + 0.5 * occ)[:, None] * np.array([1.0, 0.94, 0.9]) ** (1 - occ)[:, None]
C = np.clip(C, 0, 1)

# planar UVs (metres) for the tiling pore normal map
UV = np.stack([V[:, 0], V[:, 2]], 1) / 0.03

# -------------------------------------------------------------- colliders
COL = []          # bone, centre (hand space), radius
for name, chain in CHAINS.items():
    for (b, a, bb, ra, rb) in chain:
        soft = 0.5 if (name == "thumb" and b == chain[0][0]) else 0.97     # the web and ball of the thumb are soft: they mould round what is held
        for t in (0.12, 0.5, 0.9):
            COL.append((b, (a + (bb - a) * t).tolist(), float((ra + (rb - ra) * t) * soft)))
# the palm touches things with its rim: the pads under the knuckles and the little-finger edge.
# Its hollow and the ball of the thumb are soft and mould round what is held, so they carry no colliders.
for px_ in (-0.029, -0.010, 0.010, 0.029):
    COL.append((0, [px_, -0.0035, -0.084], 0.0110))
for pz_ in (-0.060, -0.036, -0.014):
    COL.append((0, [0.027, -0.0045, pz_], 0.0115))


def b64(a, t): return base64.b64encode(np.ascontiguousarray(a.astype(t)).tobytes()).decode()


data = dict(
    units="m", verts=len(V), tris=len(F),
    position=b64(V, np.float32), normal=b64(N, np.float32), color=b64(C, np.float32), uv=b64(UV, np.float32),
    index=b64(F, np.uint32), skinIndex=b64(idx, np.uint16), skinWeight=b64(wt, np.float32),
    bones=[dict(name=b["name"], parent=b["parent"], head=b["head"].tolist(), rot=b["R"].T.reshape(-1).tolist()) for b in BONES],  # rot: column-major 3x3
    colliders=[dict(bone=int(b), c=[float(v) for v in c], r=r) for (b, c, r) in COL],
    palm=dict(centre=[0.0, -0.0145, -0.052], normal=[0, -1, 0]),
)
json.dump(data, open(OUT, "w"))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB; bones", NB, "colliders", len(COL))
