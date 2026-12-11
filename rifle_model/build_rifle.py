"""Bolt-action sniper rifle, modelled from the reference photo.

Coordinates while building are the photo's pixels: X = along the rifle
(muzzle to +X), Y = photo row (down), Z = width (+Z is the side facing the
camera, the bolt-handle side). On export Y is flipped to "up" and everything
is scaled to metres.

Run:  python3 build_rifle.py   -> rifle.glb, rifle.obj, rifle.mtl, textures/*.png
"""
import json
import struct
import os
import numpy as np
from PIL import Image
import io
import textures as tex

OUT = os.path.dirname(os.path.abspath(__file__))
SCALE = 0.0019  # metres per photo pixel

MATERIALS = {
    #            base colour (linear-ish RGB)   metallic rough
    "stock":   ((0.070, 0.073, 0.075), 0.0, 0.85),
    "rubber":  ((0.030, 0.030, 0.030), 0.0, 0.95),
    "metal":   ((0.085, 0.088, 0.095), 0.7, 0.45),
    "scope":   ((0.045, 0.046, 0.050), 0.5, 0.35),
    "steel":   ((0.420, 0.430, 0.450), 0.9, 0.30),
    "lens":    ((0.060, 0.110, 0.180), 0.9, 0.08),
}

# moving parts kept as their own meshes; they reuse another material's textures
ALIAS = {"bolt_metal": "metal", "bolt_steel": "steel", "port_steel": "steel", "ring_metal": "metal"}
parts = {m: {"v": [], "f": [], "n": 0} for m in [*MATERIALS, *ALIAS]}


def add(mat, V, F, flat=False):
    """Add a closed part. Winding is fixed so normals point outward."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    F = F[area > 1e-9]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ctr = V.mean(axis=0)
    vol = np.einsum("ij,ij->i", a - ctr, np.cross(b - ctr, c - ctr)).sum()
    if vol < 0:
        F = F[:, ::-1]
    if flat:  # unweld -> hard edges
        V = V[F.reshape(-1)]
        F = np.arange(len(V)).reshape(-1, 3)
    p = parts[mat]
    p["v"].append(V)
    p["f"].append(F + p["n"])
    p["n"] += len(V)


def frame(axis):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return axis, u, v


def lathe(mat, origin, axis, profile, seg=28):
    """Revolve (t, r) pairs around `axis`. Repeat a point to get a hard edge."""
    origin = np.asarray(origin, float)
    axis, u, v = frame(axis)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    circ = np.outer(np.cos(th), u) + np.outer(np.sin(th), v)
    V, F = [], []
    for t, r in profile:
        V.append(origin + axis * t + circ * r)
    V = np.concatenate(V)
    for i in range(len(profile) - 1):
        if profile[i] == profile[i + 1]:
            continue
        for j in range(seg):
            k = (j + 1) % seg
            a, b = i * seg + j, i * seg + k
            c, d = (i + 1) * seg + j, (i + 1) * seg + k
            F += [(a, b, d), (a, d, c)]
    add(mat, V, F)


def cyl(mat, origin, axis, t0, t1, r, seg=24, bevel=0.6):
    b = min(bevel, r * 0.4, (t1 - t0) * 0.4)
    lathe(mat, origin, axis, [
        (t0, 0), (t0, r - b), (t0, r - b), (t0 + b, r), (t0 + b, r),
        (t1 - b, r), (t1 - b, r), (t1, r - b), (t1, r - b), (t1, 0)], seg)


def loft(mat, rings, flat=False):
    """Skin a list of equal-sized point rings and cap both ends."""
    rings = [np.asarray(r, float) for r in rings]
    m = len(rings[0])
    V = list(np.concatenate(rings))
    F = []
    for i in range(len(rings) - 1):
        for j in range(m):
            k = (j + 1) % m
            a, b = i * m + j, i * m + k
            c, d = (i + 1) * m + j, (i + 1) * m + k
            F += [(a, b, d), (a, d, c)]
    for idx in (0, len(rings) - 1):  # caps get their own vertices (hard edge)
        ring = rings[idx]
        base = len(V)
        V += list(ring)
        V.append(ring.mean(axis=0))
        for j in range(m):
            F.append((base + j, base + (j + 1) % m, base + m))
    add(mat, np.array(V), F, flat)


def box(mat, x0, x1, y0, y1, z0, z1):
    c = lambda x: np.array([[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]])
    loft(mat, [c(x0), c(x1)], flat=True)


def tube(mat, path, radius, seg=14):
    """Round bar swept along a polyline (radius may be a list)."""
    path = np.asarray(path, float)
    rad = np.broadcast_to(np.asarray(radius, float), (len(path),))
    rings = []
    for i, p in enumerate(path):
        d = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        _, u, v = frame(d)
        th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        rings.append(p + rad[i] * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v)))
    loft(mat, rings)


def sphere(mat, c, r, seg=16):
    n = 9
    prof = [(-r * np.cos(np.pi * i / n), r * np.sin(np.pi * i / n)) for i in range(n + 1)]
    lathe(mat, c, (0, 1, 0), prof, seg)


def interp(x, table):
    xs, ys = zip(*table)
    return np.interp(x, xs, ys)


def section(x, top, bot, half_w, n, m=28, zc=0.0):
    """Super-ellipse cross-section (rounded box) at station x."""
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    cy, hy = (top + bot) / 2, (bot - top) / 2
    s, c = np.sin(th), np.cos(th)
    y = cy + hy * np.sign(s) * np.abs(s) ** (2 / n)
    z = zc + half_w * np.sign(c) * np.abs(c) ** (2 / n)
    return np.stack([np.full(m, x), y, z], axis=1)


# ---------------------------------------------------------------- stock
AXIS_Y = 62.0   # bore line (photo row)
SCOPE_Y = 33.0  # scope centre line

TOP = [(5, 77), (12, 75), (22, 74), (148, 74), (156, 76), (163, 80), (170, 83),
       (178, 82), (186, 79), (194, 75.5), (204, 71), (212, 66), (220, 61.5),
       (228, 60), (560, 60)]
BOT = [(5, 146), (12, 152), (24, 155), (48, 150), (60, 148), (72, 144), (84, 140),
       (96, 137), (108, 134), (120, 130), (132, 127), (140, 127), (148, 130),
       (156, 135), (163, 138.5), (170, 139.5), (175, 136), (180, 127), (186, 116),
       (192, 107), (198, 103.5), (204, 102), (228, 100.5), (276, 100), (300, 98),
       (348, 94), (400, 92), (480, 91), (545, 89.3), (552, 87), (556, 83), (558.5, 76)]
WID = [(5, 8.0), (10, 9.3), (22, 9.8), (130, 9.8), (150, 9.0), (170, 8.3),
       (190, 9.5), (215, 11.0), (250, 11.8), (450, 11.8), (540, 11.0),
       (552, 9.8), (556, 8.0), (558.5, 5.0)]
POW = [(5, 2.6), (22, 3.0), (130, 2.8), (165, 2.2), (200, 2.6), (240, 3.4),
       (540, 3.4), (558.5, 2.4)]


def stock_rings(x0, x1, shrink=1.0, extra=()):
    keys = {x for x, _ in TOP + BOT + WID if x0 <= x <= x1}
    keys |= set(np.arange(np.ceil(x0 / 4) * 4, x1, 4.0)) | {x0, x1} | set(extra)
    out = []
    for x in sorted(keys):
        out.append(section(x, interp(x, TOP), interp(x, BOT),
                           interp(x, WID) * shrink, interp(x, POW)))
    return out


# rubber recoil pad, two spacer plates, then the stock proper
pad = stock_rings(5, 14)
pad.insert(0, section(4, 82, 142, 6.0, 2.4))   # rounded heel
loft("rubber", pad)
loft("stock", stock_rings(14.4, 17.2, 0.95))
loft("rubber", stock_rings(17.6, 20.6, 1.0))
loft("stock", stock_rings(21, 558.5))

# sling studs / butt hook hardware
cyl("metal", (56, 0, 0), (0, 1, 0), 147, 156, 2.4)
cyl("metal", (56, 156.5, 0), (0, 0, 1), -2.2, 2.2, 3.0)
cyl("metal", (487, 0, 0), (0, 1, 0), 89, 96, 2.0)
cyl("metal", (517, 0, 0), (0, 1, 0), 88.5, 95.5, 2.0)

# --------------------------------------------------- receiver and barrel
X = (1, 0, 0)
o = (0, AXIS_Y, 0)
# receiver body
lathe("metal", o, X, [(243, 0), (243, 8.6), (243, 8.6), (244, 9.5), (244, 9.5),
                      (333, 9.5), (333, 9.5), (334, 9.0), (334, 9.0), (336, 9.0), (336, 0)])
# recoil lug + barrel (heavy contour, light taper) with recessed crown
lathe("metal", o, X, [(336, 0), (336, 8.8), (336, 8.8), (352, 8.6), (560, 7.6),
                      (648, 7.2), (648, 7.2), (650, 6.6), (650, 6.6), (650, 5.2),
                      (650, 5.2), (647, 4.4), (647, 4.4), (647, 2.2), (647, 2.2),
                      (630, 2.2), (630, 0)], seg=32)
# bolt shroud / cocking piece behind the receiver
lathe("bolt_metal", o, X, [(218, 0), (218, 4.6), (218, 4.6), (220, 6.4), (232, 7.0),
                      (238, 7.6), (238, 7.6), (243.5, 7.6), (243.5, 0)])
# ejection port with the bright bolt body showing through
box("rubber", 284, 317, AXIS_Y - 4.6, AXIS_Y + 1.5, 7.2, 9.55)          # dark open action
box("port_steel", 284, 317, AXIS_Y - 4.4, AXIS_Y + 1.3, 9.5, 9.75)   # bolt seen through the port (hidden when open)
cyl("bolt_steel", o, X, 236, 330, 6.6)                               # bolt body, slides out the back
box("metal", 282, 284, AXIS_Y - 5.4, AXIS_Y + 2.2, 7.0, 9.9)
box("metal", 317, 319, AXIS_Y - 5.4, AXIS_Y + 2.2, 7.0, 9.9)
# bolt handle: out of the receiver, swept down and back, ball knob
tube("bolt_metal", [(247, AXIS_Y, 6), (247.5, AXIS_Y + 3, 14), (249, AXIS_Y + 12, 20),
               (251, AXIS_Y + 24, 23.5), (252, AXIS_Y + 32, 24.5)],
     [3.0, 3.0, 2.7, 2.4, 2.4])
sphere("bolt_metal", (252.3, AXIS_Y + 36.5, 24.8), 5.6)

# trigger guard, floor plate and trigger
gz = 4.2
outer = [(206, 100), (207.5, 110), (212, 117.5), (219, 121), (240, 121),
         (247, 118), (251, 111), (253, 100)]
inner = [(209.5, 100), (211, 109), (214.5, 115), (220, 117.8), (239, 117.8),
         (244, 115.5), (247.5, 110), (249.5, 100)]
rings = []
for (xo, yo), (xi, yi) in zip(outer, inner):
    rings.append([(xo, yo, -gz), (xo, yo, gz), (xi, yi, gz), (xi, yi, -gz)])
loft("metal", rings, flat=True)
box("metal", 250, 302, 97.6, 101.2, -7.0, 7.0)          # hinged floor plate
tube("metal", [(231, 100, 0), (230, 105, 0), (230.5, 110, 0), (233, 114, 0)],
     [2.0, 1.7, 1.5, 1.2], seg=10)

# ----------------------------------------------------------------- scope
s = (0, SCOPE_Y, 0)
lathe("scope", s, X, [
    (192, 0), (192, 10.5), (192, 10.5), (188.5, 12.2), (188.5, 12.2),   # recessed lens seat
    (188.5, 14.2), (188.5, 14.2), (190, 14.8), (190, 14.8),              # rubber eyepiece ring
    (197, 14.8), (197, 14.8), (198, 14.2), (236, 14.2), (242, 13.4),
    (248, 12.4), (248, 12.4), (249, 13.2), (249, 13.2),                  # power ring
    (261, 13.2), (261, 13.2), (262, 10.0), (262, 10.0),
    (354, 10.0), (360, 10.6), (396, 16.2), (402, 17.2), (402, 17.2),     # objective bell
    (438, 17.5), (438, 17.5), (440.5, 17.0), (440.5, 17.0), (440.5, 15.2),
    (440.5, 15.2), (434, 14.6), (434, 0)], seg=36)
lathe("lens", s, X, [(191.6, 0), (191.6, 10.4), (192.6, 10.4), (192.6, 0)], seg=36)
lathe("lens", s, X, [(433.4, 0), (433.4, 14.5), (434.4, 14.5), (434.4, 0)], seg=36)
# power-ring grip ribs
for k in range(12):
    a = 2 * np.pi * k / 12
    cy_, cz_ = SCOPE_Y + 13.0 * np.sin(a), 13.0 * np.cos(a)
    cyl("scope", (0, cy_, cz_), X, 250.5, 259.5, 1.1, seg=8, bevel=0.3)

# turret saddle with elevation (top), windage (bolt side) and focus (far side)
box("scope", 288, 316, SCOPE_Y - 11.5, SCOPE_Y + 11.5, -11.5, 11.5)
cyl("scope", (302, SCOPE_Y, 0), (0, -1, 0), 11.5, 15.0, 8.6)
cyl("scope", (302, SCOPE_Y, 0), (0, -1, 0), 15.0, 24.0, 7.6, bevel=1.2)
cyl("scope", (302, SCOPE_Y, 0), (0, 0, 1), 11.5, 14.5, 8.6)
cyl("scope", (302, SCOPE_Y, 0), (0, 0, 1), 14.5, 22.5, 7.6, bevel=1.2)
cyl("scope", (302, SCOPE_Y, 0), (0, 0, -1), 11.5, 14.0, 8.6)
cyl("scope", (302, SCOPE_Y, 0), (0, 0, -1), 14.0, 20.0, 7.0, bevel=1.2)

# two rings with bases sitting on the receiver
for rx in (268, 346):
    cyl("ring_metal", s, X, rx - 5, rx + 5, 12.4, bevel=0.8)
    box("ring_metal", rx - 5, rx + 5, SCOPE_Y + 9, AXIS_Y - 11.6, -6.5, 6.5)
    box("ring_metal", rx - 5, rx + 5, SCOPE_Y - 1.6, SCOPE_Y + 1.6, -14.6, 14.6)   # clamp ears
    box("metal", rx - 7, rx + 7, AXIS_Y - 11.8, AXIS_Y - 8.0, -7.2, 7.2)     # base
    for sz in (-1, 1):
        cyl("ring_metal", (rx, SCOPE_Y, sz * 13.2), (0, -1, 0), 1.2, 2.6, 1.5, seg=10, bevel=0.3)

# ------------------------------------------------------- collect + export
# real-world size of one texture tile, in metres, per material
TILE = {"stock": 0.07, "rubber": 0.05, "metal": 0.05, "scope": 0.06, "steel": 0.03, "lens": 0.04}
NODE_NAMES = {"stock": "Stock", "rubber": "RecoilPad", "metal": "Metal",
              "scope": "Scope", "steel": "Screws", "lens": "Lens",
              "bolt_metal": "BoltHandle", "bolt_steel": "BoltBody", "port_steel": "BoltPort",
              "ring_metal": "ScopeRings"}
# points the game animates around (photo pixels): bolt axis, knob, ejection port, grip, fore-end, muzzle
ANCHORS = {"axis": (0, AXIS_Y, 0), "knob": (252.3, AXIS_Y + 36.5, 24.8), "port": (300, AXIS_Y - 2, 11),
           "load": (300, AXIS_Y - 9, 9), "grip": (178, 108, 9), "fore": (410, 93, -3), "muzzle": (652, AXIS_Y, 0)}
CENTRE = None


def to_model(p):
    """Photo-pixel point -> exported model coordinates (call after finish())."""
    return ((np.asarray(p, float) - CENTRE) * np.array([1, -1, 1]) * SCALE).tolist()


def box_uv(V, N, F, tile):
    """Box-projection UVs. Each triangle is projected along its dominant axis;
    vertices shared by differently-projected triangles are split. Normals stay
    the smooth ones computed before the split, so shading is unchanged."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    axis = np.abs(fn).argmax(axis=1)
    key = F * 3 + axis[:, None]
    uniq, inv = np.unique(key.reshape(-1), return_inverse=True)
    src = uniq // 3
    ax = uniq % 3
    V2, N2 = V[src], N[src]
    pick = {0: (2, 1), 1: (0, 2), 2: (0, 1)}
    UV = np.zeros((len(src), 2))
    for a, (i, j) in pick.items():
        sel = ax == a
        UV[sel, 0] = V2[sel, i] / tile
        UV[sel, 1] = -V2[sel, j] / tile
    return V2, N2, UV, inv.reshape(-1, 3)


def finish():
    global CENTRE
    out = {}
    allv = np.concatenate([np.concatenate(p["v"]) for p in parts.values() if p["v"]])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    centre = np.array([(lo[0] + hi[0]) / 2, hi[1], 0.0])   # origin: mid-length, lowest point
    CENTRE = centre
    for m, p in parts.items():
        if not p["v"]:
            continue
        V = np.concatenate(p["v"]) - centre
        V = V * np.array([1, -1, 1]) * SCALE              # photo-down -> Y up
        F = np.concatenate(p["f"])[:, ::-1]               # mirror flips winding
        N = np.zeros_like(V)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for i in range(3):
            np.add.at(N, F[:, i], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        V, N, UV, F = box_uv(V, N, F, TILE[ALIAS.get(m, m)])
        out[m] = (V.astype(np.float32), N.astype(np.float32),
                  UV.astype(np.float32), F.astype(np.uint32))
    return out


def make_textures(folder):
    """Generate every map, save PNGs (for Roblox SurfaceAppearance) and return
    PNG bytes for the GLB: color, normal, and packed metallic-roughness."""
    os.makedirs(folder, exist_ok=True)
    packed = {}
    for seed, (name, (col, metal, rough)) in enumerate(MATERIALS.items()):
        maps = tex.make(name, col, metal, rough, seed=100 + seed)
        files = {}
        for kind, arr in maps.items():
            mode = "RGB" if arr.ndim == 3 else "L"
            Image.fromarray(arr, mode).save(os.path.join(folder, f"{name}_{kind}.png"), optimize=True)
        mr = np.zeros((*maps["roughness"].shape, 3), np.uint8)
        mr[..., 1], mr[..., 2] = maps["roughness"], maps["metalness"]   # glTF: G=rough, B=metal
        for kind, arr in (("color", maps["color"]), ("normal", maps["normal"]), ("mr", mr)):
            b = io.BytesIO()
            Image.fromarray(arr, "RGB").save(b, "PNG", optimize=True)
            files[kind] = b.getvalue()
        packed[name] = files
    return packed


def write_glb(meshes, pngs, path):
    buf = bytearray()
    views, accessors, mats, meshes_js, nodes = [], [], [], [], []
    images, textures_js = [], []
    tix = {}

    def align():
        while len(buf) % 4:
            buf.append(0)

    def push(arr, target, ctype, atype, minmax=False):
        align()
        views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": arr.nbytes, "target": target})
        buf.extend(arr.tobytes())
        acc = {"bufferView": len(views) - 1, "componentType": ctype,
               "count": int(arr.size if atype == "SCALAR" else len(arr)), "type": atype}
        if minmax:
            acc["min"], acc["max"] = arr.min(axis=0).tolist(), arr.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    def image(data, name):
        align()
        views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)})
        buf.extend(data)
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png", "name": name})
        textures_js.append({"sampler": 0, "source": len(images) - 1, "name": name})
        return len(textures_js) - 1

    for name, (V, N, UV, F) in meshes.items():
        base = ALIAS.get(name, name)
        if base not in tix:   # moving parts share their base material's textures
            t = pngs[base]
            tix[base] = [image(t["color"], base + "_color"), image(t["mr"], base + "_metalRough"),
                         image(t["normal"], base + "_normal")]
        ci, mi, ni = tix[base]
        mats.append({"name": name, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": ci}, "metallicRoughnessTexture": {"index": mi},
            "metallicFactor": 1.0, "roughnessFactor": 1.0},
            "normalTexture": {"index": ni, "scale": 1.0}})
        prim = {"attributes": {"POSITION": push(V, 34962, 5126, "VEC3", True),
                               "NORMAL": push(N, 34962, 5126, "VEC3"),
                               "TEXCOORD_0": push(UV, 34962, 5126, "VEC2")},
                "indices": push(F.reshape(-1), 34963, 5125, "SCALAR"),
                "material": len(mats) - 1}
        meshes_js.append({"name": NODE_NAMES[name], "primitives": [prim]})
        nodes.append({"mesh": len(meshes_js) - 1, "name": NODE_NAMES[name]})
    nodes.insert(0, {"name": "SniperRifle", "children": list(range(1, len(nodes) + 1))})
    gltf = {"asset": {"version": "2.0", "generator": "build_rifle.py"},
            "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": nodes, "meshes": meshes_js, "materials": mats,
            "textures": textures_js, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": len(buf)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    align()
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(buf)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(buf), 0x004E4942) + bytes(buf))


def write_obj(meshes, path):
    base = os.path.splitext(path)[0]
    with open(base + ".mtl", "w") as f:
        for name, (col, metal, rough) in MATERIALS.items():
            f.write(f"newmtl {name}\nKd 1 1 1\n"
                    f"Ks {metal * 0.5:.3f} {metal * 0.5:.3f} {metal * 0.5:.3f}\n"
                    f"Ns {(1 - rough) * 200:.1f}\nd 1\nillum 2\n"
                    f"map_Kd textures/{name}_color.png\n"
                    f"norm textures/{name}_normal.png\n"
                    f"map_Pr textures/{name}_roughness.png\n"
                    f"map_Pm textures/{name}_metalness.png\n\n")
    with open(path, "w") as f:
        f.write(f"mtllib {os.path.basename(base)}.mtl\n")
        off = 1
        for name, (V, N, UV, F) in meshes.items():
            f.write(f"o {NODE_NAMES[name]}\n")
            f.writelines(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in V)
            f.writelines(f"vt {t[0]:.5f} {1 - t[1]:.5f}\n" for t in UV)
            f.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in N)
            f.write(f"usemtl {ALIAS.get(name, name)}\n")
            for a, b, c in F + off:
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
            off += len(V)


if __name__ == "__main__":
    meshes = finish()
    pngs = make_textures(os.path.join(OUT, "textures"))
    write_glb(meshes, pngs, os.path.join(OUT, "rifle.glb"))
    write_obj(meshes, os.path.join(OUT, "rifle.obj"))
    allv = np.concatenate([m[0] for m in meshes.values()])
    tris = {NODE_NAMES[k]: len(m[3]) for k, m in meshes.items()}
    size = allv.max(axis=0) - allv.min(axis=0)
    print(f"triangles={sum(tris.values())} per_part={tris} size_m={size.round(3).tolist()}")
    print(f"glb_mb={os.path.getsize(os.path.join(OUT, 'rifle.glb')) / 1e6:.2f}")
    print("done")
