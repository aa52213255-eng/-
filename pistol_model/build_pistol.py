"""Polymer-frame service pistol (tan frame, black slide), modelled from the reference photo.

Built as signed-distance solids (see rifle_model/sdfkit.py) so holes, grooves and
rounded edges are real geometry. Coordinates while building are the photo's pixels:
x along the gun (muzzle at low x), y down, z across (+z = the side facing the camera,
the gun's left side). Export turns that into metres with the muzzle along +X and Y up.

Run:  python3 build_pistol.py [web_dir]   -> pistol.glb / .obj / .mtl, textures/*.png
                                             and, with web_dir, pistol_mesh.json + tex/
"""
import os, shutil, sys
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rifle_model"))
import sdfkit as sk
import meshkit as mk

S = 0.000676          # metres per photo pixel (slide = 186 mm)
XC, YB = 359.5, 286.5  # export origin: mid-length, bottom of the magazine

#            linear colour             metal rough style      tile(m)
MATS = {
    "ptan":   ((0.185, 0.128, 0.082), 0.0, 0.72, "polymer", 0.030),
    "pgrip":  ((0.160, 0.108, 0.068), 0.0, 0.86, "stipple", 0.022),
    "pslide": ((0.026, 0.025, 0.025), 0.6, 0.44, "scope",  0.050),
    "pblack": ((0.016, 0.016, 0.017), 0.0, 0.58, "rubber",  0.030),
    "psteel": ((0.090, 0.092, 0.098), 0.9, 0.34, "steel",   0.030),
}
parts = []


def emit(name, mat, g, sd, tris):
    V, F, N = sk.mesh(g, sd, tris)
    V = (np.array([XC, YB, 0.0]) - V) * S          # (XC-x, YB-y, -z): three mirrors -> flip winding
    parts.append(mk.finish_part(name, mat, V, F[:, ::-1], MATS, -N))
    print(f"  {name}: {len(F)} tris")


def pt(p):
    return [(XC - p[0]) * S, (YB - p[1]) * S, -p[2] * S]


# ------------------------------------------------------------------ frame
FRAME = [(222, 128), (223, 126), (497, 126), (499.5, 127.5), (500, 131), (498.5, 134.5), (494, 137.5),
         (487, 141.5), (481.5, 147.5), (478, 155), (477, 163), (478, 170), (481, 178), (484.5, 186),
         (490, 197), (496, 207), (500.5, 215), (506, 224.5), (510.5, 233), (514, 242.5), (516, 252),
         (516.5, 260), (515, 267), (511.5, 271.5), (506, 273.5), (441, 273.8), (435.5, 271.5), (431, 266),
         (424.5, 252), (418, 238), (412, 221), (406, 204), (400.5, 188), (331, 188), (326, 186.5),
         (323, 183), (322, 177), (322, 150), (319, 147), (224, 146.5), (222, 144.5)]
GUARD_HOLE = [(336, 153), (338.5, 150), (392, 149.5), (394.5, 159), (398, 177), (396, 181.5), (340, 181.5), (336, 178.5)]
MAG_BODY = [(410, 158), (450, 158), (492.5, 274.5), (452.5, 274.5)]
PANEL = [(417, 181.5), (464, 174), (469.5, 177.5), (500, 244), (499.5, 252.5), (495, 256), (448.5, 257), (444, 253), (416, 188)]

print("frame")
g = sk.Grid(219, 520, 123, 278, -25, 25, 0.5)
X2, Y2 = np.meshgrid(g.x, g.y, indexing="ij")
grip_zone = (Y2 > 149) & (X2 >= 397)
guard_zone = (Y2 > 149) & (X2 < 397)
half_w = ndi.gaussian_filter(np.where(grip_zone, 21.0, np.where(guard_zone, 10.5, 18.2)).astype(np.float32), 6)
edge_r = ndi.gaussian_filter(np.where(grip_zone, 7.0, np.where(guard_zone, 3.5, 1.6)).astype(np.float32), 6)
frame = sk.extrude_z(g, sk.poly(FRAME, g.x, g.y, round_out=1.2, round_in=2.5), half_w, edge_r)
frame = sk.rcut(frame, sk.poly(GUARD_HOLE, g.x, g.y, round_out=2.5)[:, :, None], 1.6)
# accessory rail: a groove along each side of the dust cover and one cross slot underneath
frame = np.maximum(frame, -np.maximum(np.maximum(np.abs(g.Y - 135.1) - 1.5, g.X - 301), 16.5 - np.abs(g.Z)))
frame = np.maximum(frame, -sk.box(g, 256.5, 260.5, 142.6, 152, -30, 30))
for y in np.arange(154.5, 184, 3.2):          # grooves on the front of the trigger guard
    frame = np.maximum(frame, -sk.box(g, 315, 323.1, y, y + 1.3, -12, 12))
for sz in (-1, 1):                             # thumb rests above the grip panels
    frame = sk.rcut(frame, sk.sphere(g, 446, 157, sz * 36.2, 17.5), 0.8)
frame = np.maximum(frame, -np.maximum(sk.extrude_z(g, sk.poly(MAG_BODY, g.x, g.y), 15.2, 1.5), 263 - g.Y))  # magazine well


def ridges(line, n, half_len, r=1.15):
    """Raised cross ridges along a strap (points interpolated along a polyline)."""
    global frame
    line = np.array(line, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    for t in np.linspace(0, seg[-1], n):
        cx, cy = np.interp(t, seg, line[:, 0]), np.interp(t, seg, line[:, 1])
        i0, i1 = np.searchsorted(g.x, [cx - 3, cx + 3]); j0, j1 = np.searchsorted(g.y, [cy - 3, cy + 3])
        sub = sk.cyl_z(g, cx, cy, r, -half_len, half_len, 0.6)[i0:i1, j0:j1]
        frame[i0:i1, j0:j1] = np.minimum(frame[i0:i1, j0:j1], sub)


frame = np.array(np.broadcast_to(frame, (len(g.x), len(g.y), len(g.z))), dtype=np.float32, order='C')
ridges([(404.5, 199), (412, 221), (418, 238), (424.5, 252), (427.5, 259)], 13, 11.5)
ridges([(490.5, 198), (496, 207), (500.5, 215), (506, 224.5), (510.5, 233), (514, 242.5), (515.6, 250)], 14, 12.5)
emit("Frame", "ptan", g, frame, 20000)

# stippled side panels: the frame skin pushed out a little inside the panel outline
print("grip panels")
i0, i1 = np.searchsorted(g.x, [411, 506]); j0, j1 = np.searchsorted(g.y, [169, 262])
pg = sk.Grid(g.x[i0], g.x[i1 - 1], g.y[j0], g.y[j1 - 1], -25, 25, 0.5)
panel2 = sk.poly(PANEL, pg.x, pg.y, round_out=3.0)
panel = sk.rint(panel2[:, :, None], frame[i0:i0 + len(pg.x), j0:j0 + len(pg.y)] - 0.55, 0.5)
panel = np.maximum(panel, 6 - np.abs(pg.Z))                                    # two shells, not a solid slab
emit("GripPanels", "pgrip", pg, panel, 3000)
del frame

# ------------------------------------------------------------------ slide
print("slide")
g = sk.Grid(219, 500, 79, 128, -21, 21, 0.4)
side = sk.poly([(222, 95.5), (225, 92), (495, 92), (497, 94), (497, 125.6), (227, 125.6), (222, 120.5)], g.x, g.y, round_out=0.6)
cross = sk.poly([(127, -18.5), (127, 18.5), (98.5, 18.5), (92, 13.2), (92, -13.2), (98.5, -18.5)], g.y, g.z, round_out=0.5)
slide = sk.rint(sk.extrude_z(g, side, 30, 0.1), cross[None, :, :], 0.7)
for x in np.arange(433, 492, 7.4):            # rear cocking serrations
    slide = np.maximum(slide, -np.maximum(sk.box(g, x, x + 2.7, 97.5, 124, -30, 30), 17.3 - np.abs(g.Z)))
slide = sk.rcut(slide, sk.box(g, 401, 440, 80, 108.5, -30, -5.5, 1.2), 0.5)   # ejection port (right side)
slide = sk.rcut(slide, sk.box(g, 401, 440, 80, 97.5, -30, 7.5, 1.2), 0.5)     # ...opening over the top
slide = sk.rcut(slide, sk.cyl_x(g, 104, 0, 11.3, 214, 230), 0.5)              # barrel hole in the nose
slide = sk.rcut(slide, sk.cyl_x(g, 117.4, 0, 5.6, 214, 228), 0.4)             # recoil-rod hole
front_sight = sk.extrude_z(g, sk.poly([(229, 93), (238.2, 93), (238.2, 83.3), (235.6, 83.3)], g.x, g.y), 3.3, 0.5)
rear = sk.extrude_z(g, sk.poly([(476, 93), (488, 93), (488, 82.4), (479.2, 82.4), (476, 86.5)], g.x, g.y), 9.6, 0.7)
rear = np.maximum(rear, -sk.box(g, 470, 495, 70, 87.6, -2.7, 2.7))            # sight notch
slide = np.minimum(slide, np.minimum(front_sight, rear))
# slim slot + raised bar: extractor behind the port
slide = np.minimum(slide, sk.box(g, 441, 458, 101.5, 105, -19.1, -17.5, 0.5))
emit("Slide", "pslide", g, slide, 14000)
del slide

# ------------------------------------------------- barrel + recoil rod
print("barrel")
g = sk.Grid(218, 444, 90, 124, -14.5, 14.5, 0.4)
barrel = sk.cyl_x(g, 104, 0, 10.5, 221.6, 402, 0.9)
barrel = sk.rcut(barrel, sk.cyl_x(g, 104, 0, 6.7, 210, 250), 0.6)             # bore
barrel = np.minimum(barrel, sk.box(g, 399.5, 441, 92.5, 113, -13, 13, 1.2))   # chamber block seen through the port
barrel = np.minimum(barrel, sk.cyl_x(g, 117.4, 0, 4.7, 223.2, 348, 0.8))      # recoil-spring guide rod
emit("Barrel", "psteel", g, barrel, 3500)

# ------------------------------------------------------------------ controls
print("controls")
g = sk.Grid(333, 476, 125, 187, -24.5, 24.5, 0.35)
stop = sk.extrude_z(g, sk.poly([(395, 128.3), (410, 127.6), (416, 129.6), (416.6, 133), (412.5, 136.4), (401, 136.4), (396, 134.6)],
                               g.x, g.y, round_out=1.0), 1.5, 0.5, zc=19.3)   # slide stop lever, left side
for x in (405.5, 408.5, 411.5):
    stop = np.minimum(stop, sk.box(g, x, x + 1.4, 129, 135.5, 20.3, 21.5, 0.3))
take = sk.rint(sk.poly([(336.6, 130.2), (340.2, 128.6), (344.2, 138), (340.6, 139.6)], g.x, g.y, round_out=0.8)[:, :, None],
               np.abs(np.abs(g.Z) - 18.8) - 1.2, 0.4)                          # takedown lever, both sides
ctrl = np.minimum(stop, take)
for (cx, cy, r, hl) in [(372, 141, 2.5, 18.7), (373, 131.2, 2.0, 18.7), (470, 164, 2.3, 21.2)]:   # frame pins
    ctrl = np.minimum(ctrl, sk.cyl_z(g, cx, cy, r, -hl, hl, 0.4))
catch = sk.box(g, 398.5, 409, 171.5, 183.5, 18.5, 22.8, 1.0)                   # magazine catch
for y in (174, 177, 180):
    catch = np.maximum(catch, -sk.box(g, 397, 410, y, y + 1.1, 22.2, 24))
ctrl = np.minimum(ctrl, np.minimum(catch, sk.box(g, 400, 407, 173, 182, -21.8, -18.5, 0.8)))
emit("Controls", "pblack", g, ctrl, 3500)

print("trigger")
g = sk.Grid(371, 396, 146, 185, -5.5, 5.5, 0.3)
trig = sk.extrude_z(g, sk.poly([(376, 149.5), (390.5, 149.5), (392.5, 158), (390.5, 166), (386, 174), (381.5, 181.5), (377.2, 180.2),
                                (379.3, 172), (381.2, 165), (380.3, 158), (375.5, 154)], g.x, g.y, round_out=1.0, round_in=2.0), 3.4, 1.3)
emit("Trigger", "pblack", g, trig, 1200)

print("magazine")
g = sk.Grid(404, 506, 152, 290, -23, 23, 0.5)
mag = sk.extrude_z(g, sk.poly(MAG_BODY, g.x, g.y, round_out=1.0), 14.2, 2.2)
mag = np.maximum(mag, 160.5 - g.Y)
base = sk.extrude_z(g, sk.poly([(447.5, 274.2), (501, 274.2), (501, 283), (497.5, 286.5), (452, 286.5), (447.5, 282.5)], g.x, g.y, round_out=1.2), 20.4, 2.0)
mag = np.minimum(mag, base)
for sz in (-1, 1):                               # witness holes up the back of the tube are skipped; add side ribs
    mag = np.minimum(mag, sk.box(g, 452, 498, 277.5, 279, sz * 20.2 - 0.7, sz * 20.2 + 0.7, 0.4))
emit("Magazine", "pblack", g, mag, 2500)

# ------------------------------------------------------------------ export
META = {k: pt(v) for k, v in {
    "muzzle": (220, 104, 0), "port": (420, 96, -15), "grip": (462, 205, 0), "support": (445, 240, 0),
    "magwell": (472, 276, 0), "sightRear": (482, 82.4, 0), "sightFront": (236.5, 83.3, 0), "trigger": (384, 149, 0)}.items()}
META["slideTravel"] = 64 * S
d = np.array([492.5 - 450, 274.5 - 158.0]); d /= np.linalg.norm(d)
META["magAxis"] = [-d[0], -d[1], 0.0]            # direction the magazine drops, in model space

if __name__ == "__main__":
    pngs = mk.make_textures(MATS, os.path.join(HERE, "textures"))
    mk.write_glb(parts, pngs, os.path.join(HERE, "pistol.glb"), "Pistol")
    mk.write_obj(parts, MATS, os.path.join(HERE, "pistol.obj"))
    allv = np.concatenate([p["V"] for p in parts])
    print("triangles", sum(len(p["F"]) for p in parts), "size_m", (allv.max(0) - allv.min(0)).round(3).tolist(),
          "glb_mb", round(os.path.getsize(os.path.join(HERE, "pistol.glb")) / 1e6, 2))
    if len(sys.argv) > 1:
        web = sys.argv[1]
        mk.write_web(parts, META, os.path.join(web, "pistol_mesh.json"))
        for m in MATS:
            for k in ("color", "normal", "roughness", "metalness"):
                shutil.copy(os.path.join(HERE, "textures", f"{m}_{k}.png"), os.path.join(web, "tex", f"{m}_{k}.png"))
        print("web export ok")
