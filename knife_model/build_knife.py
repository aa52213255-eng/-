"""Fixed-blade combat knife (clip point, saw-back spine, black rubber handle),
modelled from the reference photo with the signed-distance kit.

Units while building are millimetres: x along the knife (tip at +x, guard at 0),
y up (spine), z across.  Run:  python3 build_knife.py [web_dir]
"""
import os, shutil, sys
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rifle_model"))
import sdfkit as sk
import meshkit as mk

S = 0.001
MATS = {
    "kblade":  ((0.62, 0.63, 0.66), 1.0, 0.24, "steel",  0.035),
    "khandle": ((0.020, 0.020, 0.021), 0.0, 0.80, "rubber", 0.030),
}
parts = []


def emit(name, mat, g, sd, tris):
    V, F, N = sk.mesh(g, sd, tris)
    parts.append(mk.finish_part(name, mat, V * S, F, MATS, N))
    print(f"  {name}: {len(F)} tris")


# ---------------------------------------------------------------- blade
print("blade")
BLADE = [(-3, -16.5), (-3, 17), (96, 17), (120, 14.3), (150, 8.3), (168, 3.4), (176.5, 0.8), (170, -3.2), (155, -10),
         (135, -15.5), (110, -18), (60, -18.6), (9, -17.6), (7, -15.5), (4, -16.5)]
g = sk.Grid(-6, 180, -23, 22, -4, 4, 0.3)
sd2 = sk.poly(BLADE, g.x, g.y, round_out=0.4)
X2, Y2 = np.meshgrid(g.x, g.y, indexing="ij")
inside = np.clip(-sd2, 0, None)
edge_bevel = 2.2 * np.clip(inside / 12.0, 0.035, 1)          # main grind up from the cutting edge
clip_bevel = 2.2 * np.clip(inside / 6.5, 0.035, 1)           # false edge along the clip point
half_w = np.where(Y2 < 3, edge_bevel, np.where(X2 > 97, clip_bevel, 2.2))
half_w = np.where(X2 < 10, 2.2, half_w)                      # unsharpened ricasso by the guard
half_w = ndi.gaussian_filter(half_w.astype(np.float32), 2.5)
blade = sk.extrude_z(g, sd2, half_w, 0.15)
for x in np.arange(32, 94, 5.2):                             # saw teeth on the spine
    blade = np.maximum(blade, -sk.cyl_z(g, x, 17.9, 2.1, -6, 6))
emit("Blade", "kblade", g, blade, 9000)

# ---------------------------------------------------------------- handle
print("handle")
HANDLE = [(7, 15.5), (3.5, 19.5), (-6, 19.8), (-12, 15.6), (-40, 15), (-80, 14.2), (-112, 14.6), (-126, 13), (-133, 8),
          (-135.5, -2), (-133.5, -14), (-137, -22.5), (-131, -27.5), (-120, -24.8), (-108, -19.2), (-90, -17), (-70, -18.6),
          (-52, -17), (-38, -16), (-28, -18.2), (-20, -24.5), (-12.5, -33), (-3, -34.2), (4.5, -29), (7.5, -20)]
g = sk.Grid(-142, 12, -39, 24, -14, 14, 0.4)
X2, Y2 = np.meshgrid(g.x, g.y, indexing="ij")
guard = X2 > -15
half_w = ndi.gaussian_filter(np.where(guard, 8.0, 11.5).astype(np.float32), 5)
edge_r = ndi.gaussian_filter(np.where(guard, 3.0, 7.0).astype(np.float32), 5)
handle = sk.extrude_z(g, sk.poly(HANDLE, g.x, g.y, round_out=2.0, round_in=3.0), half_w, edge_r)
for x in np.arange(-110, -24, 6.0):                          # grip ribs down both sides
    handle = np.maximum(handle, -np.maximum(sk.box(g, x, x + 1.7, -40, 40, -30, 30), 10.5 - np.abs(g.Z)))
emit("Handle", "khandle", g, handle, 9000)

print("rivets")
g = sk.Grid(-112, -30, -9, 6, -13, 13, 0.3)
riv = np.minimum(sk.cyl_z(g, -38, 0, 3.6, -11.9, 11.9, 0.5), sk.cyl_z(g, -104, -2.5, 3.6, -11.9, 11.9, 0.5))
emit("Rivets", "kblade", g, riv, 1200)

META = {"grip": [-0.072, -0.001, 0.0], "tip": [0.1765, 0.001, 0.0]}

if __name__ == "__main__":
    pngs = mk.make_textures(MATS, os.path.join(HERE, "textures"), seed0=500)
    mk.write_glb(parts, pngs, os.path.join(HERE, "knife.glb"), "Knife")
    mk.write_obj(parts, MATS, os.path.join(HERE, "knife.obj"))
    allv = np.concatenate([p["V"] for p in parts])
    print("triangles", sum(len(p["F"]) for p in parts), "size_m", (allv.max(0) - allv.min(0)).round(3).tolist())
    if len(sys.argv) > 1:
        web = sys.argv[1]
        mk.write_web(parts, META, os.path.join(web, "knife_mesh.json"))
        for m in MATS:
            for k in ("color", "normal", "roughness", "metalness"):
                shutil.copy(os.path.join(HERE, "textures", f"{m}_{k}.png"), os.path.join(web, "tex", f"{m}_{k}.png"))
        print("web export ok")
