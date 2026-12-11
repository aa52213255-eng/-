"""Side-profile distance field of the pistol for the game's hand solver.
Writes pistol_sdf.json: 2D signed distance d (photo px), half width hw and edge
radius r on a grid, plus the photo->model mapping. The game turns it into a
3D rounded-extrusion distance so fingers can wrap the grip without going in."""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rifle_model"))
import sdfkit as sk
src = open(os.path.join(HERE, "build_pistol.py")).read()
ns = {}
for name in ("FRAME", "GUARD_HOLE"):
    i = src.index(name + " = ["); j = src.index("]", src.index("(", i) + 1)
    while src[j + 1] != "\n": j = src.index("]", j + 1)
    exec(src[i:j + 1], ns)
SLIDE = [(222, 95.5), (225, 92), (495, 92), (497, 94), (497, 125.6), (227, 125.6), (222, 120.5)]
BASE = [(447.5, 274.2), (501, 274.2), (501, 283), (497.5, 286.5), (452, 286.5), (447.5, 282.5)]
STEP = 2.0
u = np.arange(206, 530 + STEP / 2, STEP); v = np.arange(70, 300 + STEP / 2, STEP)
frame = np.maximum(sk.poly(ns["FRAME"], u, v, round_out=1.2), -sk.poly(ns["GUARD_HOLE"], u, v, round_out=2.5))
d = np.minimum(np.minimum(frame, sk.poly(SLIDE, u, v)), sk.poly(BASE, u, v))
U, V = np.meshgrid(u, v, indexing="ij")
grip, guard, slide = (V > 149) & (U >= 397), (V > 149) & (U < 397), V < 126
hw = ndi.gaussian_filter(np.where(grip, 21.0, np.where(guard, 10.5, np.where(slide, 18.5, 18.2))), 3)
rr = ndi.gaussian_filter(np.where(grip, 7.0, np.where(guard, 3.5, 1.6)), 3)
out = {"S": 0.000676, "XC": 359.5, "YB": 286.5, "u0": float(u[0]), "v0": float(v[0]), "h": STEP, "nu": len(u), "nv": len(v),
       "d": np.round(d, 2).ravel().tolist(), "hw": np.round(hw, 2).ravel().tolist(), "r": np.round(rr, 2).ravel().tolist()}
path = os.path.join(sys.argv[1] if len(sys.argv) > 1 else HERE, "pistol_sdf.json")
json.dump(out, open(path, "w"), separators=(",", ":"))
print("grid", len(u), "x", len(v), "kb", os.path.getsize(path) // 1024)
