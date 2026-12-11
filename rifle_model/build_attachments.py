"""Attachments for the rifle: muzzle devices, scopes, magazines, cheek pad, bipod.

Uses the rifle builder's primitives and photo-pixel coordinates, so every part
drops straight onto the rifle model with no extra positioning.

Run:  python3 build_attachments.py [web_dir]  -> attachments.glb / .obj, and with
      web_dir, attach_mesh.json (parts named "<attachment>/<material>").
"""
import os, sys
import numpy as np
import build_rifle as br
import meshkit as mk
from build_rifle import lathe, cyl, box, loft, tube, sphere, section, AXIS_Y, SCALE

RIFLE = br.finish()                          # the bare rifle; also fixes br.CENTRE so parts share its origin
MATS = {m: (c, me, ro, m, br.TILE[m]) for m, (c, me, ro) in br.MATERIALS.items()}
X = (1, 0, 0)
BORE = (0, AXIS_Y, 0)
MUZZLE = 650
parts = []


def attachment(name):
    def deco(fn):
        for p in br.parts.values():
            p["v"].clear(); p["f"].clear(); p["n"] = 0
        fn()
        for m, p in br.parts.items():
            if p["v"]:
                V = (np.concatenate(p["v"]) - br.CENTRE) * np.array([1, -1, 1]) * SCALE
                parts.append(mk.finish_part(f"{name}/{m}", m, V, np.concatenate(p["f"])[:, ::-1], MATS))
        return fn
    return deco


def ring(mat, origin, axis, t0, t1, r_in, r_out, seg=28):
    """Hollow collar (closed loop profile)."""
    lathe(mat, origin, axis, [(t0, r_in), (t0, r_out), (t0, r_out), (t1, r_out), (t1, r_out), (t1, r_in), (t1, r_in), (t0, r_in)], seg)


# ------------------------------------------------------------ muzzle
@attachment("muzzle_suppressor")
def _():
    m = MUZZLE
    lathe("scope", BORE, X, [(m - 16, 0), (m - 16, 8.6), (m - 16, 8.6), (m - 13, 11.6), (m - 13, 11.6), (m + 108, 11.6), (m + 108, 11.6),
                             (m + 111, 10.4), (m + 111, 10.4), (m + 111, 4.2), (m + 111, 4.2), (m + 104, 3.4), (m + 104, 0)], seg=32)
    for t in (m - 9, m - 5.5, m - 2):                       # wrench flats / knurl rings at the rear
        ring("metal", BORE, X, t, t + 1.8, 11.2, 12.3, 32)
    ring("metal", BORE, X, m + 96, m + 99, 11.2, 12.0, 32)


@attachment("muzzle_compensator")
def _():
    m = MUZZLE
    lathe("metal", BORE, X, [(m - 14, 0), (m - 14, 8.4), (m - 14, 8.4), (m - 12, 9.6), (m - 12, 9.6), (m - 4, 9.6), (m - 4, 9.6), (m - 3, 8.2),
                             (m - 3, 8.2), (m + 2, 8.2), (m + 2, 8.2), (m + 3, 10.2), (m + 3, 10.2), (m + 40, 10.2), (m + 40, 10.2),
                             (m + 42, 9.0), (m + 42, 9.0), (m + 42, 4.2), (m + 42, 4.2), (m + 36, 3.6), (m + 36, 0)], seg=28)
    for x in (m + 8, m + 19, m + 30):                        # three ports each side and up top (dark insets)
        for sz in (-1, 1):
            box("rubber", x, x + 7, AXIS_Y - 5.5, AXIS_Y + 5.5, sz * 9.2 - 1.2, sz * 9.2 + 1.2)
        box("rubber", x + 1, x + 6, AXIS_Y - 10.5, AXIS_Y - 8.6, -3.8, 3.8)


@attachment("muzzle_flash_hider")
def _():
    m = MUZZLE
    lathe("metal", BORE, X, [(m - 14, 0), (m - 14, 8.2), (m - 14, 8.2), (m - 12, 9.2), (m - 12, 9.2), (m + 6, 9.2), (m + 6, 9.2), (m + 8, 7.6),
                             (m + 8, 7.6), (m + 8, 0)], seg=24)
    for k in range(5):                                       # open prongs
        a = 2 * np.pi * k / 5 + 0.3
        cy_, cz_ = AXIS_Y + 6.6 * np.sin(a), 6.6 * np.cos(a)
        cyl("metal", (0, cy_, cz_), X, m + 6, m + 34, 2.4, seg=10, bevel=0.6)
    ring("metal", BORE, X, m + 31, m + 35, 4.6, 9.2, 24)


# ------------------------------------------------------------ scopes
def scope(cy, tube_r, oc_r, obj_r, x_oc, x_bell, x_obj, x_end, turret_x, shade=0.0):
    s = (0, cy, 0)
    prof = [(x_oc + 4, 0), (x_oc + 4, oc_r - 4), (x_oc + 4, oc_r - 4), (x_oc, oc_r - 2.4), (x_oc, oc_r - 2.4), (x_oc, oc_r), (x_oc, oc_r),
            (x_oc + 9, oc_r + 0.5), (x_oc + 9, oc_r + 0.5), (x_oc + 10, oc_r - 0.2), (x_oc + 50, oc_r - 0.4), (x_oc + 58, tube_r + 2.4),
            (x_oc + 58, tube_r + 2.4), (x_oc + 59, tube_r + 3.3), (x_oc + 59, tube_r + 3.3), (x_oc + 72, tube_r + 3.3), (x_oc + 72, tube_r + 3.3),
            (x_oc + 73, tube_r), (x_oc + 73, tube_r), (x_bell, tube_r), (x_bell + 6, tube_r + 0.6), (x_obj - 6, obj_r - 1.2), (x_obj, obj_r - 0.2),
            (x_obj, obj_r - 0.2), (x_end, obj_r + shade), (x_end, obj_r + shade), (x_end + 2.5, obj_r - 0.5 + shade), (x_end + 2.5, obj_r - 0.5 + shade),
            (x_end + 2.5, obj_r - 2.4), (x_end + 2.5, obj_r - 2.4), (x_end - 6 - shade * 20, obj_r - 3.0), (x_end - 6 - shade * 20, 0)]
    lathe("scope", s, X, prof, seg=36)
    lathe("lens", s, X, [(x_oc + 3.6, 0), (x_oc + 3.6, oc_r - 4.1), (x_oc + 4.6, oc_r - 4.1), (x_oc + 4.6, 0)], seg=36)
    xl = x_end - 6.6 - shade * 20
    lathe("lens", s, X, [(xl, 0), (xl, obj_r - 3.1), (xl + 1, obj_r - 3.1), (xl + 1, 0)], seg=36)
    for k in range(12):                                      # power-ring ribs
        a = 2 * np.pi * k / 12
        cyl("scope", (0, cy + (tube_r + 3.1) * np.sin(a), (tube_r + 3.1) * np.cos(a)), X, x_oc + 60.5, x_oc + 70.5, 1.1, seg=8, bevel=0.3)
    t = tube_r + 1.6
    box("scope", turret_x - 15, turret_x + 15, cy - t, cy + t, -t, t)
    for axis, h in (((0, -1, 0), 15), ((0, 0, 1), 13), ((0, 0, -1), 9)):
        cyl("scope", (turret_x, cy, 0), axis, t, t + 3.5, tube_r - 1.0)
        cyl("scope", (turret_x, cy, 0), axis, t + 3.5, t + 3.5 + h, tube_r - 2.2, bevel=1.2)
    for rx in (268, 346):                                    # rings standing on the rifle's two bases
        cyl("metal", s, X, rx - 5.5, rx + 5.5, tube_r + 2.6, bevel=0.8)
        box("metal", rx - 5.5, rx + 5.5, cy + tube_r - 1, AXIS_Y - 11.6, -6.8, 6.8)
        box("metal", rx - 5.5, rx + 5.5, cy - 1.7, cy + 1.7, -(tube_r + 4.8), tube_r + 4.8)
        for sz in (-1, 1):
            cyl("steel", (rx, cy, sz * (tube_r + 3.4)), (0, -1, 0), 1.3, 2.8, 1.6, seg=10, bevel=0.3)


@attachment("scope_long")
def _():
    scope(cy=29.5, tube_r=11.4, oc_r=16.0, obj_r=21.0, x_oc=176, x_bell=372, x_obj=424, x_end=478, turret_x=305, shade=0.6)
    lathe("scope", (0, 29.5, 0), X, [(478, 20.4), (478, 22.4), (478, 22.4), (512, 22.4), (512, 22.4), (512, 20.9), (512, 20.9), (478, 20.4)], seg=36)  # sunshade


@attachment("scope_reddot")
def _():
    cy = 37.0
    box("metal", 262, 352, AXIS_Y - 15.0, AXIS_Y - 11.6, -7.4, 7.4)                 # short rail bridging the two bases
    for x in range(266, 350, 7):
        box("metal", x, x + 3.6, AXIS_Y - 16.2, AXIS_Y - 15.0, -7.4, 7.4)            # rail teeth
    box("metal", 288, 334, cy + 8, AXIS_Y - 16.0, -8.6, 8.6)                         # clamp block
    cyl("steel", (311, AXIS_Y - 20, 0), (0, 0, 1), 8.6, 13.5, 3.6, seg=12)          # clamp knob (bolt side)
    lathe("scope", (0, cy, 0), X, [(282, 9.2), (282, 12.2), (282, 12.2), (284, 13.0), (284, 13.0), (338, 13.0), (338, 13.0), (342, 12.2),
                                   (342, 12.2), (342, 9.2), (342, 9.2), (282, 9.2)], seg=32)   # open tube
    lathe("lens", (0, cy, 0), X, [(333, 0), (333, 9.4), (334, 9.4), (334, 0)], seg=32)
    lathe("lens", (0, cy, 0), X, [(288, 0), (288, 9.4), (289, 9.4), (289, 0)], seg=32)
    cyl("scope", (312, cy, 0), (0, -1, 0), 12.4, 18.5, 5.2, bevel=1.0)               # brightness dial on top
    cyl("scope", (300, cy, 0), (0, 0, 1), 12.4, 17.0, 4.6, bevel=1.0)                # battery cap


# ------------------------------------------------------------ magazines
def box_mag(depth, loop=False):
    top, rake = 99.0, 0.16                                   # slight forward rake like a real box magazine
    rings = []
    for y in (top, top + depth - 3, top + depth):
        sh = (y - top) * rake
        w = 7.4 if y < top + depth else 6.6
        rings.append([(258 + sh, y, -w), (258 + sh, y, w), (297 + sh, y, w), (297 + sh, y, -w)])
    loft("metal", rings, flat=True)
    sh = depth * rake
    box("rubber", 256.5 + sh, 298.5 + sh, top + depth, top + depth + 3.2, -8.0, 8.0)   # base pad
    for sz in (-1, 1):
        box("metal", 262, 294 + sh * 0.5, top + depth * 0.45, top + depth * 0.45 + 1.6, sz * 7.7 - 0.5, sz * 7.7 + 0.5)  # stiffening rib
    box("metal", 299, 304, 98.5, 106, -3.2, 3.2)                                       # magazine release paddle
    if loop:
        tube("rubber", [(270 + sh, top + depth + 3, 0), (268 + sh, top + depth + 13, 0), (277 + sh, top + depth + 19, 0),
                        (286 + sh, top + depth + 13, 0), (284 + sh, top + depth + 3, 0)], 1.7, seg=10)   # pull loop


@attachment("mag_extended")
def _():
    box_mag(46)


@attachment("mag_quick")
def _():
    box_mag(17, loop=True)


# ------------------------------------------------------------ stock / support
@attachment("stock_cheekpad")
def _():
    xs = np.arange(58, 141, 4.0)
    rings = [section(x, br.interp(x, br.TOP) - 5.5 * min(1, (x - 54) / 8, (144 - x) / 8), br.interp(x, br.TOP) + 24, 12.3, 3.2) for x in xs]
    loft("rubber", rings)
    for x in (70, 98, 126):                                  # retaining straps round the stock
        rings = [section(xx, br.interp(xx, br.TOP) - 6.3, br.interp(xx, br.BOT) + 1.2, 13.0, 3.4) for xx in (x, x + 6)]
        loft("stock", rings)
        box("metal", x + 0.5, x + 5.5, br.interp(x, br.TOP) + 6, br.interp(x, br.TOP) + 12, 12.6, 14.0)   # buckle


@attachment("bipod")
def _():
    box("metal", 498, 524, 89.5, 96.5, -7.5, 7.5)                                     # clamp on the fore-end stud
    cyl("steel", (511, 93, 0), (0, 0, 1), 7.5, 11.5, 3.4, seg=12)                    # tension knob
    for sz in (-1, 1):                                                                # legs folded forward under the barrel
        cyl("metal", (0, 93, sz * 9.5), X, 506, 516, 4.2, seg=12)                    # pivot
        tube("metal", [(512, 94, sz * 9.5), (560, 92.5, sz * 10.5)], 3.0, seg=12)    # upper leg
        tube("steel", [(556, 92.5, sz * 10.5), (604, 91, sz * 11.5)], 2.3, seg=12)   # telescoping lower leg
        cyl("metal", (0, 92.4, sz * 10.6), X, 554, 562, 3.7, seg=12)                 # leg lock collar
        sphere("rubber", (607, 91, sz * 11.6), 4.0)                                  # rubber foot


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    names = sorted({p["mat"] for p in parts})
    mk.write_glb(parts, mk.load_textures(os.path.join(here, "textures"), names), os.path.join(here, "attachments.glb"), "RifleAttachments")
    mk.write_obj(parts, MATS, os.path.join(here, "attachments.obj"))
    print("attachments:", sorted({p["name"].split("/")[0] for p in parts}), "triangles", sum(len(p["F"]) for p in parts))
    if len(sys.argv) > 1:
        mk.write_web(parts, {}, os.path.join(sys.argv[1], "attach_mesh.json"))
        print("web export ok")
