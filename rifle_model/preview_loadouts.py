"""Write preview GLBs of the rifle with different attachment sets (for renders)."""
import os, sys
import numpy as np
import build_attachments as ba
import build_rifle as br
import meshkit as mk

out = sys.argv[1]
rifle = ba.RIFLE
base = [{"name": br.NODE_NAMES[k], "mat": br.ALIAS.get(k, k), "V": v[0], "N": v[1], "UV": v[2], "F": v[3]} for k, v in rifle.items()]
SETS = {
    "a": (["muzzle_suppressor", "scope_long", "mag_extended", "stock_cheekpad", "bipod"], ["Scope", "Lens", "ScopeRings"]),
    "b": (["muzzle_compensator", "scope_reddot", "mag_quick"], ["Scope", "Lens", "ScopeRings"]),
    "c": (["muzzle_flash_hider"], []),
}
for key, (atts, hide) in SETS.items():
    ps = [p for p in base if p["name"] not in hide] + [p for p in ba.parts if p["name"].split("/")[0] in atts]
    mats = sorted({p["mat"] for p in ps})
    mk.write_glb(ps, mk.load_textures(os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures"), mats), os.path.join(out, f"loadout_{key}.glb"))
print("ok")
