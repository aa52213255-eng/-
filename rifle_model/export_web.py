"""Export the rifle for the web game as served file types only:
rifle_mesh.json (geometry, base64 arrays) + tex/*.png (maps)."""
import base64, json, os, shutil, sys
import numpy as np
import build_rifle as br

dest = sys.argv[1]
meshes = br.finish()
out = {"parts": []}
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
for name, (V, N, UV, F) in meshes.items():
    out["parts"].append({"name": br.NODE_NAMES[name], "mat": br.ALIAS.get(name, name),
                         "pos": b64(V), "nrm": b64(N), "uv": b64(UV), "idx": b64(F.reshape(-1))})
out["meta"] = {k: br.to_model(v) for k, v in br.ANCHORS.items()}
os.makedirs(os.path.join(dest, "tex"), exist_ok=True)
with open(os.path.join(dest, "rifle_mesh.json"), "w") as f:
    json.dump(out, f, separators=(",", ":"))
for name in br.MATERIALS:
    for kind in ("color", "normal", "roughness", "metalness"):
        shutil.copy(os.path.join(br.OUT, "textures", f"{name}_{kind}.png"), os.path.join(dest, "tex", f"{name}_{kind}.png"))
print("parts", len(out["parts"]), "json_kb", os.path.getsize(os.path.join(dest, "rifle_mesh.json")) // 1024)
