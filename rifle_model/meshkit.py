"""Shared export helpers: box-projected UVs, textures, GLB / OBJ / web-JSON writers.

A part is a dict: {"name": node name, "mat": material key, "V", "N", "F"} with
positions already in metres (Y up). A material table maps key ->
(linear base colour, metallic, roughness, texture style, tile size in metres).
"""
import base64, io, json, os, struct
import numpy as np
from PIL import Image
import textures as tex


def box_uv(V, N, F, tile):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    axis = np.abs(fn).argmax(axis=1)
    uniq, inv = np.unique((F * 3 + axis[:, None]).reshape(-1), return_inverse=True)
    src, ax = uniq // 3, uniq % 3
    V2, N2 = V[src], N[src]
    UV = np.zeros((len(src), 2))
    for a, (i, j) in {0: (2, 1), 1: (0, 2), 2: (0, 1)}.items():
        sel = ax == a
        UV[sel, 0] = V2[sel, i] / tile
        UV[sel, 1] = -V2[sel, j] / tile
    return V2, N2, UV, inv.reshape(-1, 3)


def smooth_normals(V, F):
    N = np.zeros_like(V, dtype=float)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def finish_part(name, mat, V, F, mats, N=None):
    """Add UVs and pack as float32/uint32 arrays."""
    V = np.asarray(V, float); F = np.asarray(F, int)
    if N is None:
        N = smooth_normals(V, F)
    V, N, UV, F = box_uv(V, N, F, mats[mat][4])
    return {"name": name, "mat": mat, "V": V.astype(np.float32), "N": N.astype(np.float32),
            "UV": UV.astype(np.float32), "F": F.astype(np.uint32)}


def _pack(color, normal, rough, metal):
    mr = np.zeros((*rough.shape, 3), np.uint8)
    mr[..., 1], mr[..., 2] = rough, metal
    out = {}
    for kind, arr in (("color", color), ("normal", normal), ("mr", mr)):
        b = io.BytesIO(); Image.fromarray(arr, "RGB").save(b, "PNG", optimize=True); out[kind] = b.getvalue()
    return out


def make_textures(mats, folder, seed0=300):
    """Generate and save the four maps for every material; return PNG bytes for GLB."""
    os.makedirs(folder, exist_ok=True)
    packed = {}
    for i, (name, (col, metal, rough, style, _)) in enumerate(mats.items()):
        m = tex.make(style, col, metal, rough, seed=seed0 + i)
        for kind, arr in m.items():
            Image.fromarray(arr, "RGB" if arr.ndim == 3 else "L").save(os.path.join(folder, f"{name}_{kind}.png"), optimize=True)
        packed[name] = _pack(m["color"], m["normal"], m["roughness"], m["metalness"])
    return packed


def load_textures(folder, names):
    """PNG bytes for GLB from maps already on disk."""
    rd = lambda n, k, mode: np.asarray(Image.open(os.path.join(folder, f"{n}_{k}.png")).convert(mode))
    return {n: _pack(rd(n, "color", "RGB"), rd(n, "normal", "RGB"), rd(n, "roughness", "L"), rd(n, "metalness", "L")) for n in names}


def write_glb(parts, pngs, path, root="Model"):
    buf = bytearray(); views, accessors, mats, meshes, nodes, images, textures = [], [], [], [], [], [], []
    tix, mix = {}, {}

    def align():
        while len(buf) % 4: buf.append(0)

    def push(arr, target, ctype, atype, minmax=False):
        align(); views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": arr.nbytes, "target": target}); buf.extend(arr.tobytes())
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": int(arr.size if atype == "SCALAR" else len(arr)), "type": atype}
        if minmax: acc["min"], acc["max"] = arr.min(axis=0).tolist(), arr.max(axis=0).tolist()
        accessors.append(acc); return len(accessors) - 1

    def image(data, name):
        align(); views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}); buf.extend(data)
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png", "name": name})
        textures.append({"sampler": 0, "source": len(images) - 1, "name": name}); return len(textures) - 1

    for p in parts:
        m = p["mat"]
        if m not in mix:
            t = pngs[m]
            tix[m] = [image(t["color"], m + "_color"), image(t["mr"], m + "_metalRough"), image(t["normal"], m + "_normal")]
            mats.append({"name": m, "pbrMetallicRoughness": {"baseColorTexture": {"index": tix[m][0]},
                         "metallicRoughnessTexture": {"index": tix[m][1]}, "metallicFactor": 1.0, "roughnessFactor": 1.0},
                         "normalTexture": {"index": tix[m][2], "scale": 1.0}})
            mix[m] = len(mats) - 1
        prim = {"attributes": {"POSITION": push(p["V"], 34962, 5126, "VEC3", True), "NORMAL": push(p["N"], 34962, 5126, "VEC3"),
                               "TEXCOORD_0": push(p["UV"], 34962, 5126, "VEC2")},
                "indices": push(p["F"].reshape(-1), 34963, 5125, "SCALAR"), "material": mix[m]}
        meshes.append({"name": p["name"], "primitives": [prim]}); nodes.append({"mesh": len(meshes) - 1, "name": p["name"]})
    nodes.insert(0, {"name": root, "children": list(range(1, len(nodes) + 1))})
    gltf = {"asset": {"version": "2.0", "generator": "meshkit.py"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
            "meshes": meshes, "materials": mats, "textures": textures, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(buf)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4); align()
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(buf)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(buf), 0x004E4942) + bytes(buf))


def write_obj(parts, mats, path, texdir="textures"):
    base = os.path.splitext(path)[0]
    with open(base + ".mtl", "w") as f:
        for name in dict.fromkeys(p["mat"] for p in parts):
            _, metal, rough = mats[name][:3]
            f.write(f"newmtl {name}\nKd 1 1 1\nKs {metal * .5:.3f} {metal * .5:.3f} {metal * .5:.3f}\nNs {(1 - rough) * 200:.1f}\nd 1\nillum 2\n"
                    f"map_Kd {texdir}/{name}_color.png\nnorm {texdir}/{name}_normal.png\nmap_Pr {texdir}/{name}_roughness.png\nmap_Pm {texdir}/{name}_metalness.png\n\n")
    with open(path, "w") as f:
        f.write(f"mtllib {os.path.basename(base)}.mtl\n"); off = 1
        for p in parts:
            f.write(f"o {p['name']}\n")
            f.writelines(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in p["V"])
            f.writelines(f"vt {t[0]:.5f} {1 - t[1]:.5f}\n" for t in p["UV"])
            f.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in p["N"])
            f.write(f"usemtl {p['mat']}\n")
            for a, b, c in p["F"] + off: f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
            off += len(p["V"])


def write_web(parts, meta, path):
    """Geometry as JSON with base64 arrays (the artifact host serves .json, not .glb)."""
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    out = {"parts": [{"name": p["name"], "mat": p["mat"], "pos": b64(p["V"]), "nrm": b64(p["N"]), "uv": b64(p["UV"]),
                      "idx": b64(p["F"].reshape(-1))} for p in parts], "meta": meta}
    with open(path, "w") as f: json.dump(out, f, separators=(",", ":"))
