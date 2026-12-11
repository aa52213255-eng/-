"""Tiny signed-distance modelling kit: build solids on a voxel grid with
unions / cuts / rounded edges, then turn them into a decimated triangle mesh.
Distances are negative inside. Coordinates are whatever units the caller uses."""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import measure
import fast_simplification


class Grid:
    def __init__(s, x0, x1, y0, y1, z0, z1, h):
        s.h = h
        s.x = np.arange(x0, x1 + h / 2, h, dtype=np.float32)
        s.y = np.arange(y0, y1 + h / 2, h, dtype=np.float32)
        s.z = np.arange(z0, z1 + h / 2, h, dtype=np.float32)
        s.X, s.Y, s.Z = s.x[:, None, None], s.y[None, :, None], s.z[None, None, :]
        s.origin = np.array([x0, y0, z0], float)


def _sd(mask):
    return ndi.distance_transform_edt(~mask) - ndi.distance_transform_edt(mask)


def poly(pts, u, v, round_out=0.0, round_in=0.0, ss=3):
    """Signed distance of a polygon sampled on the u x v grid -> array [len(u), len(v)].
    round_out rounds convex corners, round_in rounds concave ones."""
    h = float(u[1] - u[0]); W, H = len(u) * ss, len(v) * ss
    img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(img).polygon([((p[0] - u[0]) / h * ss + ss / 2, (p[1] - v[0]) / h * ss + ss / 2) for p in pts], fill=255)
    sd = _sd(np.asarray(img) > 0)
    k = ss / h
    if round_out: sd = _sd(sd < -round_out * k) - round_out * k
    if round_in: sd = _sd(sd < round_in * k) + round_in * k
    return (sd[ss // 2::ss, ss // 2::ss] / k).T.astype(np.float32)


def rint(a, b, r):
    """Intersection of two solids with a rounded edge of radius r."""
    qa, qb = a + r, b + r
    return np.minimum(np.maximum(qa, qb), 0) + np.sqrt(np.maximum(qa, 0) ** 2 + np.maximum(qb, 0) ** 2) - r


def rcut(a, b, r):
    """a minus b, rounded edge."""
    return rint(a, -b, r)


def runion(a, b, r):
    """Union with a filleted inner corner."""
    return -rint(-a, -b, r)


def box(g, x0, x1, y0, y1, z0, z1, r=0.0):
    dx = np.abs(g.X - (x0 + x1) / 2) - (x1 - x0) / 2 + r
    dy = np.abs(g.Y - (y0 + y1) / 2) - (y1 - y0) / 2 + r
    dz = np.abs(g.Z - (z0 + z1) / 2) - (z1 - z0) / 2 + r
    out = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2 + np.maximum(dz, 0) ** 2)
    return out + np.minimum(np.maximum(dx, np.maximum(dy, dz)), 0) - r


def cyl_x(g, cy, cz, r, x0, x1, er=0.0):
    return rint(np.sqrt((g.Y - cy) ** 2 + (g.Z - cz) ** 2) - r, np.abs(g.X - (x0 + x1) / 2) - (x1 - x0) / 2, er) if er else \
        np.maximum(np.sqrt((g.Y - cy) ** 2 + (g.Z - cz) ** 2) - r, np.abs(g.X - (x0 + x1) / 2) - (x1 - x0) / 2)


def cyl_z(g, cx, cy, r, z0, z1, er=0.0):
    a, b = np.sqrt((g.X - cx) ** 2 + (g.Y - cy) ** 2) - r, np.abs(g.Z - (z0 + z1) / 2) - (z1 - z0) / 2
    return rint(a, b, er) if er else np.maximum(a, b)


def cyl_y(g, cx, cz, r, y0, y1, er=0.0):
    a, b = np.sqrt((g.X - cx) ** 2 + (g.Z - cz) ** 2) - r, np.abs(g.Y - (y0 + y1) / 2) - (y1 - y0) / 2
    return rint(a, b, er) if er else np.maximum(a, b)


def sphere(g, cx, cy, cz, r):
    return np.sqrt((g.X - cx) ** 2 + (g.Y - cy) ** 2 + (g.Z - cz) ** 2) - r


def extrude_z(g, sd2, half_w, r=0.5, zc=0.0):
    """Side profile (x,y) pushed out to +-half_w in z; half_w and r may be [x,y] arrays."""
    hw = half_w[:, :, None] if np.ndim(half_w) == 2 else half_w
    rr = r[:, :, None] if np.ndim(r) == 2 else r
    return rint(sd2[:, :, None], np.abs(g.Z - zc) - hw, rr)


def mesh(g, sd, target_tris):
    """Marching cubes + decimation. Returns vertices, faces and normals taken
    from the distance field (so flat faces stay flat after decimation)."""
    sd = np.array(np.broadcast_to(sd, (len(g.x), len(g.y), len(g.z))), dtype=np.float32, order='C')
    V, F, _, _ = measure.marching_cubes(sd, 0.0, spacing=(g.h,) * 3)
    if len(F) > target_tris:
        V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=int(target_tris))
    idx = (V / g.h).T
    N = np.stack([ndi.map_coordinates(gr, idx, order=1, mode="nearest") for gr in np.gradient(sd, g.h)], axis=1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    V = V + g.origin
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * N[F[:, 0]]).sum() < 0:
        F = F[:, ::-1]
    return V, np.asarray(F, int), N
