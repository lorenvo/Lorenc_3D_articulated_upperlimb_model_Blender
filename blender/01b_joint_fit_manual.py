# =============================================================================
# 01b_joint_fit_manual.py — Phase 1b: manual joint fit on selected vertices
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : active mesh in Edit Mode with the articular surface selected
# Output    : Empty JC_<JOINT>, vertex group JC_<JOINT> (points used)
# Re-run    : yes – overwrites the Empty and vertex group of the joint
# Usage     : elbow, where automatic detection (01a) failed (wide joint space):
#               JOINT="CAPITULUM",    FIT="SPHERE"   – spherical surface of the capitulum
#               JOINT="TROCHLEA_CYL", FIT="CYLINDER" – whole trochlear surface
#             (JC_TROCHLEA is created by 01c from the trochlear groove)
# FIT       : SPHERE (robust – iteratively rejects points above 2.5 x MAD),
#             CYLINDER, CIRCLE (planar circle in 3D)
# Original results: CAPITULUM r=13.28 mm RMS=1.6 %, TROCHLEA_CYL r=11.63 mm
# =============================================================================
import bpy
import numpy as np
from mathutils import Matrix, Vector

# --- 1. Parameters ---
JOINT    = "CAPITULUM"   # "CAPITULUM" / "TROCHLEA_CYL" / ...
FIT      = "SPHERE"      # "SPHERE" / "CYLINDER" / "CIRCLE"
R_MAX_MM = 40.0

# --- 2. Load selected vertices (world, mm) ---
obj = bpy.context.active_object
assert obj and obj.type == 'MESH', "The active object must be a mesh."
was_edit = obj.mode == 'EDIT'
if was_edit:
    obj.update_from_editmode()
me = obj.data; n = len(me.vertices)
sel = np.zeros(n, dtype=bool); me.vertices.foreach_get("select", sel)
co = np.empty(n * 3, dtype=np.float32); me.vertices.foreach_get("co", co)
co = co.reshape(-1, 3).astype(np.float64)[sel]
assert len(co) >= 20, f"Only {len(co)} vertices selected."
M = np.array(obj.matrix_world)
P = (co @ M[:3, :3].T + M[:3, 3]) * 1000.0
mu = P.mean(0); Y = P - mu

# --- 3. Fits ---
def circle2d(Q):
    A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:2]; r = np.sqrt(max(x[2] + c @ c, 1e-12))
    res = np.linalg.norm(Q - c, axis=1) - r
    return c, r, np.sqrt((res ** 2).mean())

def fit_sphere(X):
    A = np.c_[2 * X, np.ones(len(X))]; b = (X ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]; r = np.sqrt(max(x[3] + c @ c, 1e-12))
    for _ in range(30):
        d = X - c; dist = np.linalg.norm(d, axis=1)
        Jm = np.c_[-d / dist[:, None], -np.ones(len(X))]
        delta, *_ = np.linalg.lstsq(Jm, -(dist - r), rcond=None)
        c += delta[:3]; r += delta[3]
        if np.linalg.norm(delta) < 1e-8:
            break
    res = np.linalg.norm(X - c, axis=1) - r
    return c, r, np.sqrt((res ** 2).mean())

def fit_sphere_robust(X, k=2.5, iters=10):
    keep = np.ones(len(X), bool)
    for _ in range(iters):
        c, r, _ = fit_sphere(X[keep])
        res = np.linalg.norm(X - c, axis=1) - r
        med = np.median(res[keep])
        mad = 1.4826 * np.median(np.abs(res[keep] - med))
        new = np.abs(res - med) < max(k * mad, 0.1)
        if (new == keep).all():
            break
        keep = new
    c, r, rms = fit_sphere(X[keep])
    return c, r, rms, keep

def basis(a):
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, h); u /= np.linalg.norm(u)
    return u, np.cross(a, u)

def fit_cylinder(X):
    rng = np.random.default_rng(0)
    Xs = X if len(X) <= 1500 else X[rng.choice(len(X), 1500, replace=False)]
    i = np.arange(3000) + 0.5; z = i / 3000; phi = i * np.pi * (3 - np.sqrt(5))
    rr = np.sqrt(1 - z ** 2); dirs = np.c_[rr * np.cos(phi), rr * np.sin(phi), z]
    def cost(a, X_):
        u, v = basis(a); c2, r, rms = circle2d(np.c_[X_ @ u, X_ @ v])
        return rms + max(r - R_MAX_MM, 0.0)
    cs = np.array([cost(a, Xs) for a in dirs]); best = dirs[cs.argmin()]; bc = cs.min(); sp = 0.1
    for _ in range(8):
        cand = best + rng.normal(scale=sp, size=(300, 3)); cand /= np.linalg.norm(cand, axis=1)[:, None]
        for a in cand:
            cc = cost(a, Xs)
            if cc < bc:
                bc, best = cc, a
        sp *= 0.5
    u, v = basis(best); c2, r, rms = circle2d(np.c_[X @ u, X @ v])
    p0 = c2[0] * u + c2[1] * v; t = (X - p0) @ best
    return p0 + best * 0.5 * (t.min() + t.max()), best, r, rms

keep = np.ones(len(Y), bool)
extra = ""
if FIT == "SPHERE":
    c, r, rms, keep = fit_sphere_robust(Y); axis = np.array([0, 0, 1.0])
    extra = f"  kept={keep.sum()}/{len(keep)} ({100*keep.mean():.0f} %)"
elif FIT == "CYLINDER":
    c, axis, r, rms = fit_cylinder(Y)
elif FIT == "CIRCLE":
    _, V = np.linalg.eigh(np.cov(Y.T)); axis = V[:, 0]; u, v = V[:, 2], V[:, 1]
    c2, r, rms = circle2d(np.c_[Y @ u, Y @ v]); c = c2[0] * u + c2[1] * v
    planar = np.sqrt(((Y @ axis) ** 2).mean()); extra = f"  planarity_RMS={planar:.3f} mm"
else:
    raise ValueError("FIT: SPHERE / CYLINDER / CIRCLE")
c_mm = c + mu

# --- 4. Empty ---
coll = bpy.data.collections.get("JointCenters")
if coll is None:
    coll = bpy.data.collections.new("JointCenters"); bpy.context.scene.collection.children.link(coll)
name = f"JC_{JOINT}"
emp = bpy.data.objects.get(name)
if emp is None:
    emp = bpy.data.objects.new(name, None); coll.objects.link(emp)
for k in list(emp.keys()):
    del emp[k]
emp.empty_display_type = 'SPHERE' if FIT == "SPHERE" else 'SINGLE_ARROW'
emp.empty_display_size = r / 1000.0 if FIT == "SPHERE" else 0.02
rot = Vector(axis).to_track_quat('Z', 'Y').to_matrix().to_4x4()
emp.matrix_world = Matrix.Translation(Vector(c_mm / 1000.0)) @ rot
emp["fit"] = FIT; emp["bone"] = obj.name; emp["n_pts"] = int(keep.sum()); emp["manual"] = True
emp["radius_mm"] = float(r); emp["rms_mm"] = float(rms); emp["axis"] = [float(x) for x in axis]

# --- 5. Store the points used as a vertex group ---
idx = [int(i) for i in np.where(sel)[0][keep]]
bpy.ops.object.mode_set(mode='OBJECT')
vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
vg.remove(list(range(n))); vg.add(idx, 1.0, 'REPLACE')
if was_edit:
    bpy.ops.object.mode_set(mode='EDIT')

print(f"[{name}] {FIT} manual on {obj.name}: n={len(P)}  r={r:.2f} mm  RMS={rms:.3f} mm "
      f"({100*rms/r:.1f} %){extra}")
