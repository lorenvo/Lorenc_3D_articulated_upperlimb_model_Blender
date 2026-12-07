# =============================================================================
# 01c_trochlea_groove.py — Phase 1c: trochlear groove floor + elbow axis check
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : vertex group and Empty JC_TROCHLEA_CYL (01b, CYLINDER), JC_CAPITULUM
# Output    : Empty JC_TROCHLEA (centre of the groove-floor circle, normal = axis),
#             vertex group JC_TROCHLEA (band around the groove floor)
# Re-run    : yes
# Method    : profile of the median radius along the cylinder axis -> minimum = groove floor;
#             band +-BAND_MM around the minimum -> plane (PCA) + circle.
#             Elbow axis = line CAPITULUM -> TROCHLEA (sphere and circle centres).
# Original results: r=10.13 mm, RMS 1.6 %, centre distance 22.7 mm,
#             angle to the trochlear cylinder axis 7.5 deg
# =============================================================================
import bpy
import numpy as np
from mathutils import Matrix, Vector

# --- 1. Parameters ---
OBJ     = "Humerus"
SRC     = "JC_TROCHLEA_CYL"   # vertex group and Empty from the cylinder fit
OUT     = "TROCHLEA"
BIN_MM  = 1.0                 # profile bin width along the axis
BAND_MM = 1.5                 # half-width of the band around the groove floor
EDGE    = 0.15                # ignored fraction at the ends (trochlear ridges)

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# --- 2. Trochlear points (world, mm) ---
obj = bpy.data.objects[OBJ]; me = obj.data
gi = obj.vertex_groups[SRC].index
idx = np.array([v.index for v in me.vertices if any(g.group == gi for g in v.groups)])
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
M = np.array(obj.matrix_world)
P = (co.reshape(-1, 3)[idx].astype(np.float64) @ M[:3, :3].T + M[:3, 3]) * 1000.0

emp_src = bpy.data.objects[SRC]
a = np.array(emp_src["axis"], float); a /= np.linalg.norm(a)
c0 = np.array(emp_src.matrix_world.translation) * 1000.0

d = P - c0; t = d @ a
rho = np.linalg.norm(d - np.outer(t, a), axis=1)

# --- 3. Radius profile along the axis ---
edges = np.arange(t.min(), t.max() + BIN_MM, BIN_MM)
ctr, med = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (t >= lo) & (t < hi)
    if m.sum() >= 15:
        ctr.append(0.5 * (lo + hi)); med.append(np.median(rho[m]))
ctr, med = np.array(ctr), np.array(med)
sm = np.convolve(med, np.ones(3) / 3, mode='same')
L = t.max() - t.min()
valid = (ctr > t.min() + EDGE * L) & (ctr < t.max() - EDGE * L)
i0 = np.where(valid)[0][np.argmin(sm[valid])]
t0 = ctr[i0]

print("\nTrochlear radius profile (t = position along the axis, rho = median radius):")
for ci, mi in zip(ctr, med):
    mark = "  <-- groove floor" if ci == t0 else ""
    print(f"  t={ci:7.1f} mm  rho={mi:6.2f} mm{mark}")

# --- 4. Band around the groove floor -> circle ---
band = np.abs(t - t0) < BAND_MM
Pb = P[band]; mu = Pb.mean(0); Y = Pb - mu
_, V = np.linalg.eigh(np.cov(Y.T)); n = V[:, 0]
if n @ a < 0:
    n = -n
u, v = V[:, 2], V[:, 1]
Q = np.c_[Y @ u, Y @ v]
A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
x, *_ = np.linalg.lstsq(A, b, rcond=None)
c2 = x[:2]; r = np.sqrt(max(x[2] + c2 @ c2, 1e-12))
rms = np.sqrt(((np.linalg.norm(Q - c2, axis=1) - r) ** 2).mean())
planar = np.sqrt(((Y @ n) ** 2).mean())
c_mm = mu + c2[0] * u + c2[1] * v

# --- 5. Empty + vertex group ---
coll = bpy.data.collections["JointCenters"]
name = f"JC_{OUT}"
emp = bpy.data.objects.get(name)
if emp is None:
    emp = bpy.data.objects.new(name, None); coll.objects.link(emp)
for k in list(emp.keys()):
    del emp[k]
emp.empty_display_type = 'SINGLE_ARROW'; emp.empty_display_size = 0.02
rot = Vector(n).to_track_quat('Z', 'Y').to_matrix().to_4x4()
emp.matrix_world = Matrix.Translation(Vector(c_mm / 1000.0)) @ rot
props = {"fit": "CIRCLE_GROOVE", "bone": OBJ, "n_pts": int(band.sum()),
         "radius_mm": float(r), "rms_mm": float(rms), "planar_rms_mm": float(planar),
         "axis": [float(z) for z in n], "groove_t_mm": float(t0), "band_mm": BAND_MM}
for k, val in props.items():
    emp[k] = val
vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
vg.remove(list(range(len(me.vertices)))); vg.add([int(i) for i in idx[band]], 1.0, 'REPLACE')

print(f"\n[{name}] n={band.sum()}  r={r:.2f} mm  RMS={rms:.3f} mm ({100*rms/r:.1f} %)"
      f"  planarity_RMS={planar:.3f} mm  angle(normal, cylinder axis)="
      f"{np.degrees(np.arccos(min(1, abs(n @ a)))):.1f} deg")

# --- 6. Elbow axis check ---
cap = np.array(bpy.data.objects["JC_CAPITULUM"].matrix_world.translation) * 1000.0
e = c_mm - cap; dist = np.linalg.norm(e); e /= dist
print(f"Elbow axis CAPITULUM->TROCHLEA: length={dist:.1f} mm, "
      f"angle to TROCHLEA_CYL axis={np.degrees(np.arccos(min(1, abs(e @ a)))):.1f} deg")
