# =============================================================================
# 01d_check_axes.py — Phase 1d: numerical check of joint axes
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : Empties JC_* (01a), phalanx meshes, Trapezium, MC_I
# Output    : terminal output only (scene unchanged)
# Re-run    : yes
# Criteria  : axis vs phalanx long axis 75–90 deg; PIP vs DIP of the same finger < ~15 deg;
#             CMC I: FE and AA roughly perpendicular, FE centre inside the trapezium, AA inside MC I
# Original results: 82.8–89.8 deg; 5.9–10.9 deg; FE vs AA 80.8 deg, both inside
# =============================================================================
import bpy
import numpy as np
from mathutils import Vector

# --- 1. Helper functions ---
def emp(name):
    o = bpy.data.objects[name]
    return np.array(o.matrix_world.translation), np.array(o["axis"], float)

def long_axis(objname):
    o = bpy.data.objects[objname]; me = o.data; n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world)
    P = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    _, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    return V[:, 2]

def ang(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    return np.degrees(np.arccos(min(1.0, abs(a @ b))))

def inside(objname, p):
    o = bpy.data.objects[objname]
    pl = o.matrix_world.inverted() @ Vector(p)
    ok, loc, nor, _ = o.closest_point_on_mesh(pl)
    d = (pl - loc).length * 1000
    return ((pl - loc).dot(nor) < 0), d

# --- 2. Axis vs phalanx long axis ---
print("\n=== Axis vs phalanx long axis (expected 75–90 deg) ===")
checks = [("IP_I", "Phal_I_Prox")]
for f in ["II", "III", "IV", "V"]:
    checks += [(f"PIP_{f}", f"Phal_{f}_Prox"), (f"DIP_{f}", f"Phal_{f}_Inter")]
for j, bone in checks:
    _, a = emp(f"JC_{j}")
    print(f"  {j:7s} vs {bone:15s}: {ang(a, long_axis(bone)):5.1f} deg")

# --- 3. PIP vs DIP ---
print("\n=== PIP vs DIP of the same finger (expected < ~15 deg) ===")
for f in ["II", "III", "IV", "V"]:
    print(f"  {f:3s}: {ang(emp(f'JC_PIP_{f}')[1], emp(f'JC_DIP_{f}')[1]):5.1f} deg")

# --- 4. CMC I ---
print("\n=== CMC I ===")
cFE, aFE = emp("JC_CMC_I_FE"); cAA, aAA = emp("JC_CMC_I_AA")
print(f"  angle FE vs AA: {ang(aFE, aAA):5.1f} deg")
for nm, c, b in [("FE", cFE, "Trapezium"), ("AA", cAA, "MC_I")]:
    ins, d = inside(b, c)
    print(f"  centre {nm}: {'INSIDE' if ins else 'OUTSIDE'} {b} (distance from surface {d:.1f} mm)")
print(f"  FE vs MC_I long axis: {ang(aFE, long_axis('MC_I')):5.1f} deg, "
      f"AA vs MC_I long axis: {ang(aAA, long_axis('MC_I')):5.1f} deg")
