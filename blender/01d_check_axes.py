# =============================================================================
# 01d_check_axes.py — Faze 1d: ciselna kontrola os kloubu
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : Empties JC_* (01a), meshe clanku, Trapezium, MC_I
# Vystup    : jen vypis do terminalu (scenu nemeni)
# Opakovani : ano
# Kriteria  : osa vs dlouha osa clanku 75–90 deg; PIP vs DIP tehoz prstu < ~15 deg;
#             CMC I: FE a AA priblizne kolme, stred FE uvnitr trapezia, AA uvnitr MC I
# Puvodni vysledky: 82.8–89.8 deg; 5.9–10.9 deg; FE vs AA 80.8 deg, obe uvnitr
# =============================================================================
import bpy
import numpy as np
from mathutils import Vector

# --- 1. Pomocne funkce ---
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

# --- 2. Osa vs dlouha osa clanku ---
print("\n=== Osa vs dlouha osa clanku (ocekavano 75–90 deg) ===")
checks = [("IP_I", "Phal_I_Prox")]
for f in ["II", "III", "IV", "V"]:
    checks += [(f"PIP_{f}", f"Phal_{f}_Prox"), (f"DIP_{f}", f"Phal_{f}_Inter")]
for j, bone in checks:
    _, a = emp(f"JC_{j}")
    print(f"  {j:7s} vs {bone:15s}: {ang(a, long_axis(bone)):5.1f} deg")

# --- 3. PIP vs DIP ---
print("\n=== PIP vs DIP tehoz prstu (ocekavano < ~15 deg) ===")
for f in ["II", "III", "IV", "V"]:
    print(f"  {f:3s}: {ang(emp(f'JC_PIP_{f}')[1], emp(f'JC_DIP_{f}')[1]):5.1f} deg")

# --- 4. CMC I ---
print("\n=== CMC I ===")
cFE, aFE = emp("JC_CMC_I_FE"); cAA, aAA = emp("JC_CMC_I_AA")
print(f"  uhel FE vs AA: {ang(aFE, aAA):5.1f} deg")
for nm, c, b in [("FE", cFE, "Trapezium"), ("AA", cAA, "MC_I")]:
    ins, d = inside(b, c)
    print(f"  stred {nm}: {'UVNITR' if ins else 'MIMO'} {b} (vzdalenost od povrchu {d:.1f} mm)")
print(f"  FE vs dlouha osa MC_I: {ang(aFE, long_axis('MC_I')):5.1f} deg, "
      f"AA vs dlouha osa MC_I: {ang(aAA, long_axis('MC_I')):5.1f} deg")
