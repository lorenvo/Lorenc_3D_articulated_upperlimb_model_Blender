# =============================================================================
# 02_build_armature.py — Phase 2: armature from Empties JC_* + rigid mesh binding
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : Empties JC_* (phase 01), bone meshes in metres (phase 00)
# Output    : armature "HandRig" (bone collections DEF / MCH / CTRL), CTRL_wrist
#             with drivers (pronation/supination, wrist motion split between the carpal
#             rows), Armature modifier + vertex group DEF_* (weight 1) on the meshes
# Re-run    : yes – deletes and rebuilds "HandRig"
#             !! afterwards 03a, 03b, 03c must be re-run (see 99_run_rig.py)
# Convention: bone local X = exactly the fitted joint axis (for joints),
#             Y = direction to the next joint orthogonalised to X; for the radius the exact
#             axis is Y (pronation/supination axis CAPITULUM -> ULNAR_HEAD).
#             Euler order 'YZX' = intrinsic sequence flexion (X) ->
#             deviation (Z) -> axial rotation (Y), ISB convention.
#             Rest pose = scanned position.
# =============================================================================
import bpy
import numpy as np
from mathutils import Vector

# --- 1. Parameters ---
RIG = "HandRig"
FINGERS = ["II", "III", "IV", "V"]
RC_FLEX = 0.5   # radiocarpal share of flexion/extension (remainder midcarpal)
RC_DEV  = 0.5   # radiocarpal share of radial/ulnar deviation

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# --- 2. Helper functions ---
def C(j):
    return np.array(bpy.data.objects[f"JC_{j}"].matrix_world.translation, float)

def A(j):
    a = np.array(bpy.data.objects[f"JC_{j}"]["axis"], float)
    return a / np.linalg.norm(a)

def pts(name):
    o = bpy.data.objects[name]; me = o.data; n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world)
    return co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]

def unit(v):
    return v / np.linalg.norm(v)

def long_extreme(name, toward):
    """End of the bone along its long axis (PCA) FACING AWAY from point 'toward'."""
    P = pts(name); c = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - c).T)); L = V[:, 2]
    if (toward - c) @ L < 0:
        L = -L
    return c + L * ((P - c) @ L).min()

def tip(name, base):
    P = pts(name); d = unit(P.mean(0) - base)
    return base + d * ((P - base) @ d).max()

def closest_feet(p, a, q, b):
    w = p - q; aa, bb, ab = a @ a, b @ b, a @ b
    den = aa * bb - ab * ab
    s = (ab * (b @ w) - bb * (a @ w)) / den
    t = (aa * (b @ w) - ab * (a @ w)) / den
    return p + s * a, q + t * b

def ang(a, b):
    return np.degrees(np.arccos(min(1.0, abs(unit(a) @ unit(b)))))

# --- 3. Anatomical points ---
cap, tro, uh = C("CAPITULUM"), C("TROCHLEA"), C("ULNAR_HEAD")
elbow = 0.5 * (cap + tro)
elbow_ax = unit(cap - tro)                        # elbow X: lateral direction
radial = unit(C("MCP_II") - C("MCP_V"))           # radial direction of the hand
def sgn(a):
    return a if a @ radial >= 0 else -a

capit = C("CAPITATE_HEAD")
rad_dist = long_extreme("Radius", elbow)          # distal end of the radius
fe_c, fe_a = C("CMC_I_FE"), sgn(A("CMC_I_FE"))
aa_c, aa_a = C("CMC_I_AA"), sgn(A("CMC_I_AA"))
p_fe, p_aa = closest_feet(fe_c, fe_a, aa_c, aa_a)

# --- 4. Bone definitions ---
# (name, head, X, Y, length, parent, free XYZ, exact axis 'X'/'Y', collection, deform)
B = []
def add(*args):
    B.append(args)

hum_head = long_extreme("Humerus", elbow)
add("DEF_humerus", hum_head, elbow_ax, elbow - hum_head, np.linalg.norm(elbow - hum_head),
    None, (0, 0, 0), 'Y', "DEF", True)
add("DEF_ulna", elbow, elbow_ax, uh - elbow, np.linalg.norm(uh - elbow),
    "DEF_humerus", (1, 0, 0), 'X', "DEF", True)
add("MCH_radius_ps", cap, elbow_ax, uh - cap, np.linalg.norm(uh - cap),
    "DEF_ulna", (0, 1, 0), 'Y', "MCH", False)
add("DEF_radius", cap, elbow_ax, rad_dist - cap, np.linalg.norm(rad_dist - cap),
    "MCH_radius_ps", (0, 0, 0), 'Y', "DEF", True)
wrist_y = C("MCP_III") - capit
add("CTRL_wrist", capit, radial, wrist_y, 0.04, "DEF_ulna", (1, 1, 1), 'Y', "CTRL", False)
add("DEF_carpus_prox", capit, radial, wrist_y, 0.02, "DEF_radius", (0, 0, 0), 'Y', "DEF", True)
add("DEF_carpus_dist", capit, radial, wrist_y, 0.015, "DEF_carpus_prox", (0, 0, 0), 'Y', "DEF", True)

for f in FINGERS:
    mcp, pip, dip = C(f"MCP_{f}"), C(f"PIP_{f}"), C(f"DIP_{f}")
    pa, da = sgn(A(f"PIP_{f}")), sgn(A(f"DIP_{f}"))
    base = long_extreme(f"MC_{f}", mcp)
    t_end = tip(f"Phal_{f}_Dist", dip)
    mc_free = (0, 0, 0) if f in ("II", "III") else (1, 0, 0)
    add(f"DEF_mc_{f}", base, pa, mcp - base, np.linalg.norm(mcp - base),
        "DEF_carpus_dist", mc_free, 'Y', "DEF", True)
    add(f"DEF_pp_{f}", mcp, pa, pip - mcp, np.linalg.norm(pip - mcp),
        f"DEF_mc_{f}", (1, 0, 1), 'X', "DEF", True)
    add(f"DEF_mp_{f}", pip, pa, dip - pip, np.linalg.norm(dip - pip),
        f"DEF_pp_{f}", (1, 0, 0), 'X', "DEF", True)
    add(f"DEF_dp_{f}", dip, da, t_end - dip, np.linalg.norm(t_end - dip),
        f"DEF_mp_{f}", (1, 0, 0), 'X', "DEF", True)

mcp1, ip1 = C("MCP_I"), C("IP_I"); ipa = sgn(A("IP_I"))
t1 = tip("Phal_I_Dist", ip1)
add("DEF_cmc1_fe", p_fe, fe_a, mcp1 - p_fe, 0.01, "DEF_carpus_dist", (1, 0, 0), 'X', "DEF", True)
add("DEF_mc_I", p_aa, aa_a, mcp1 - p_aa, np.linalg.norm(mcp1 - p_aa),
    "DEF_cmc1_fe", (1, 0, 0), 'X', "DEF", True)
add("DEF_pp_I", mcp1, ipa, ip1 - mcp1, np.linalg.norm(ip1 - mcp1),
    "DEF_mc_I", (1, 0, 1), 'X', "DEF", True)
add("DEF_dp_I", ip1, ipa, t1 - ip1, np.linalg.norm(t1 - ip1),
    "DEF_pp_I", (1, 0, 0), 'X', "DEF", True)

# --- 5. Create the armature ---
old = bpy.data.objects.get(RIG)
if old:
    data = old.data
    bpy.data.objects.remove(old, do_unlink=True)
    bpy.data.armatures.remove(data)

arm_data = bpy.data.armatures.new(RIG)
arm = bpy.data.objects.new(RIG, arm_data)
bpy.context.scene.collection.objects.link(arm)
arm_data.display_type = 'OCTAHEDRAL'; arm_data.show_axes = True; arm.show_in_front = True
colls = {n: arm_data.collections.new(n) for n in ("DEF", "MCH", "CTRL")}
colls["MCH"].is_visible = False

for o in bpy.context.selected_objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones

print("\n=== Bones ===")
for name, head, xax, ydir, length, parent, free, prim, coll, deform in B:
    if prim == 'X':
        x = unit(xax); y = unit(ydir - (ydir @ x) * x)
    else:
        y = unit(ydir); x = unit(xax - (xax @ y) * y)
    z = np.cross(x, y)
    b = eb.new(name)
    b.head = Vector(head); b.tail = Vector(head + y * max(length, 0.005))
    b.align_roll(Vector(z))
    b.use_connect = False; b.use_deform = deform
    if parent:
        b.parent = eb[parent]
    colls[coll].assign(b)
    ref = xax if prim == 'X' else ydir
    got = np.array(b.x_axis) if prim == 'X' else np.array(b.y_axis)
    print(f"  {name:16s} length={max(length,0.005)*1000:6.1f} mm  "
          f"exact-axis deviation ({prim})={ang(got, ref):4.1f} deg")

bpy.ops.object.mode_set(mode='OBJECT')

# --- 6. Pose settings ---
for name, *_rest in B:
    free = _rest[5]
    pb = arm.pose.bones[name]
    pb.rotation_mode = 'YZX'
    pb.lock_location = (True, True, True)
    pb.lock_scale = (True, True, True)
    pb.lock_rotation = tuple(not bool(v) for v in free)
arm_data.bones["CTRL_wrist"].color.palette = 'THEME01'

# --- 7. Wrist and forearm drivers ---
ctrl = arm.pose.bones["CTRL_wrist"]
ctrl["rc_flex"] = RC_FLEX; ctrl["rc_dev"] = RC_DEV
for k in ("rc_flex", "rc_dev"):
    ui = ctrl.id_properties_ui(k); ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)

def drive(bone, idx, expr, variables):
    fc = arm.pose.bones[bone].driver_add("rotation_euler", idx)
    d = fc.driver; d.type = 'SCRIPTED'
    for v in list(d.variables):
        d.variables.remove(v)
    for vn, path in variables.items():
        var = d.variables.new(); var.name = vn; var.type = 'SINGLE_PROP'
        t = var.targets[0]; t.id_type = 'OBJECT'; t.id = arm; t.data_path = path
    d.expression = expr

P = 'pose.bones["CTRL_wrist"]'
drive("MCH_radius_ps", 1, "y", {"y": f"{P}.rotation_euler[1]"})
drive("DEF_carpus_prox", 0, "r*x",     {"x": f"{P}.rotation_euler[0]", "r": f'{P}["rc_flex"]'})
drive("DEF_carpus_dist", 0, "(1-r)*x", {"x": f"{P}.rotation_euler[0]", "r": f'{P}["rc_flex"]'})
drive("DEF_carpus_prox", 2, "r*z",     {"z": f"{P}.rotation_euler[2]", "r": f'{P}["rc_dev"]'})
drive("DEF_carpus_dist", 2, "(1-r)*z", {"z": f"{P}.rotation_euler[2]", "r": f'{P}["rc_dev"]'})

# --- 8. Mesh binding ---
MAP = {"DEF_humerus": ["Humerus"], "DEF_ulna": ["Ulna"], "DEF_radius": ["Radius"],
       "DEF_carpus_prox": ["Scaphoid", "Lunatum", "Triquetrum", "Pisiform"],
       "DEF_carpus_dist": ["Trapezium", "Trapezoideum", "Capitatum", "Hamatum"],
       "DEF_mc_I": ["MC_I"],
       "DEF_pp_I": ["Phal_I_Prox", "Sesamoid_MC_I_Lat", "Sesamoid_MC_I_Med"],
       "DEF_dp_I": ["Phal_I_Dist", "Sesamoid_Phal_I_Ant", "Sesamoid_Phal_I_Post"]}
for f in FINGERS:
    MAP[f"DEF_mc_{f}"] = [f"MC_{f}"]
    MAP[f"DEF_pp_{f}"] = [f"Phal_{f}_Prox"]
    MAP[f"DEF_mp_{f}"] = [f"Phal_{f}_Inter"]
    MAP[f"DEF_dp_{f}"] = [f"Phal_{f}_Dist"]
MAP["DEF_pp_II"].append("Sesamoid_MC_II")
MAP["DEF_pp_V"] += ["Sesamoid_MC_V_Lat", "Sesamoid_MC_V_Med"]

bound = set()
for bone, meshes in MAP.items():
    for mn in meshes:
        o = bpy.data.objects[mn]
        for g in list(o.vertex_groups):
            if g.name.startswith("DEF_"):
                o.vertex_groups.remove(g)
        vg = o.vertex_groups.new(name=bone)
        vg.add(list(range(len(o.data.vertices))), 1.0, 'REPLACE')
        m = o.modifiers.get(RIG) or o.modifiers.new(RIG, 'ARMATURE')
        m.object = arm; m.use_vertex_groups = True; m.use_bone_envelopes = False
        o.parent = arm; o.matrix_parent_inverse = arm.matrix_world.inverted()
        bound.add(mn)

unbound = [o.name for o in bpy.context.scene.objects
           if o.type == 'MESH' and o.name not in bound and not o.name.startswith("WGT_")]
print(f"\nMeshes bound: {len(bound)}" + (f"  | NOT BOUND: {unbound}" if unbound else ""))
print("Phase 2 done.")
