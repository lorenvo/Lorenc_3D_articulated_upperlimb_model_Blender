# =============================================================================
# 03a_controls_rom.py — Phase 3a: control bones (rings) + ROM limits
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : HandRig (02), Empties JC_*, sesamoid bones (palmar direction)
# Output    : CTRL_* bones with rings (WGT_ring), Limit Rotation "ROM" on CTRL,
#             Copy Rotation "COPY_CTRL" on DEF, wrist drivers clamped to limits,
#             properties <axis>_sign, <axis>_scan_deg, <axis>_rom_deg on CTRL
# Re-run    : yes – resets the pose, deletes and recreates its own elements
# Depends on: 02_build_armature.py
# Method    : anatomical angle in the scan = angle between adjacent segments about the joint
#             axis; pose limits = ROM shifted by this angle. Flexion direction from the
#             sesamoid bones (palmar to the MCP) -> valid for right and left hands.
# ROM sources: AAOS (fingers, wrist, elbow, forearm);
#             El-Shennawy et al., J Hand Surg 2001;26A:1030–1035 (CMC IV, V);
#             Cooney et al., J Bone Joint Surg 1981 (CMC I: F/E 53, A/A 42 deg)
# Limits    : PS_SCAN_DEG (forearm position in the scan) cannot be derived from bones -> 0;
#             CMC I symmetric around the scanned position.
# Original results: elbow in the scan 32.1 deg flexion, MCP 6–9, PIP 34–41, DIP 1–13 deg
# =============================================================================
import bpy, bmesh, math
import numpy as np

# --- 1. Parameters ---
RIG = "HandRig"
FINGERS = ["II", "III", "IV", "V"]
PS_SCAN_DEG = 0.0   # anatomical forearm pronation(+)/supination(-) in the scan; 0 = neutral

# Anatomical ROM [deg] (min, max); positive = flexion / ulnar deviation / pronation
ROM = {
    "elbow_flex": (0, 150),        # AAOS
    "ps":         (-80, 80),       # AAOS: supination 80, pronation 80
    "wrist_flex": (-70, 80),       # AAOS: extension 70, flexion 80
    "wrist_dev":  (-20, 30),       # AAOS: radial 20, ulnar 30
    "mcp_flex":   (-45, 90),       # AAOS
    "mcp_dev":    (-20, 20),       # MCP abduction/adduction
    "pip_flex":   (0, 100),        # AAOS
    "dip_flex":   (0, 90),         # AAOS
    "cmc4_flex":  (0, 20),         # El-Shennawy et al. 2001
    "cmc5_flex":  (0, 27),         # El-Shennawy et al. 2001
    "cmc1_fe":    (-26.5, 26.5),   # Cooney et al. 1981 (total 53), around the scanned position
    "cmc1_aa":    (-21, 21),       # Cooney et al. 1981 (total 42), around the scanned position
    "mcp1_flex":  (0, 50),         # AAOS
    "mcp1_dev":   (-5, 5),
    "ip1_flex":   (-20, 80),       # AAOS
}

# type: flex (direction from the palmar side of the finger), flex1 (thumb), dev (+ = ulnar),
#      elbow (direction from flexion in the scan), ps (+ = pronation), rel (around the scanned position)
# (ctrl, def bone or None, parent, ring radius [mm], {axis: (type, ROM key, reference bone)})
S = [("CTRL_elbow", "DEF_ulna", "DEF_humerus", 25, {"X": ("elbow", "elbow_flex", "DEF_humerus")}),
     ("CTRL_wrist", None, None, 30, {"X": ("flex", "wrist_flex", "DEF_radius"),
                                     "Z": ("dev", "wrist_dev", "DEF_radius"),
                                     "Y": ("ps", "ps", None)})]
for f in FINGERS:
    if f in ("IV", "V"):
        S.append((f"CTRL_mc_{f}", f"DEF_mc_{f}", "DEF_carpus_dist", 9,
                  {"X": ("flex", "cmc4_flex" if f == "IV" else "cmc5_flex", None)}))
    S += [(f"CTRL_pp_{f}", f"DEF_pp_{f}", f"DEF_mc_{f}", 11,
           {"X": ("flex", "mcp_flex", f"DEF_mc_{f}"), "Z": ("dev", "mcp_dev", f"DEF_mc_{f}")}),
          (f"CTRL_mp_{f}", f"DEF_mp_{f}", f"DEF_pp_{f}", 9, {"X": ("flex", "pip_flex", f"DEF_pp_{f}")}),
          (f"CTRL_dp_{f}", f"DEF_dp_{f}", f"DEF_mp_{f}", 8, {"X": ("flex", "dip_flex", f"DEF_mp_{f}")})]
S += [("CTRL_cmc1_fe", "DEF_cmc1_fe", "DEF_carpus_dist", 12, {"X": ("rel", "cmc1_fe", None)}),
      ("CTRL_mc_I", "DEF_mc_I", "DEF_cmc1_fe", 11, {"X": ("rel", "cmc1_aa", None)}),
      ("CTRL_pp_I", "DEF_pp_I", "DEF_mc_I", 10,
       {"X": ("flex1", "mcp1_flex", "DEF_mc_I"), "Z": ("rel", "mcp1_dev", None)}),
      ("CTRL_dp_I", "DEF_dp_I", "DEF_pp_I", 9, {"X": ("flex1", "ip1_flex", "DEF_pp_I")})]

# --- 2. Preparation (pose reset, cleanup of the previous run) ---
arm = bpy.data.objects[RIG]
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
for pb in arm.pose.bones:
    pb.rotation_euler = (0, 0, 0)
    for c in list(pb.constraints):
        if c.name in ("COPY_CTRL", "ROM"):
            pb.constraints.remove(c)

for o in bpy.context.selected_objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm.data.edit_bones
ctrl_coll = arm.data.collections["CTRL"]
for ctrl, dname, parent, *_ in S:
    if dname is None:
        continue
    if ctrl in eb:
        eb.remove(eb[ctrl])
    src = eb[dname]; b = eb.new(ctrl)
    b.head = src.head.copy(); b.tail = src.tail.copy(); b.roll = src.roll
    b.parent = eb[parent]; b.use_connect = False; b.use_deform = False
    ctrl_coll.assign(b)
bpy.ops.object.mode_set(mode='OBJECT')

# --- 3. Geometry ---
def unit(v):
    return v / np.linalg.norm(v)

def centroid(name):
    o = bpy.data.objects[name]; n = len(o.data.vertices)
    co = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world)
    return (co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).mean(0)

def jc(j):
    return np.array(bpy.data.objects[f"JC_{j}"].matrix_world.translation, float)

def R(b):
    M = np.array(arm.data.bones[b].matrix_local)
    return M[:3, 0], M[:3, 1], M[:3, 2]

def signed_angle(p, c, k):
    p = p - (p @ k) * k; c = c - (c @ k) * k
    return math.degrees(math.atan2(k @ np.cross(p, c), p @ c))

palm = unit(unit(centroid("Sesamoid_MC_II") - jc("MCP_II")) +
            unit(0.5 * (centroid("Sesamoid_MC_V_Lat") + centroid("Sesamoid_MC_V_Med")) - jc("MCP_V")))
palm1 = unit(0.5 * (centroid("Sesamoid_MC_I_Lat") + centroid("Sesamoid_MC_I_Med")) - jc("MCP_I"))
radial = unit(jc("MCP_II") - jc("MCP_V"))

# --- 4. Ring widget ---
def wgt_ring():
    ob = bpy.data.objects.get("WGT_ring")
    if ob:
        return ob
    me = bpy.data.meshes.new("WGT_ring"); bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=False, radius=1.0, segments=32)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("WGT_ring", me)
    coll = bpy.data.collections.get("WGT")
    if coll is None:
        coll = bpy.data.collections.new("WGT"); bpy.context.scene.collection.children.link(coll)
    coll.objects.link(ob); coll.hide_viewport = True; coll.hide_render = True
    return ob
wgt = wgt_ring()

# --- 5. Limits + DEF driven by CTRL ---
LIM = {}
print(f"\n{'control':14s} axis type   sgn  scan_anat   ROM_anat        pose_limit")
for ctrl, dname, parent, ring, axes in S:
    pb = arm.pose.bones[ctrl]
    x, y, z = R(ctrl); frame = {"X": x, "Y": y, "Z": z}
    pb.rotation_mode = 'YZX'
    pb.lock_location = (True, True, True); pb.lock_scale = (True, True, True)
    pb.lock_rotation = tuple(a not in axes for a in "XYZ")
    con = pb.constraints.new('LIMIT_ROTATION'); con.name = "ROM"
    con.owner_space = 'LOCAL'; con.use_transform_limit = True
    for a in "xyz":
        setattr(con, f"use_limit_{a}", True)
        setattr(con, f"min_{a}", 0.0); setattr(con, f"max_{a}", 0.0)

    for a, (kind, key, ref) in axes.items():
        k = frame[a]
        e = np.cross(k, y)
        if kind == "flex":
            s = np.sign(e @ palm)
        elif kind == "flex1":
            s = np.sign(e @ palm1)
        elif kind == "dev":
            s = np.sign(e @ (-radial))
        elif kind == "ps":
            s = np.sign(np.cross(R("MCH_radius_ps")[1], radial) @ palm)
        else:
            s = 1.0
        raw = signed_angle(R(ref)[1], y, k) if ref else 0.0
        if kind == "elbow":
            s = np.sign(raw)
        if kind == "ps":
            raw = s * PS_SCAN_DEG
        s = float(s) if s != 0 else 1.0
        lo, hi = ROM[key]; a0 = s * raw
        tmin, tmax = (lo - raw, hi - raw) if s > 0 else (-hi - raw, -lo - raw)
        warn = ""
        if tmin > 0 or tmax < 0:
            warn = "  !! scan outside ROM, widened to include 0"
            tmin, tmax = min(tmin, 0.0), max(tmax, 0.0)
        setattr(con, f"min_{a.lower()}", math.radians(tmin))
        setattr(con, f"max_{a.lower()}", math.radians(tmax))
        LIM[(ctrl, a)] = (math.radians(tmin), math.radians(tmax))
        pb[f"{a}_sign"] = s; pb[f"{a}_scan_deg"] = float(a0); pb[f"{a}_rom_deg"] = [float(lo), float(hi)]
        print(f"{ctrl:14s}  {a}   {kind:6s} {s:+.0f}  {a0:7.1f}    ({lo:6.1f},{hi:6.1f})  "
              f"({tmin:7.1f},{tmax:7.1f}){warn}")

    pb.custom_shape = wgt
    pb.use_custom_shape_bone_size = True
    sc = ring / 1000.0 / arm.data.bones[ctrl].length
    pb.custom_shape_scale_xyz = (sc, sc, sc)
    pb.custom_shape_rotation_euler = (math.pi / 2, 0, 0)
    if hasattr(pb, "custom_shape_wire_width"):
        pb.custom_shape_wire_width = 2.0
    arm.data.bones[ctrl].color.palette = ('THEME01' if ctrl in ("CTRL_elbow", "CTRL_wrist")
                                          else 'THEME04' if ctrl.endswith("_I") or "cmc1" in ctrl
                                          else 'THEME03')
    if dname:
        dpb = arm.pose.bones[dname]
        c = dpb.constraints.new('COPY_ROTATION'); c.name = "COPY_CTRL"
        c.target = arm; c.subtarget = ctrl
        c.target_space = 'LOCAL'; c.owner_space = 'LOCAL'; c.mix_mode = 'REPLACE'
        dpb.lock_rotation = (True, True, True)

# --- 6. Clamp wrist drivers to limits ---
def clamp(var, key):
    mn, mx = LIM[key]
    return f"max({mn:.6f},min({mx:.6f},{var}))"

EXPR = {('pose.bones["MCH_radius_ps"].rotation_euler', 1): clamp("y", ("CTRL_wrist", "Y")),
        ('pose.bones["DEF_carpus_prox"].rotation_euler', 0): "r*" + clamp("x", ("CTRL_wrist", "X")),
        ('pose.bones["DEF_carpus_dist"].rotation_euler', 0): "(1-r)*" + clamp("x", ("CTRL_wrist", "X")),
        ('pose.bones["DEF_carpus_prox"].rotation_euler', 2): "r*" + clamp("z", ("CTRL_wrist", "Z")),
        ('pose.bones["DEF_carpus_dist"].rotation_euler', 2): "(1-r)*" + clamp("z", ("CTRL_wrist", "Z"))}
for fc in arm.animation_data.drivers:
    key = (fc.data_path, fc.array_index)
    if key in EXPR:
        fc.driver.expression = EXPR[key]

# --- 7. Visibility ---
arm.data.collections["DEF"].is_visible = False
arm.data.collections["MCH"].is_visible = False
arm.data.collections["CTRL"].is_visible = True
arm.data.show_axes = False
print("\nPhase 3a done.")
