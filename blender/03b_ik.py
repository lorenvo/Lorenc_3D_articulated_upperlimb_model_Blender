# =============================================================================
# 03b_ik.py — Phase 3b: finger and thumb IK, FK/IK switch
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : HandRig (02), CTRL bones and ROM limits (03a)
# Output    : MCH_ik_* chains (IK limits from ROM), targets CTRL_ik_tip_* (WGT_sphere)
#             with property ik_fk (0 = FK, 1 = IK), constraints IK and COPY_IK
#             (influence driven by ik_fk)
# Re-run    : yes – deletes and recreates its own elements
# Depends on: 02_build_armature.py, 03a_controls_rom.py
# Notes     : DIP–PIP coupling is not exact in IK (a Copy Rotation after IK would
#             move the fingertip off the target) -> DIP has higher IK stiffness. Thumb has no
#             pole target (conflicts with the single-axis CMC FE/AA bones).
# =============================================================================
import bpy, bmesh, math
from mathutils import Matrix

# --- 1. Parameters ---
RIG = "HandRig"
FINGERS = ["II", "III", "IV", "V"]
TIP_LEN = 0.008      # target bone length [m]
TIP_R   = 0.004      # target sphere radius [m]

arm = bpy.data.objects[RIG]
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# (key, [(DEF, MCH_ik, CTRL_fk, MCH parent, IK stiffness)], target)
CHAINS = []
for f in FINGERS:
    CHAINS.append((f, [(f"DEF_pp_{f}", f"MCH_ik_pp_{f}", f"CTRL_pp_{f}", f"DEF_mc_{f}", 0.0),
                       (f"DEF_mp_{f}", f"MCH_ik_mp_{f}", f"CTRL_mp_{f}", f"MCH_ik_pp_{f}", 0.0),
                       (f"DEF_dp_{f}", f"MCH_ik_dp_{f}", f"CTRL_dp_{f}", f"MCH_ik_mp_{f}", 0.3)],
                   f"CTRL_ik_tip_{f}"))
CHAINS.append(("I", [("DEF_cmc1_fe", "MCH_ik_cmc1_fe", "CTRL_cmc1_fe", "DEF_carpus_dist", 0.0),
                     ("DEF_mc_I", "MCH_ik_mc_I", "CTRL_mc_I", "MCH_ik_cmc1_fe", 0.0),
                     ("DEF_pp_I", "MCH_ik_pp_I", "CTRL_pp_I", "MCH_ik_mc_I", 0.3),
                     ("DEF_dp_I", "MCH_ik_dp_I", "CTRL_dp_I", "MCH_ik_pp_I", 0.3)],
               "CTRL_ik_tip_I"))

# --- 2. Cleanup of the previous run ---
if arm.animation_data:
    for fc in list(arm.animation_data.drivers):
        if "COPY_IK" in fc.data_path:
            arm.animation_data.drivers.remove(fc)
for pb in arm.pose.bones:
    for c in list(pb.constraints):
        if c.name in ("COPY_IK", "IK"):
            pb.constraints.remove(c)

for o in bpy.context.selected_objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm.data.edit_bones
for n in [b.name for b in eb if b.name.startswith(("MCH_ik_", "CTRL_ik_tip_"))]:
    eb.remove(eb[n])

# --- 3. IK chain and target bones ---
mch_coll = arm.data.collections["MCH"]; ctrl_coll = arm.data.collections["CTRL"]
for key, links, tip in CHAINS:
    for d, m, c, par, st in links:
        src = eb[d]; b = eb.new(m)
        b.head = src.head.copy(); b.tail = src.tail.copy(); b.roll = src.roll
        b.parent = eb[par]; b.use_connect = False; b.use_deform = False
        mch_coll.assign(b)
    last = eb[links[-1][0]]
    t = eb.new(tip)
    t.head = last.tail.copy()
    t.tail = last.tail + (last.tail - last.head).normalized() * TIP_LEN
    t.roll = last.roll; t.parent = eb["DEF_carpus_dist"]
    t.use_connect = False; t.use_deform = False
    ctrl_coll.assign(t)
bpy.ops.object.mode_set(mode='OBJECT')

# --- 4. Sphere widget ---
def wgt_sphere():
    ob = bpy.data.objects.get("WGT_sphere")
    if ob:
        return ob
    me = bpy.data.meshes.new("WGT_sphere"); bm = bmesh.new()
    for M in (Matrix.Identity(4), Matrix.Rotation(math.pi / 2, 4, 'X'),
              Matrix.Rotation(math.pi / 2, 4, 'Y')):
        bmesh.ops.create_circle(bm, cap_ends=False, radius=1.0, segments=24, matrix=M)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("WGT_sphere", me)
    coll = bpy.data.collections.get("WGT")
    if coll is None:
        coll = bpy.data.collections.new("WGT"); bpy.context.scene.collection.children.link(coll)
    coll.objects.link(ob); coll.hide_viewport = True; coll.hide_render = True
    return ob
sphere = wgt_sphere()

# --- 5. IK settings ---
arm.pose.ik_solver = 'LEGACY'
print("\n=== IK chains ===")
for key, links, tip in CHAINS:
    for d, m, c, par, st in links:
        pm = arm.pose.bones[m]; pc = arm.pose.bones[c]
        pm.rotation_mode = 'YZX'; pm.rotation_euler = (0, 0, 0)
        pm.lock_location = (True, True, True); pm.ik_stretch = 0.0
        rom = pc.constraints["ROM"]
        for i, a in enumerate("xyz"):
            locked = bool(pc.lock_rotation[i])
            setattr(pm, f"lock_ik_{a}", locked)
            setattr(pm, f"use_ik_limit_{a}", not locked)
            setattr(pm, f"ik_stiffness_{a}", st)
            if not locked:
                setattr(pm, f"ik_min_{a}", min(getattr(rom, f"min_{a}"), 0.0))
                setattr(pm, f"ik_max_{a}", max(getattr(rom, f"max_{a}"), 0.0))

    pl = arm.pose.bones[links[-1][1]]
    ik = pl.constraints.new('IK'); ik.name = "IK"
    ik.target = arm; ik.subtarget = tip
    ik.chain_count = len(links); ik.use_tail = True; ik.use_stretch = False
    ik.iterations = 500

    pt = arm.pose.bones[tip]
    pt["ik_fk"] = 0.0
    pt.id_properties_ui("ik_fk").update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                                        description="0 = FK, 1 = IK")
    pt.rotation_mode = 'YZX'
    pt.lock_rotation = (True, True, True); pt.lock_scale = (True, True, True)
    pt.custom_shape = sphere; pt.use_custom_shape_bone_size = True
    s = TIP_R / arm.data.bones[tip].length
    pt.custom_shape_scale_xyz = (s, s, s)
    arm.data.bones[tip].color.palette = 'THEME09'

    for d, m, c, par, st in links:
        dpb = arm.pose.bones[d]
        con = dpb.constraints.new('COPY_ROTATION'); con.name = "COPY_IK"
        con.target = arm; con.subtarget = m
        con.target_space = 'LOCAL'; con.owner_space = 'LOCAL'; con.mix_mode = 'REPLACE'
        fc = con.driver_add("influence"); drv = fc.driver; drv.type = 'AVERAGE'
        var = drv.variables.new(); var.name = "ik"; var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'OBJECT'; var.targets[0].id = arm
        var.targets[0].data_path = f'pose.bones["{tip}"]["ik_fk"]'
    print(f"  {tip:15s} chain={len(links)}  bones: {', '.join(l[1] for l in links)}")

print("\nPhase 3b done.")
