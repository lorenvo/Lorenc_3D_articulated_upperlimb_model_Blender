# =============================================================================
# 03c_coupling_sliders_ui.py — Phase 3c: DIP–PIP coupling, pose sliders,
#                              wrist motion ratio, "Hand Rig" panel
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : HandRig (02), CTRL bones + ROM + properties <axis>_sign/_scan_deg (03a),
#             IK targets CTRL_ik_tip_* (03b)
# Output    : - COUPLE_DIP (Copy Rotation ADD from CTRL_mp to CTRL_dp, FK mode)
#             - actions ACT_fist / ACT_spread / ACT_opp + Action constraints on CTRL
#             - properties on the HandRig object: fist, spread, thumb_opp, dip_couple
#             - wrist drivers with separate ratios for flexion/extension and radial/ulnar deviation
#             - text block "handrig_ui.py" (N-panel, tab "Hand Rig")
# Re-run    : yes – deletes and recreates its own elements
# Depends on: 02, 03a, 03b  (after re-running 03a, re-run 03c as well)
# Sources   : DIP/PIP – Mentzel et al. 2011 (opening/closing the fist):
#               II 0.77, III 0.75, IV 0.75, V 0.57
#             wrist – Kim et al. 2006, J Korean Orthop Assoc 41:315–321:
#               midcarpal contribution in flexion 65–72 %, in extension 37–78 %
#               -> radiocarpal share ~0.32 (flexion), ~0.45 (extension)
#             radial/ulnar deviation – 0.5 (UNVERIFIED, to be sourced from literature)
# Notes     : DIP coupling is incremental (change of DIP = ratio x change of PIP from the
#             scanned position); not applied in IK mode. Sliders act on FK only.
#             The thumb opposition pose is heuristic (CMC rotations towards JC_PIP_IV).
# =============================================================================
import bpy, math
import numpy as np

# --- 1. Parameters ---
RIG = "HandRig"
FINGERS = ["II", "III", "IV", "V"]
DIP_RATIO = {"II": 0.77, "III": 0.75, "IV": 0.75, "V": 0.57}           # Mentzel et al. 2011
WRIST = {"rc_flex": 0.32, "rc_ext": 0.45, "rc_rad": 0.5, "rc_uln": 0.5}  # radiocarpal share
# Fist – target anatomical angles [deg] (DIP follows from the coupling)
FIST = {"mcp": 85.0, "pip": 95.0, "cmc4": 10.0, "cmc5": 15.0, "mcp1": 40.0, "ip1": 50.0}
# Finger spread – change of MCP deviation [deg] from the scan, + = ulnar
SPREAD_ABD = {"II": -15.0, "III": 0.0, "IV": 10.0, "V": 20.0}   # spread = +1
SPREAD_ADD = {"II": 5.0, "III": 0.0, "IV": -5.0, "V": -10.0}    # spread = -1
# Thumb opposition – change [deg] from the scan
OPP = {"cmc1_fe": 20.0, "cmc1_aa": 15.0, "mcp1": 20.0, "ip1": 15.0}

arm = bpy.data.objects[RIG]
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
ad = arm.animation_data or arm.animation_data_create()

# --- 2. Cleanup of the previous run ---
MY_CONS = ("COUPLE_DIP", "ACT_fist", "ACT_spread", "ACT_opp")
for fc in list(ad.drivers):
    if any(n in fc.data_path for n in MY_CONS):
        ad.drivers.remove(fc)
for pb in arm.pose.bones:
    for c in list(pb.constraints):
        if c.name in MY_CONS:
            pb.constraints.remove(c)
for an in ("ACT_fist", "ACT_spread", "ACT_opp"):
    if an in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[an])

# --- 3. Properties (sliders) ---
def add_prop(owner, name, val, mn, mx, desc):
    owner[name] = val
    owner.id_properties_ui(name).update(min=mn, max=mx, soft_min=mn, soft_max=mx, description=desc)

add_prop(arm, "fist", 0.0, 0.0, 1.0, "Fist (FK)")
add_prop(arm, "spread", 0.0, -1.0, 1.0, "Spread (+) / close (-) fingers (FK)")
add_prop(arm, "thumb_opp", 0.0, 0.0, 1.0, "Thumb opposition (FK)")
add_prop(arm, "dip_couple", 1.0, 0.0, 1.0, "DIP–PIP coupling (0 = off)")
cw = arm.pose.bones["CTRL_wrist"]
for k in ("rc_dev",):
    if k in cw:
        del cw[k]
for k, v in WRIST.items():
    add_prop(cw, k, v, 0.0, 1.0, "Radiocarpal share")

# --- 4. Helper functions ---
def driver_on(owner_struct, path, expr, variables, index=-1):
    fc = owner_struct.driver_add(path, index) if index >= 0 else owner_struct.driver_add(path)
    d = fc.driver; d.type = 'SCRIPTED'
    for v in list(d.variables):
        d.variables.remove(v)
    for vn, dp in variables.items():
        var = d.variables.new(); var.name = vn; var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'OBJECT'; var.targets[0].id = arm; var.targets[0].data_path = dp
    d.expression = expr

def to_top(pb, con):
    i = list(pb.constraints).index(con)
    rom = list(pb.constraints).index(pb.constraints["ROM"])
    if i > rom:
        pb.constraints.move(i, rom)

def pose_val(bone, axis, target=None, delta=None):
    """Pose rotation [rad] for an anatomical target or change, clamped to ROM."""
    pb = arm.pose.bones[bone]; a = axis.lower()
    s = pb.get(f"{axis}_sign", 1.0); a0 = pb.get(f"{axis}_scan_deg", 0.0)
    d = (target - a0) if target is not None else delta
    th = math.radians(s * d)
    rom = pb.constraints["ROM"]
    return max(getattr(rom, f"min_{a}"), min(getattr(rom, f"max_{a}"), th))

# --- 5. DIP–PIP coupling (FK) ---
for f in FINGERS:
    pd = arm.pose.bones[f"CTRL_dp_{f}"]
    add_prop(pd, "dip_ratio", DIP_RATIO[f], 0.0, 1.0, "Ratio of DIP change / PIP change")
    c = pd.constraints.new('COPY_ROTATION'); c.name = "COUPLE_DIP"
    c.target = arm; c.subtarget = f"CTRL_mp_{f}"
    c.use_x = True; c.use_y = False; c.use_z = False
    c.target_space = 'LOCAL'; c.owner_space = 'LOCAL'; c.mix_mode = 'ADD'
    to_top(pd, c)
    driver_on(c, "influence", "on*r",
              {"on": '["dip_couple"]', "r": f'pose.bones["CTRL_dp_{f}"]["dip_ratio"]'})

# --- 6. Pose actions (fist, spread, opp) ---
def make_action(name, frames):
    """frames: {frame: {bone: (rx, ry, rz)}} – bones not given = 0."""
    bones = sorted(set().union(*[set(d) for d in frames.values()]))
    prev = ad.action
    saved = {b: tuple(arm.pose.bones[b].rotation_euler) for b in bones}
    prefs = bpy.context.preferences.edit
    old_interp = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = 'LINEAR'
    act = bpy.data.actions.new(name); act.use_fake_user = True
    ad.action = act
    for fr in sorted(frames):
        for b in bones:
            pb = arm.pose.bones[b]
            pb.rotation_euler = frames[fr].get(b, (0.0, 0.0, 0.0))
            pb.keyframe_insert("rotation_euler", frame=fr, group=b)
    ad.action = prev
    prefs.keyframe_new_interpolation_type = old_interp
    for b, v in saved.items():
        arm.pose.bones[b].rotation_euler = v
    return act, bones

def add_action_con(act, bones, cname, expr, var):
    for b in bones:
        pb = arm.pose.bones[b]
        c = pb.constraints.new('ACTION'); c.name = cname
        c.action = act
        if hasattr(c, "action_slot") and hasattr(act, "slots") and len(act.slots):
            c.action_slot = act.slots[0]
        c.use_eval_time = True; c.frame_start = 0; c.frame_end = 10
        c.mix_mode = 'AFTER_FULL'
        to_top(pb, c)
        driver_on(c, "eval_time", expr, {"v": var})

for pb in arm.pose.bones:
    if pb.name.startswith("CTRL_") and not pb.name.startswith("CTRL_ik_tip_"):
        pb.rotation_euler = (0, 0, 0)

# 6a. Fist
fist = {}
for f in FINGERS:
    fist[f"CTRL_pp_{f}"] = (pose_val(f"CTRL_pp_{f}", "X", target=FIST["mcp"]), 0.0, 0.0)
    fist[f"CTRL_mp_{f}"] = (pose_val(f"CTRL_mp_{f}", "X", target=FIST["pip"]), 0.0, 0.0)
fist["CTRL_mc_IV"] = (pose_val("CTRL_mc_IV", "X", target=FIST["cmc4"]), 0.0, 0.0)
fist["CTRL_mc_V"] = (pose_val("CTRL_mc_V", "X", target=FIST["cmc5"]), 0.0, 0.0)
fist["CTRL_pp_I"] = (pose_val("CTRL_pp_I", "X", target=FIST["mcp1"]), 0.0, 0.0)
fist["CTRL_dp_I"] = (pose_val("CTRL_dp_I", "X", target=FIST["ip1"]), 0.0, 0.0)
act, bones = make_action("ACT_fist", {0: {}, 10: fist})
add_action_con(act, bones, "ACT_fist", "v", '["fist"]')

# 6b. Finger spread (frame 0 = closed, 5 = scan, 10 = spread)
add_ = {f"CTRL_pp_{f}": (0.0, 0.0, pose_val(f"CTRL_pp_{f}", "Z", delta=SPREAD_ADD[f])) for f in FINGERS}
abd_ = {f"CTRL_pp_{f}": (0.0, 0.0, pose_val(f"CTRL_pp_{f}", "Z", delta=SPREAD_ABD[f])) for f in FINGERS}
act, bones = make_action("ACT_spread", {0: add_, 5: {}, 10: abd_})
add_action_con(act, bones, "ACT_spread", "(v+1)/2", '["spread"]')

# 6c. Thumb opposition – CMC rotations towards JC_PIP_IV (heuristic)
tip_I = np.array(arm.data.bones["DEF_dp_I"].tail_local)
target = np.array(bpy.data.objects["JC_PIP_IV"].matrix_world.translation)
def opp_sign(bone):
    M = np.array(arm.data.bones[bone].matrix_local); k, h = M[:3, 0], M[:3, 3]
    return 1.0 if np.cross(k, tip_I - h) @ (target - tip_I) > 0 else -1.0
opp = {"CTRL_cmc1_fe": (pose_val("CTRL_cmc1_fe", "X", delta=opp_sign("CTRL_cmc1_fe") * OPP["cmc1_fe"]), 0.0, 0.0),
       "CTRL_mc_I":    (pose_val("CTRL_mc_I", "X", delta=opp_sign("CTRL_mc_I") * OPP["cmc1_aa"]), 0.0, 0.0),
       "CTRL_pp_I":    (pose_val("CTRL_pp_I", "X", delta=OPP["mcp1"]), 0.0, 0.0),
       "CTRL_dp_I":    (pose_val("CTRL_dp_I", "X", delta=OPP["ip1"]), 0.0, 0.0)}
act, bones = make_action("ACT_opp", {0: {}, 10: opp})
add_action_con(act, bones, "ACT_opp", "v", '["thumb_opp"]')

# --- 7. Wrist: separate ratios for flexion/extension and radial/ulnar deviation ---
rom = cw.constraints["ROM"]
sx, sz = cw["X_sign"], cw["Z_sign"]
cx = f"max({rom.min_x:.6f},min({rom.max_x:.6f},x))"
cz = f"max({rom.min_z:.6f},min({rom.max_z:.6f},z))"
P = 'pose.bones["CTRL_wrist"]'
prox_x = f"{sx:.0f}*(rf*max(0,{sx:.0f}*{cx})+re*min(0,{sx:.0f}*{cx}))"
prox_z = f"{sz:.0f}*(ru*max(0,{sz:.0f}*{cz})+rr*min(0,{sz:.0f}*{cz}))"
vx = {"x": f"{P}.rotation_euler[0]", "rf": f'{P}["rc_flex"]', "re": f'{P}["rc_ext"]'}
vz = {"z": f"{P}.rotation_euler[2]", "ru": f'{P}["rc_uln"]', "rr": f'{P}["rc_rad"]'}
for b in ("DEF_carpus_prox", "DEF_carpus_dist"):
    for i in (0, 2):
        try:
            arm.pose.bones[b].driver_remove("rotation_euler", i)
        except TypeError:
            pass
driver_on(arm.pose.bones["DEF_carpus_prox"], "rotation_euler", prox_x, vx, 0)
driver_on(arm.pose.bones["DEF_carpus_dist"], "rotation_euler", f"{cx}-({prox_x})", vx, 0)
driver_on(arm.pose.bones["DEF_carpus_prox"], "rotation_euler", prox_z, vz, 2)
driver_on(arm.pose.bones["DEF_carpus_dist"], "rotation_euler", f"{cz}-({prox_z})", vz, 2)

# --- 8. "Hand Rig" panel (text block, registered when the file is opened) ---
UI = r'''
import bpy
RIG = "HandRig"
FINGERS = ["I", "II", "III", "IV", "V"]

def _arm():
    return bpy.data.objects.get(RIG)

def _to_pose(context, arm):
    if context.view_layer.objects.active is not arm or arm.mode != 'POSE':
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for o in context.selected_objects:
            o.select_set(False)
        context.view_layer.objects.active = arm; arm.select_set(True)
        bpy.ops.object.mode_set(mode='POSE')

class HANDRIG_OT_select_tip(bpy.types.Operator):
    bl_idname = "handrig.select_tip"; bl_label = "Select target"
    bl_description = "Selects the finger's IK target and switches to IK"; bl_options = {'REGISTER', 'UNDO'}
    finger: bpy.props.StringProperty()
    def execute(self, context):
        arm = _arm(); _to_pose(context, arm)
        for b in arm.data.bones:
            b.select = b.select_head = b.select_tail = False
        name = f"CTRL_ik_tip_{self.finger}"
        arm.data.bones[name].select = True; arm.data.bones.active = arm.data.bones[name]
        arm.pose.bones[name]["ik_fk"] = 1.0
        arm.update_tag()
        return {'FINISHED'}

class HANDRIG_OT_set_ik(bpy.types.Operator):
    bl_idname = "handrig.set_ik"; bl_label = "Set FK/IK"
    bl_description = "Sets FK/IK for all fingers"; bl_options = {'REGISTER', 'UNDO'}
    value: bpy.props.FloatProperty()
    def execute(self, context):
        arm = _arm()
        for f in FINGERS:
            arm.pose.bones[f"CTRL_ik_tip_{f}"]["ik_fk"] = self.value
        arm.update_tag()
        return {'FINISHED'}

class HANDRIG_OT_reset(bpy.types.Operator):
    bl_idname = "handrig.reset"; bl_label = "Default pose"
    bl_description = "Resets controls, sliders and IK targets"; bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        arm = _arm()
        for pb in arm.pose.bones:
            if pb.name.startswith("CTRL_"):
                pb.rotation_euler = (0, 0, 0); pb.location = (0, 0, 0)
        for k in ("fist", "spread", "thumb_opp"):
            arm[k] = 0.0
        arm.update_tag()
        return {'FINISHED'}

class HANDRIG_PT_main(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'
    bl_category = "Hand Rig"; bl_label = "Hand Rig"
    @classmethod
    def poll(cls, context):
        return _arm() is not None
    def draw(self, context):
        arm = _arm(); L = self.layout
        box = L.box(); box.label(text="Finger poses (FK)", icon='HAND')
        box.prop(arm, '["fist"]', text="Fist", slider=True)
        box.prop(arm, '["spread"]', text="Finger spread", slider=True)
        box.prop(arm, '["thumb_opp"]', text="Thumb opposition", slider=True)

        box = L.box(); box.label(text="DIP-PIP coupling", icon='LINKED')
        box.prop(arm, '["dip_couple"]', text="Enabled", slider=True)
        row = box.row(align=True)
        for f in FINGERS[1:]:
            row.prop(arm.pose.bones[f"CTRL_dp_{f}"], '["dip_ratio"]', text=f)

        box = L.box(); box.label(text="FK / IK", icon='CON_KINEMATIC')
        row = box.row(align=True)
        row.operator("handrig.set_ik", text="All FK").value = 0.0
        row.operator("handrig.set_ik", text="All IK").value = 1.0
        for f in FINGERS:
            row = box.row(align=True)
            row.prop(arm.pose.bones[f"CTRL_ik_tip_{f}"], '["ik_fk"]', text=f"Finger {f}", slider=True)
            row.operator("handrig.select_tip", text="", icon='RESTRICT_SELECT_OFF').finger = f

        box = L.box(); box.label(text="Wrist (radiocarpal share)", icon='BONE_DATA')
        cw = arm.pose.bones["CTRL_wrist"]
        col = box.column(align=True)
        col.prop(cw, '["rc_flex"]', text="Flexion", slider=True)
        col.prop(cw, '["rc_ext"]', text="Extension", slider=True)
        col.prop(cw, '["rc_rad"]', text="Radial deviation", slider=True)
        col.prop(cw, '["rc_uln"]', text="Ulnar deviation", slider=True)

        L.operator("handrig.reset", icon='LOOP_BACK')

CLASSES = (HANDRIG_OT_select_tip, HANDRIG_OT_set_ik, HANDRIG_OT_reset, HANDRIG_PT_main)

def register():
    for c in CLASSES:
        old = getattr(bpy.types, c.__name__, None)
        if old is not None:
            try:
                bpy.utils.unregister_class(old)
            except RuntimeError:
                pass
        bpy.utils.register_class(c)

register()
'''
txt = bpy.data.texts.get("handrig_ui.py") or bpy.data.texts.new("handrig_ui.py")
txt.clear(); txt.write(UI); txt.use_module = True
exec(compile(UI, "handrig_ui.py", "exec"), {"__name__": "handrig_ui"})

arm.update_tag(); bpy.context.view_layer.update()
print("\nPhase 3c done.")
print(f"  DIP/PIP ratios: {DIP_RATIO}")
print(f"  wrist (radiocarpal share): {WRIST}")
print("  Panel: 3D viewport -> N -> tab 'Hand Rig'")
