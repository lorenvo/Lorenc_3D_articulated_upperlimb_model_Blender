# =============================================================================
# 04a_collisions_detect.py — Phase 4a: collision detection between finger bones
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : HandRig (02–03c), meshes MC_*, Phal_* in the rest pose
# Output    : - decimated bone copies COLPROXY_<bone> (mesh data, fake user, rest pose)
#             - properties on HandRig: col_enable, col_margin_mm
#             - text block "handrig_collisions.py" (Register): a handler that, on every pose
#               change, computes minimum distances/penetrations of bone pairs and colours them
#               (red = penetration, orange = closer than the safety distance),
#               panel "Hand Rig – collisions" and operator "Check range"
# Re-run    : yes – proxies and the text block are recreated
# Depends on: 02, 03a–03c
# Method    : rigid binding -> world coordinates of a proxy = M_pose * M_rest^-1 * rest.
#             For bone pairs with overlapping AABBs (+ margin) the closest point on the other
#             bone is found for the vertices of one bone (BVH); sign from the normal -> negative
#             value = penetration depth. Skipped pairs: joined by a joint (adjacent
#             segments of the same finger) and MC–MC (intermetacarpal joints).
# Notes     : the safety distance stands in for soft tissue (default 2 mm); only bones
#             are checked (no skin/muscles yet).
# =============================================================================
import bpy

# --- 1. Parameters ---
RIG = "HandRig"
MARGIN_MM = 2.0        # safety distance [mm]
TARGET_FACES = 1000    # target face count of proxies (speed vs accuracy)
FINGERS = ["II", "III", "IV", "V"]

arm = bpy.data.objects[RIG]
scene = bpy.context.scene
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# source mesh -> (DEF bone, finger, segment 0=MC 1=prox 2=inter 3=dist)
MAP = {"MC_I": ("DEF_mc_I", "I", 0), "Phal_I_Prox": ("DEF_pp_I", "I", 1),
       "Phal_I_Dist": ("DEF_dp_I", "I", 2)}
for f in FINGERS:
    MAP[f"MC_{f}"] = (f"DEF_mc_{f}", f, 0)
    MAP[f"Phal_{f}_Prox"] = (f"DEF_pp_{f}", f, 1)
    MAP[f"Phal_{f}_Inter"] = (f"DEF_mp_{f}", f, 2)
    MAP[f"Phal_{f}_Dist"] = (f"DEF_dp_{f}", f, 3)

# --- 2. Decimated proxies in the rest pose (world coordinates) ---
print("\n=== Collision proxies ===")
for src, (bone, finger, seg) in MAP.items():
    o = bpy.data.objects[src]
    old = bpy.data.meshes.get(f"COLPROXY_{src}")
    if old:
        bpy.data.meshes.remove(old)
    tmp_me = o.data.copy()
    tmp = bpy.data.objects.new("_tmp_decimate", tmp_me)
    scene.collection.objects.link(tmp)
    tmp.matrix_world = o.matrix_world.copy()
    ratio = min(1.0, TARGET_FACES / max(1, len(tmp_me.polygons)))
    mod = tmp.modifiers.new("dec", 'DECIMATE'); mod.ratio = ratio
    dg = bpy.context.evaluated_depsgraph_get()
    pm = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    pm.transform(tmp.matrix_world)
    pm.name = f"COLPROXY_{src}"
    pm["bone"] = bone; pm["finger"] = finger; pm["seg"] = seg; pm["src"] = src
    pm.use_fake_user = True
    bpy.data.objects.remove(tmp, do_unlink=True); bpy.data.meshes.remove(tmp_me)
    print(f"  {src:15s} -> {bone:12s} faces {len(o.data.polygons):6d} -> {len(pm.polygons):5d}")

# --- 3. Properties and object-colour display ---
arm["col_enable"] = True
arm["col_margin_mm"] = MARGIN_MM
arm.id_properties_ui("col_margin_mm").update(min=0.0, max=10.0, soft_min=0.0, soft_max=10.0,
                                             description="Safety distance (soft tissue) [mm]")
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type == 'VIEW_3D':
            area.spaces.active.shading.color_type = 'OBJECT'

# --- 4. Collision module (text block, registered when the file is opened) ---
MOD = r'''
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy.app.handlers import persistent

RIG = "HandRig"
_C = {"proxies": None, "pairs": None, "last": None, "busy": False,
      "result": [], "sweep": [], "colored": False}

def _load():
    prox = {}
    for me in bpy.data.meshes:
        if not (me.name.startswith("COLPROXY_") and "bone" in me):
            continue
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
        P = co.reshape(-1, 3).astype(np.float64)
        me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
        v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        if np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum() < 0:   # outward normals
            T = T[:, ::-1]
        prox[me["src"]] = dict(bone=me["bone"], finger=me["finger"], seg=int(me["seg"]),
                               P=P, T=T.tolist())
    names = sorted(prox); pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = prox[a], prox[b]
            if A["finger"] == B["finger"] and abs(A["seg"] - B["seg"]) <= 1:
                continue                                   # joined by a joint
            if A["seg"] == 0 and B["seg"] == 0:
                continue                                   # MC–MC
            pairs.append((a, b))
    _C["proxies"], _C["pairs"] = prox, pairs

def _world(arm, rec):
    pb = arm.pose.bones[rec["bone"]]
    M = np.array(arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()
                 @ arm.matrix_world.inverted())
    return rec["P"] @ M[:3, :3].T + M[:3, 3]

def _clear(P, tree, box):
    lo, hi = box
    best = np.inf
    for p in P[np.all((P > lo) & (P < hi), axis=1)]:
        v = Vector(p)
        loc, nor, _, dist = tree.find_nearest(v, 0.05)
        if loc is None:
            continue
        s = dist if (v - loc).dot(nor) >= 0 else -dist
        if s < best:
            best = s
    return best

def check(arm, margin):
    """Returns [(bone_a, bone_b, min_distance_m)] for pairs closer than margin."""
    if _C["proxies"] is None:
        _load()
    prox = _C["proxies"]
    W = {k: _world(arm, v) for k, v in prox.items()}
    box = {k: (w.min(0) - margin, w.max(0) + margin) for k, w in W.items()}
    trees = {}
    def tree(k):
        if k not in trees:
            trees[k] = BVHTree.FromPolygons(W[k].tolist(), prox[k]["T"])
        return trees[k]
    res = []
    for a, b in _C["pairs"]:
        (la, ha), (lb, hb) = box[a], box[b]
        if np.any(la > hb) or np.any(lb > ha):
            continue
        d = min(_clear(W[a], tree(b), box[b]), _clear(W[b], tree(a), box[a]))
        if d < margin:
            res.append((a, b, d))
    res.sort(key=lambda r: r[2])
    return res

def _colors(res, margin):
    red = {x for a, b, d in res if d < 0 for x in (a, b)}
    org = {x for a, b, d in res if d >= 0 for x in (a, b)} - red
    for src in _C["proxies"]:
        o = bpy.data.objects.get(src)
        if o is None:
            continue
        col = (0.9, 0.15, 0.1, 1.0) if src in red else (0.95, 0.6, 0.1, 1.0) if src in org \
            else (1.0, 1.0, 1.0, 1.0)
        if tuple(o.color) != col:
            o.color = col
    _C["colored"] = bool(red or org)

def _pose_key(arm):
    bones = sorted({v["bone"] for v in _C["proxies"].values()})
    return np.round(np.array([np.array(arm.pose.bones[b].matrix) for b in bones]), 6).tobytes()

@persistent
def _handrig_col_handler(scene, depsgraph):
    if _C["busy"]:
        return
    arm = bpy.data.objects.get(RIG)
    if arm is None or arm.mode == 'EDIT':
        return
    if not arm.get("col_enable", False):
        if _C["colored"] and _C["proxies"]:
            _C["busy"] = True
            try:
                _colors([], 0.0); _C["result"] = []; _C["last"] = None
            finally:
                _C["busy"] = False
        return
    if _C["proxies"] is None:
        _load()
    if not _C["proxies"]:
        return
    key = _pose_key(arm)
    if key == _C["last"]:
        return
    _C["busy"] = True
    try:
        margin = arm.get("col_margin_mm", 2.0) / 1000.0
        res = check(arm, margin)
        _C["result"] = res; _C["last"] = key
        _colors(res, margin)
    finally:
        _C["busy"] = False

class HANDRIG_OT_col_sweep(bpy.types.Operator):
    bl_idname = "handrig.col_sweep"; bl_label = "Check range"
    bl_description = "Sweeps the fist / spread / opposition sliders (FK) and reports collisions"
    def execute(self, context):
        arm = bpy.data.objects.get(RIG)
        _load()
        margin = arm.get("col_margin_mm", 2.0) / 1000.0
        keys = ("fist", "spread", "thumb_opp")
        saved = {k: arm[k] for k in keys}
        tips = [pb for pb in arm.pose.bones if pb.name.startswith("CTRL_ik_tip_")]
        saved_ik = {pb.name: pb["ik_fk"] for pb in tips}
        tests = [("fist", {"fist": i / 10}) for i in range(11)]
        tests += [("spread", {"spread": -1 + i / 10}) for i in range(21)]
        tests += [("opposition", {"thumb_opp": i / 10}) for i in range(11)]
        tests += [("fist+opposition", {"fist": i / 10, "thumb_opp": i / 10}) for i in range(11)]
        worst = {}
        _C["busy"] = True
        try:
            for pb in tips:
                pb["ik_fk"] = 0.0
            for label, vals in tests:
                for k in keys:
                    arm[k] = vals.get(k, 0.0)
                context.view_layer.update()
                for a, b, d in check(arm, margin):
                    w = worst.get((a, b))
                    if w is None or d < w[0]:
                        worst[(a, b)] = (d, label, dict(vals))
        finally:
            for k, v in saved.items():
                arm[k] = v
            for pb in tips:
                pb["ik_fk"] = saved_ik[pb.name]
            context.view_layer.update()
            _C["busy"] = False; _C["last"] = None
        rows = sorted(((d, a, b, lab, vals) for (a, b), (d, lab, vals) in worst.items()))
        _C["sweep"] = rows
        print(f"\n=== Range check (safety distance {margin*1000:.1f} mm) ===")
        if not rows:
            print("  no collisions and no approach below the safety distance")
        for d, a, b, lab, vals in rows:
            st = "PENETR" if d < 0 else "close"
            v = ", ".join(f"{k}={x:.1f}" for k, x in vals.items())
            print(f"  {st:6s} {d*1000:6.2f} mm  {a:15s} – {b:15s}  ({lab}: {v})")
        n_pen = sum(1 for r in rows if r[0] < 0)
        self.report({'INFO'}, f"Collisions: {n_pen} penetrations, {len(rows) - n_pen} close approaches (see terminal)")
        return {'FINISHED'}

class HANDRIG_OT_col_refresh(bpy.types.Operator):
    bl_idname = "handrig.col_refresh"; bl_label = "Recompute"
    bl_description = "Reloads proxies and recomputes collisions"
    def execute(self, context):
        _C["proxies"] = None; _C["last"] = None
        _handrig_col_handler(context.scene, None)
        return {'FINISHED'}

class HANDRIG_PT_collisions(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'
    bl_category = "Hand Rig"; bl_label = "Hand Rig – collisions"
    @classmethod
    def poll(cls, context):
        return bpy.data.objects.get(RIG) is not None
    def draw(self, context):
        arm = bpy.data.objects.get(RIG); L = self.layout
        row = L.row(align=True)
        row.prop(arm, '["col_enable"]', text="Collision check")
        row.operator("handrig.col_refresh", text="", icon='FILE_REFRESH')
        L.prop(arm, '["col_margin_mm"]', text="Safety distance [mm]", slider=True)
        res = _C["result"]
        box = L.box()
        if not arm.get("col_enable", False):
            box.label(text="Check disabled")
        elif not res:
            box.label(text="No collisions", icon='CHECKMARK')
        else:
            for a, b, d in res[:8]:
                icon = 'ERROR' if d < 0 else 'INFO'
                box.label(text=f"{a} – {b}: {d*1000:.1f} mm", icon=icon)
            if len(res) > 8:
                box.label(text=f"... and {len(res) - 8} more")
        L.operator("handrig.col_sweep", icon='VIEWZOOM')
        if _C["sweep"]:
            box = L.box(); box.label(text="Worst from the range check:")
            for d, a, b, lab, vals in _C["sweep"][:6]:
                box.label(text=f"{d*1000:.1f} mm  {a} – {b} ({lab})")

CLASSES = (HANDRIG_OT_col_sweep, HANDRIG_OT_col_refresh, HANDRIG_PT_collisions)

def register():
    for c in CLASSES:
        old = getattr(bpy.types, c.__name__, None)
        if old is not None:
            try:
                bpy.utils.unregister_class(old)
            except RuntimeError:
                pass
        bpy.utils.register_class(c)
    hs = bpy.app.handlers.depsgraph_update_post
    for h in list(hs):
        if getattr(h, "__name__", "") == "_handrig_col_handler":
            hs.remove(h)
    hs.append(_handrig_col_handler)

register()
'''
txt = bpy.data.texts.get("handrig_collisions.py") or bpy.data.texts.new("handrig_collisions.py")
txt.clear(); txt.write(MOD); txt.use_module = True
ns = {"__name__": "handrig_collisions"}
exec(compile(MOD, "handrig_collisions.py", "exec"), ns)

# --- 5. Check of the current pose ---
ns["_load"]()
bpy.context.view_layer.update()
res = ns["check"](arm, MARGIN_MM / 1000.0)
print(f"\nPairs checked: {len(ns['_C']['pairs'])}")
print(f"Current pose – pairs closer than {MARGIN_MM} mm: {len(res)}")
for a, b, d in res[:15]:
    print(f"  {'PENETR' if d < 0 else 'close':6s} {d*1000:6.2f} mm  {a} – {b}")
print("\nPhase 4a done. Panel: N -> Hand Rig -> 'Hand Rig – collisions'")
