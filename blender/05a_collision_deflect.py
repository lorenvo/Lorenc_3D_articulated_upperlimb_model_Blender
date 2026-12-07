# =============================================================================
# 05a_collision_deflect.py — Phase 5a: collision-avoiding trajectories (deflection)
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : HandRig (02–03c), proxies COLPROXY_* (04a)
# Output    : - correction bones MCH_cor_* (one per corrected DEF bone, MCH collection)
#             - Copy Rotation "COR" (mix ADD, local) as the LAST constraint on the DEF bones
#             - properties on HandRig: col_w_abd, col_w_cmc, col_w_flex (DOF weights)
#             - new content of the text block "handrig_collisions.py" (replaces 04a/04b):
#               detection + response mode Off / Stop / Deflect + trajectory baking
# Re-run    : yes – recreates its own elements
# Depends on: 04a (proxies). After re-running 03a or 03b, re-run 05a (constraint order).
# Method    : the user inputs (sliders, FK rings, IK targets) define the target pose;
#             a correction layer is added on top of it. In every step:
#               1. contacts = bone pairs closer than the safety distance, with the
#                  closest points and the separating normal (BVH on the proxies),
#               2. contact Jacobian: d(point)/d(angle) = axis x (point - joint centre)
#                  for every joint above the point (YZX Euler: X axis = rest X,
#                  Z axis = Rx * rest Z),
#               3. minimum weighted change of the corrections such that every contact is
#                  separated to the safety distance (linearised QP, dual solved by
#                  projected Gauss-Seidel), corrections clamped so that input +
#                  correction stays within the ROM limits (03a),
#               4. corrections decay towards zero (DECAY) -> the finger returns to the
#                  input trajectory once the contact disappears => sliding along contact.
#             Large input changes are split into sub-steps (STEP_DEG) -> path-dependent
#             result, as in real motion. Baking evaluates the timeline frame by frame
#             and keys the MCH_cor_* rotations.
# Limits    : bones only (safety distance stands in for soft tissue); while dragging
#             with G/R the deflection is live but without sub-steps; an IK target inside another
#             bone ends at the closest collision-free pose.
# =============================================================================
import bpy

# --- 1. Parameters ---
RIG = "HandRig"
FINGERS = ["II", "III", "IV", "V"]
WEIGHTS = {"col_w_abd": 1.0, "col_w_cmc": 3.0, "col_w_flex": 10.0}
DEFAULT_MODE = 'DEFLECT'

arm = bpy.data.objects[RIG]
if not any(me.name.startswith("COLPROXY_") for me in bpy.data.meshes):
    raise RuntimeError("Missing proxies COLPROXY_* – run 04a_collisions_detect.py first")
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# corrected DEF bones (must match DOFS in the module below)
COR_BONES = []
for f in FINGERS:
    if f in ("IV", "V"):
        COR_BONES.append(f"DEF_mc_{f}")
    COR_BONES += [f"DEF_pp_{f}", f"DEF_mp_{f}", f"DEF_dp_{f}"]
COR_BONES += ["DEF_cmc1_fe", "DEF_mc_I", "DEF_pp_I", "DEF_dp_I"]

# --- 2. Correction bones ---
for b in COR_BONES:
    for c in list(arm.pose.bones[b].constraints):
        if c.name == "COR":
            arm.pose.bones[b].constraints.remove(c)

for o in bpy.context.selected_objects:
    o.select_set(False)
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm.data.edit_bones
mch = arm.data.collections["MCH"]
for b in COR_BONES:
    name = "MCH_cor_" + b[4:]
    if name in eb:
        eb.remove(eb[name])
    src = eb[b]; nb = eb.new(name)
    nb.head = src.head.copy(); nb.tail = src.tail.copy(); nb.roll = src.roll
    nb.parent = None; nb.use_deform = False
    mch.assign(nb)
bpy.ops.object.mode_set(mode='OBJECT')

for b in COR_BONES:
    pc = arm.pose.bones["MCH_cor_" + b[4:]]
    pc.rotation_mode = 'YZX'; pc.rotation_euler = (0, 0, 0)
    pc.lock_location = (True, True, True); pc.lock_scale = (True, True, True)
    c = arm.pose.bones[b].constraints.new('COPY_ROTATION'); c.name = "COR"
    c.target = arm; c.subtarget = pc.name
    c.target_space = 'LOCAL'; c.owner_space = 'LOCAL'; c.mix_mode = 'ADD'

# --- 3. Properties ---
for k, v in WEIGHTS.items():
    arm[k] = v
    arm.id_properties_ui(k).update(min=0.1, max=100.0, soft_min=0.1, soft_max=30.0,
                                   description="DOF weight (cost of correction)")
if "col_enable" not in arm:
    arm["col_enable"] = True
if "col_margin_mm" not in arm:
    arm["col_margin_mm"] = 2.0
mode0 = DEFAULT_MODE
if "col_stop" in arm:                 # 04b property, replaced by handrig_col_mode
    del arm["col_stop"]

# --- 4. Collision module (detection + stop + deflect + bake) ---
MOD = r'''
import bpy, math
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from bpy.app.handlers import persistent

RIG = "HandRig"
PROPS = ("fist", "spread", "thumb_opp")
BISECT_ITER = 8        # stop mode: bisection steps
SOLVE_ITER = 6         # deflect: linearised solves per step
DECAY = 0.15           # deflect: decay of corrections per step
STEP_DEG = 5.0         # deflect: max input change per sub-step [deg]
MAX_SUB = 30           # deflect: max number of sub-steps
EXTRA = 0.0002         # deflect: extra separation [m] (against chatter)
DAMP = 1e-9            # deflect: regularisation of the dual system

FINGERS = ["II", "III", "IV", "V"]
DOFS = []              # (DEF bone, Euler index 0=X 2=Z, weight group)
for _f in FINGERS:
    if _f in ("IV", "V"):
        DOFS.append((f"DEF_mc_{_f}", 0, "cmc"))
    DOFS += [(f"DEF_pp_{_f}", 0, "flex"), (f"DEF_pp_{_f}", 2, "abd"),
             (f"DEF_mp_{_f}", 0, "flex"), (f"DEF_dp_{_f}", 0, "flex")]
DOFS += [("DEF_cmc1_fe", 0, "cmc"), ("DEF_mc_I", 0, "cmc"), ("DEF_pp_I", 0, "flex"),
         ("DEF_pp_I", 2, "abd"), ("DEF_dp_I", 0, "flex")]

def _cor(d):
    return "MCH_cor_" + d[4:]

def _ctrl(d):
    return "CTRL_" + d[4:]

_C = {"proxies": None, "pairs": None, "last": None, "busy": False, "pending": True,
      "result": [], "sweep": [], "colored": False, "valid": None, "valid_map": {},
      "ctrl": None, "last_modal": None, "anc": None, "prev_in": None,
      "max_cor": 0.0, "min_d": None, "bake_info": ""}

def _upd():
    bpy.context.view_layer.update()

# ---------- geometry ----------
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
        if np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum() < 0:
            T = T[:, ::-1]
        prox[me["src"]] = dict(bone=me["bone"], finger=me["finger"], seg=int(me["seg"]),
                               P=P, T=T.tolist())
    names = sorted(prox); pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = prox[a], prox[b]
            if A["finger"] == B["finger"] and abs(A["seg"] - B["seg"]) <= 1:
                continue
            if A["seg"] == 0 and B["seg"] == 0:
                continue
            pairs.append((a, b))
    _C["proxies"], _C["pairs"] = prox, pairs
    arm = bpy.data.objects.get(RIG)
    anc = {}
    for rec in prox.values():
        chain = set(); pb = arm.pose.bones[rec["bone"]]
        while pb is not None:
            chain.add(pb.name); pb = pb.parent
        anc[rec["bone"]] = np.array([d in chain for d, i, g in DOFS])
    _C["anc"] = anc

def _world(arm, rec):
    pb = arm.pose.bones[rec["bone"]]
    M = np.array(arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()
                 @ arm.matrix_world.inverted())
    return rec["P"] @ M[:3, :3].T + M[:3, 3]

def _closest(P, tree, box):
    lo, hi = box
    best = (np.inf, None, None, None)
    for p in P[np.all((P > lo) & (P < hi), axis=1)]:
        v = Vector(p)
        loc, nor, _, dist = tree.find_nearest(v, 0.05)
        if loc is None:
            continue
        s = dist if (v - loc).dot(nor) >= 0 else -dist
        if s < best[0]:
            best = (s, np.array(v), np.array(loc), np.array(nor))
    return best

def contacts(arm, margin):
    """Pairs closer than margin: dict(a, b, d, pa, pb, n); n pushes a away from b."""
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
    out = []
    for a, b in _C["pairs"]:
        (la, ha), (lb, hb) = box[a], box[b]
        if np.any(la > hb) or np.any(lb > ha):
            continue
        dA, pA, qB, nB = _closest(W[a], tree(b), box[b])     # vertex of a vs surface of b
        dB, pB, qA, nA = _closest(W[b], tree(a), box[a])     # vertex of b vs surface of a
        if min(dA, dB) >= margin:
            continue
        if dA <= dB:
            out.append(dict(a=a, b=b, d=dA, pa=pA, pb=qB, n=nB))
        else:
            out.append(dict(a=a, b=b, d=dB, pa=qA, pb=pB, n=-nA))
    out.sort(key=lambda c: c["d"])
    return out

def check(arm, margin):
    return [(c["a"], c["b"], c["d"]) for c in contacts(arm, margin)]

def _colors(res):
    red = {x for a, b, d in res if d < 0 for x in (a, b)}
    org = {x for a, b, d in res if d >= 0 for x in (a, b)} - red
    for src in _C["proxies"] or {}:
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

# ---------- rig inputs ----------
def _names(arm):
    if _C["ctrl"] is None:
        _C["ctrl"] = [pb.name for pb in arm.pose.bones if pb.name.startswith("CTRL_")]
    return _C["ctrl"]

def _snap(arm):
    v = [float(arm.get(k, 0.0)) for k in PROPS]
    for n in _names(arm):
        pb = arm.pose.bones[n]
        v += list(pb.rotation_euler) + list(pb.location) + [float(pb.get("ik_fk", 0.0))]
    return np.array(v)

def _apply(arm, v):
    i = 0
    for k in PROPS:
        if k in arm:
            arm[k] = float(v[i])
        i += 1
    for n in _names(arm):
        pb = arm.pose.bones[n]
        pb.rotation_euler = tuple(v[i:i + 3]); pb.location = tuple(v[i + 3:i + 6])
        if "ik_fk" in pb:
            pb["ik_fk"] = float(v[i + 6])
        i += 7

def _nsub(S0, S1):
    """Number of sub-steps for an input change (angles, slider/FK-IK x 90 deg, mm x 2)."""
    if S0 is None or len(S0) != len(S1):
        return 1
    d = np.abs(S1 - S0)
    m = max(float(np.max(d[:len(PROPS)])) * 90.0 if len(PROPS) else 0.0, 0.0)
    rest = d[len(PROPS):].reshape(-1, 7)
    m = max(m, float(np.max(rest[:, 0:3])) * 57.2958 if len(rest) else 0.0,
            float(np.max(rest[:, 3:6])) * 2000.0 if len(rest) else 0.0,
            float(np.max(rest[:, 6])) * 90.0 if len(rest) else 0.0)
    return int(min(MAX_SUB, max(1, math.ceil(m / STEP_DEG))))

# ---------- stop mode (4b) ----------
def _ok(res, margin):
    vm = _C["valid_map"]
    for a, b, d in res:
        if d < min(margin, vm.get((a, b), np.inf)) - 1e-4:
            return False
    return True

def _bisect(arm, margin):
    S0, S1 = _C["valid"], _snap(arm)
    if S0 is None or len(S0) != len(S1):
        return check(arm, margin)
    lo, hi, best = 0.0, 1.0, None
    for _ in range(BISECT_ITER):
        mid = 0.5 * (lo + hi)
        _apply(arm, S0 + (S1 - S0) * mid); _upd()
        r = check(arm, margin)
        if _ok(r, margin):
            lo, best = mid, r
        else:
            hi = mid
    _apply(arm, S0 + (S1 - S0) * lo); _upd()
    return best if best is not None else check(arm, margin)

# ---------- deflect mode ----------
def _weights(arm):
    w = {"abd": arm.get("col_w_abd", 1.0), "cmc": arm.get("col_w_cmc", 3.0),
         "flex": arm.get("col_w_flex", 10.0)}
    return np.array([max(1e-3, float(w[g])) for d, i, g in DOFS])

def _cor_get(arm):
    return np.array([arm.pose.bones[_cor(d)].rotation_euler[i] for d, i, g in DOFS])

def _cor_set(arm, v):
    for j, (d, i, g) in enumerate(DOFS):
        pb = arm.pose.bones[_cor(d)]
        e = list(pb.rotation_euler); e[i] = float(v[j]); pb.rotation_euler = e

def _local(arm, name):
    pb = arm.pose.bones[name]; b = pb.bone
    if pb.parent is not None:
        base = pb.parent.matrix @ pb.parent.bone.matrix_local.inverted() @ b.matrix_local
    else:
        base = b.matrix_local.copy()
    return (base.inverted() @ pb.matrix).to_euler('YZX'), base

def _bounds(arm, cor):
    lo, hi = np.empty(len(DOFS)), np.empty(len(DOFS))
    for j, (d, i, g) in enumerate(DOFS):
        e, _ = _local(arm, d)
        inp = e[i] - cor[j]
        rom = arm.pose.bones[_ctrl(d)].constraints.get("ROM")
        a = "xyz"[i]
        mn = getattr(rom, f"min_{a}") if rom else -math.pi
        mx = getattr(rom, f"max_{a}") if rom else math.pi
        lo[j], hi[j] = mn - inp, mx - inp
    return lo, hi

def _axes(arm):
    MW = np.array(arm.matrix_world); R3 = MW[:3, :3]
    out = []
    for d, i, g in DOFS:
        e, base = _local(arm, d)
        B = np.array(base.to_3x3())
        if i == 0:
            ax = B[:, 0]
        else:
            ax = B @ (np.array(Matrix.Rotation(e.x, 3, 'X')) @ np.array([0.0, 0.0, 1.0]))
        o = np.array(arm.pose.bones[d].head)
        out.append((R3 @ ax, R3 @ o + MW[:3, 3]))
    return out

def _solve_once(arm, margin, W):
    cs = contacts(arm, margin)
    if not cs:
        return cs, None
    axes = _axes(arm); prox = _C["proxies"]; anc = _C["anc"]
    A, b = [], []
    for c in cs:
        ba, bb = prox[c["a"]]["bone"], prox[c["b"]]["bone"]
        row = np.zeros(len(DOFS))
        for j, (ax, o) in enumerate(axes):
            if anc[ba][j]:
                row[j] += c["n"] @ np.cross(ax, c["pa"] - o)
            if anc[bb][j]:
                row[j] -= c["n"] @ np.cross(ax, c["pb"] - o)
        if np.abs(row).sum() < 1e-12:
            continue
        A.append(row); b.append(margin + EXTRA - c["d"])
    if not A:
        return cs, None
    A, b = np.array(A), np.array(b); Wi = 1.0 / W
    M = (A * Wi) @ A.T + DAMP * np.eye(len(b))
    lam = np.zeros(len(b))
    for _ in range(60):                      # projected Gauss-Seidel (dual QP)
        for k in range(len(b)):
            r = b[k] - M[k] @ lam + M[k, k] * lam[k]
            lam[k] = max(0.0, r / M[k, k])
    return cs, Wi * (A.T @ lam)

def _relax(arm, margin, W, iters=SOLVE_ITER, decay=True):
    cor = _cor_get(arm)
    if decay and np.any(cor):
        cor = cor * (1.0 - DECAY); _cor_set(arm, cor)
    for _ in range(iters):
        _upd()
        cs, dq = _solve_once(arm, margin, W)
        if dq is None or np.max(np.abs(dq)) < 1e-5:
            break
        lo, hi = _bounds(arm, cor)
        cor = np.clip(cor + dq, lo, hi); _cor_set(arm, cor)
    _upd()
    return contacts(arm, margin)

def _deflect(arm, margin, modal):
    W = _weights(arm); S1 = _snap(arm); S0 = _C["prev_in"]
    if not modal:
        n = _nsub(S0, S1)
        for k in range(1, n):
            _apply(arm, S0 + (S1 - S0) * (k / n)); _upd()
            _relax(arm, margin, W, iters=3)
        if n > 1:
            _apply(arm, S1)
    cs = _relax(arm, margin, W)
    _C["prev_in"] = _snap(arm)
    return cs

def _fcurve_items(act):
    items = []
    try:
        for fc in list(act.fcurves):
            items.append((act.fcurves, fc))
    except Exception:
        pass
    if not items:
        for layer in getattr(act, "layers", []):
            for strip in layer.strips:
                for cb in getattr(strip, "channelbags", []):
                    for fc in list(cb.fcurves):
                        items.append((cb.fcurves, fc))
    return items

def _baked(arm):
    ad = arm.animation_data
    if not ad or not ad.action:
        return False
    return any("MCH_cor_" in fc.data_path for _, fc in _fcurve_items(ad.action))

def _clear_keys(arm):
    ad = arm.animation_data
    if ad and ad.action:
        for coll, fc in _fcurve_items(ad.action):
            if "MCH_cor_" in fc.data_path:
                coll.remove(fc)

def _stats(arm, cs):
    cor = _cor_get(arm)
    _C["max_cor"] = float(np.degrees(np.max(np.abs(cor)))) if len(cor) else 0.0
    _C["min_d"] = cs[0]["d"] if cs else None

# ---------- handler + timer ----------
def _modal_running():
    for w in bpy.context.window_manager.windows:
        for op in getattr(w, "modal_operators", []) or []:
            if op.bl_idname.startswith("TRANSFORM_OT"):
                return True
    return False

@persistent
def _handrig_col_handler(scene, depsgraph):
    if _C["busy"]:
        return
    arm = bpy.data.objects.get(RIG)
    if arm is None or arm.mode == 'EDIT':
        return
    if not arm.get("col_enable", False):
        if _C["colored"]:
            _C["pending"] = True
        return
    if _C["proxies"] is None:
        _load()
    if _C["proxies"] and _pose_key(arm) != _C["last"]:
        _C["pending"] = True

def _step():
    arm = bpy.data.objects.get(RIG)
    if arm is None or arm.mode == 'EDIT' or not _C["pending"]:
        return
    if _C["proxies"] is None:
        _load()
    if not _C["proxies"]:
        return
    mode = getattr(arm, "handrig_col_mode", 'OFF')
    if not arm.get("col_enable", False):
        _C["busy"] = True
        try:
            _colors([]); _C["result"] = []; _C["last"] = None
            _C["valid"] = None; _C["pending"] = False
        finally:
            _C["busy"] = False
        return
    margin = arm.get("col_margin_mm", 2.0) / 1000.0
    modal = _modal_running()
    key = _pose_key(arm)
    if modal and key == _C["last_modal"]:
        return
    playing = bpy.context.screen is not None and bpy.context.screen.is_animation_playing
    baked = _baked(arm)
    _C["busy"] = True
    try:
        if mode != 'DEFLECT' and not baked and np.any(_cor_get(arm)):
            _cor_set(arm, np.zeros(len(DOFS))); _upd(); key = _pose_key(arm)
        if mode == 'DEFLECT' and not baked and not playing:
            c0 = _cor_get(arm)
            cs = _deflect(arm, margin, modal)
            res = [(c["a"], c["b"], c["d"]) for c in cs]
            _stats(arm, cs)
            changed = float(np.max(np.abs(_cor_get(arm) - c0))) > 1e-4
            _C["result"] = res; _colors(res)
            _C["last"] = _pose_key(arm); _C["last_modal"] = key if modal else None
            _C["pending"] = changed
            return
        res = check(arm, margin)
        if mode == 'STOP' and _C["valid"] is not None and not _ok(res, margin):
            if modal:
                _C["result"] = res; _colors(res); _C["last_modal"] = key
                return
            res = _bisect(arm, margin)
            key = _pose_key(arm)
        _C["result"] = res; _colors(res)
        _C["last"] = key; _C["last_modal"] = None; _C["pending"] = False
        if mode != 'STOP' or _C["valid"] is None or _ok(res, margin):
            _C["valid"] = _snap(arm); _C["valid_map"] = {(a, b): d for a, b, d in res}
        _C["prev_in"] = _snap(arm)
    finally:
        _C["busy"] = False

def _handrig_col_tick():
    try:
        _step()
    except Exception as e:
        print("HandRig collisions – error:", e)
        _C["busy"] = False
    return 0.05

def _mode_update(self, context):
    _C.update(pending=True, valid=None, valid_map={}, prev_in=None, last=None)

# ---------- operators ----------
class HANDRIG_OT_col_sweep(bpy.types.Operator):
    bl_idname = "handrig.col_sweep"; bl_label = "Check range"
    bl_description = ("Sweeps the fist / spread / opposition sliders (FK) from the default pose "
                      "without corrections and reports collisions")
    def execute(self, context):
        arm = bpy.data.objects.get(RIG)
        _load()
        margin = arm.get("col_margin_mm", 2.0) / 1000.0
        saved = _snap(arm); saved_cor = _cor_get(arm)
        tests = [("fist", {"fist": i / 10}) for i in range(11)]
        tests += [("spread", {"spread": -1 + i / 10}) for i in range(21)]
        tests += [("opposition", {"thumb_opp": i / 10}) for i in range(11)]
        tests += [("fist+opposition", {"fist": i / 10, "thumb_opp": i / 10}) for i in range(11)]
        worst = {}
        _C["busy"] = True
        try:
            _apply(arm, np.zeros(len(saved))); _cor_set(arm, np.zeros(len(DOFS)))
            for label, vals in tests:
                for k in PROPS:
                    arm[k] = vals.get(k, 0.0)
                _upd()
                for a, b, d in check(arm, margin):
                    w = worst.get((a, b))
                    if w is None or d < w[0]:
                        worst[(a, b)] = (d, label, dict(vals))
        finally:
            _apply(arm, saved); _cor_set(arm, saved_cor); _upd()
            _C["busy"] = False; _C["last"] = None; _C["pending"] = True
        rows = sorted(((d, a, b, lab, vals) for (a, b), (d, lab, vals) in worst.items()))
        _C["sweep"] = rows
        print(f"\n=== Range check from the default pose (safety distance {margin*1000:.1f} mm) ===")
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
    bl_description = "Reloads proxies, recomputes collisions and takes the current pose as valid"
    def execute(self, context):
        _C.update(proxies=None, last=None, valid=None, valid_map={}, ctrl=None,
                  pending=True, prev_in=None)
        return {'FINISHED'}

class HANDRIG_OT_col_clear(bpy.types.Operator):
    bl_idname = "handrig.col_clear"; bl_label = "Clear corrections"
    bl_description = "Removes baked corrections and resets the correction layer to zero"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        arm = bpy.data.objects.get(RIG)
        _C["busy"] = True
        try:
            _clear_keys(arm); _cor_set(arm, np.zeros(len(DOFS))); _upd()
        finally:
            _C["busy"] = False
        _C.update(pending=True, last=None, prev_in=None, bake_info="")
        return {'FINISHED'}

class HANDRIG_OT_col_bake(bpy.types.Operator):
    bl_idname = "handrig.col_bake"; bl_label = "Bake trajectory"
    bl_description = ("Evaluates the scene frame range frame by frame with collision deflection "
                      "and keys the corrections (MCH_cor_*)")
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        arm = bpy.data.objects.get(RIG); scn = context.scene
        _load()
        f0, f1 = scn.frame_start, scn.frame_end
        margin = arm.get("col_margin_mm", 2.0) / 1000.0; W = _weights(arm)
        wm = context.window_manager
        _C["busy"] = True
        max_cor, min_d, n_contact = 0.0, np.inf, 0
        try:
            _clear_keys(arm); _cor_set(arm, np.zeros(len(DOFS)))
            scn.frame_set(f0); prev = _snap(arm)
            wm.progress_begin(f0, f1)
            for f in range(f0, f1 + 1):
                scn.frame_set(f)
                S1 = _snap(arm); n = _nsub(prev, S1)
                for k in range(1, n):
                    _apply(arm, prev + (S1 - prev) * (k / n)); _upd()
                    _relax(arm, margin, W, iters=3)
                _apply(arm, S1)
                cs = _relax(arm, margin, W)
                for d in sorted({d for d, i, g in DOFS}):
                    arm.pose.bones[_cor(d)].keyframe_insert("rotation_euler", frame=f, group="MCH_cor")
                cor = _cor_get(arm)
                max_cor = max(max_cor, float(np.degrees(np.max(np.abs(cor)))))
                if cs:
                    n_contact += 1; min_d = min(min_d, cs[0]["d"])
                prev = S1
                wm.progress_update(f)
                print(f"  frame {f:4d}: sub-steps {n:2d}, contacts {len(cs):2d}, "
                      f"max correction {np.degrees(np.max(np.abs(cor))):5.1f} deg")
        finally:
            wm.progress_end(); _C["busy"] = False
            _C.update(last=None, pending=True, prev_in=None)
        md = f"{min_d*1000:.2f} mm" if np.isfinite(min_d) else "-"
        _C["bake_info"] = f"frames {f0}–{f1}: max correction {max_cor:.1f} deg, min distance {md}"
        print(f"\nBaked {_C['bake_info']}, frames with contact: {n_contact}")
        self.report({'INFO'}, "Baked " + _C["bake_info"])
        return {'FINISHED'}

# ---------- panel ----------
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
        sub = L.column(); sub.enabled = bool(arm.get("col_enable", False))
        sub.row().prop(arm, "handrig_col_mode", expand=True)
        sub.prop(arm, '["col_margin_mm"]', text="Safety distance [mm]", slider=True)
        mode = arm.handrig_col_mode
        if mode == 'STOP':
            sub.label(text="With G/R dragging, correction applies on release", icon='INFO')
        elif mode == 'DEFLECT':
            box = sub.box(); box.label(text="Deflection weights (cost)")
            col = box.column(align=True)
            col.prop(arm, '["col_w_abd"]', text="Abduction / adduction")
            col.prop(arm, '["col_w_cmc"]', text="CMC")
            col.prop(arm, '["col_w_flex"]', text="Flexion")
            md = _C["min_d"]
            box.label(text=f"Max correction {_C['max_cor']:.1f} deg" +
                      (f", min distance {md*1000:.1f} mm" if md is not None else ""))
            scn = context.scene
            r = box.row(align=True)
            r.operator("handrig.col_bake", icon='REC')
            r.operator("handrig.col_clear", text="", icon='TRASH')
            box.label(text=f"Frame range {scn.frame_start}–{scn.frame_end}")
            if _baked(arm):
                box.label(text="Baked corrections active (live solve paused)", icon='KEYINGSET')
            if _C["bake_info"]:
                box.label(text=_C["bake_info"])
        res = _C["result"]
        box = L.box()
        if not arm.get("col_enable", False):
            box.label(text="Check disabled")
        elif not res:
            box.label(text="No collisions", icon='CHECKMARK')
        else:
            for a, b, d in res[:8]:
                box.label(text=f"{a} – {b}: {d*1000:.1f} mm", icon='ERROR' if d < 0 else 'INFO')
            if len(res) > 8:
                box.label(text=f"... and {len(res) - 8} more")
        L.operator("handrig.col_sweep", icon='VIEWZOOM')
        if _C["sweep"]:
            box = L.box(); box.label(text="Worst from the range check:")
            for d, a, b, lab, vals in _C["sweep"][:6]:
                box.label(text=f"{d*1000:.1f} mm  {a} – {b} ({lab})")

CLASSES = (HANDRIG_OT_col_sweep, HANDRIG_OT_col_refresh, HANDRIG_OT_col_clear,
           HANDRIG_OT_col_bake, HANDRIG_PT_collisions)

def register():
    bpy.types.Object.handrig_col_mode = bpy.props.EnumProperty(
        name="Collision response",
        items=[('OFF', "Off", "Detection only"),
               ('STOP', "Stop", "Stop the motion before contact"),
               ('DEFLECT', "Deflect", "Change the trajectory to avoid the contact")],
        default='DEFLECT', update=_mode_update)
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
    ns = bpy.app.driver_namespace
    old_t = ns.get("_handrig_col_tick")
    if old_t is not None and bpy.app.timers.is_registered(old_t):
        bpy.app.timers.unregister(old_t)
    bpy.app.timers.register(_handrig_col_tick, first_interval=0.2, persistent=True)
    ns["_handrig_col_tick"] = _handrig_col_tick

register()
'''
txt = bpy.data.texts.get("handrig_collisions.py") or bpy.data.texts.new("handrig_collisions.py")
txt.clear(); txt.write(MOD); txt.use_module = True
exec(compile(MOD, "handrig_collisions.py", "exec"), {"__name__": "handrig_collisions"})
arm.handrig_col_mode = mode0

print("\nPhase 5a done.")
print(f"  Correction bones: {len(COR_BONES)}, DOFs: abduction, CMC, flexion")
print(f"  Weights: {WEIGHTS}")
print(f"  Collision response: {mode0} (panel N -> Hand Rig -> 'Hand Rig – collisions')")
