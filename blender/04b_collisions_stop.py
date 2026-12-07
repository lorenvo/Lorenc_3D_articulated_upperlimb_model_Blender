# =============================================================================
# 04b_collisions_stop.py — Faze 4b: zastaveni pohybu pri kolizi kosti
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : proxy COLPROXY_* a vlastnosti col_enable / col_margin_mm (04a)
# Vystup    : - vlastnost col_stop na HandRig (prepinac v panelu)
#             - novy obsah textoveho bloku "handrig_collisions.py" (nahrazuje
#               verzi z 04a: detekce + zastaveni + panel s prepinacem)
# Opakovani : ano
# Zavisi na : 04a (proxy). Po opakovanem spusteni 04a spustit znovu i 04b.
# Metoda    : handler pri zmene pozy oznaci "ke kontrole"; casovac (mimo
#             vyhodnocovani depsgraphu) spocita kolize. Pokud se nektera dvojice
#             priblizi pod bezpecnou vzdalenost vic nez v posledni platne poze,
#             vstupy rigu (rotace a posuny CTRL kosti, posuvniky, FK/IK) se
#             bisekci vrati mezi posledni platnou a novou pozu -> poza tesne pred
#             kontaktem. Kolize, ktere uz v platne poze byly, se nesmi zhorsit.
# Omezeni   : behem tazeni (G/R) Blender hodnoty pri kazdem pohybu mysi prepise,
#             proto se oprava provede po uvolneni (kosti se obarvi uz behem tazeni).
#             Opravy se neukladaji do historie Undo.
# =============================================================================
import bpy

# --- 1. Parametry ---
RIG = "HandRig"
STOP_DEFAULT = True

arm = bpy.data.objects[RIG]
if not any(me.name.startswith("COLPROXY_") for me in bpy.data.meshes):
    raise RuntimeError("Chybi proxy COLPROXY_* – nejdriv spust 04a_collisions_detect.py")

# --- 2. Vlastnosti ---
arm["col_stop"] = STOP_DEFAULT
if "col_enable" not in arm:
    arm["col_enable"] = True
if "col_margin_mm" not in arm:
    arm["col_margin_mm"] = 2.0

# --- 3. Modul kolizi (detekce + zastaveni) ---
MOD = r'''
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy.app.handlers import persistent

RIG = "HandRig"
PROPS = ("fist", "spread", "thumb_opp")
BISECT_ITER = 8
_C = {"proxies": None, "pairs": None, "last": None, "busy": False, "pending": True,
      "result": [], "sweep": [], "colored": False, "valid": None, "valid_map": {},
      "ctrl": None, "last_modal": None}

# ---------- geometrie a kontrola ----------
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

# ---------- vstupy rigu (pro navrat pozy) ----------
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
        _apply(arm, S0 + (S1 - S0) * mid); bpy.context.view_layer.update()
        r = check(arm, margin)
        if _ok(r, margin):
            lo, best = mid, r
        else:
            hi = mid
    _apply(arm, S0 + (S1 - S0) * lo); bpy.context.view_layer.update()
    return best if best is not None else check(arm, margin)

def _modal_running():
    for w in bpy.context.window_manager.windows:
        for op in getattr(w, "modal_operators", []) or []:
            if op.bl_idname.startswith("TRANSFORM_OT"):
                return True
    return False

# ---------- handler + casovac ----------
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
    if not arm.get("col_enable", False):
        _C["busy"] = True
        try:
            _colors([]); _C["result"] = []; _C["last"] = None
            _C["valid"] = None; _C["pending"] = False
        finally:
            _C["busy"] = False
        return
    if _C["proxies"] is None:
        _load()
    if not _C["proxies"]:
        return
    margin = arm.get("col_margin_mm", 2.0) / 1000.0
    stop = bool(arm.get("col_stop", False))
    modal = _modal_running()
    key = _pose_key(arm)
    if modal and key == _C["last_modal"]:
        return
    _C["busy"] = True
    try:
        res = check(arm, margin)
        if stop and _C["valid"] is not None and not _ok(res, margin):
            if modal:                        # oprava az po uvolneni tazeni
                _C["result"] = res; _colors(res); _C["last_modal"] = key
                return
            res = _bisect(arm, margin)
            key = _pose_key(arm)
        _C["result"] = res; _colors(res)
        _C["last"] = key; _C["last_modal"] = None; _C["pending"] = False
        if not stop or _C["valid"] is None or _ok(res, margin):
            _C["valid"] = _snap(arm); _C["valid_map"] = {(a, b): d for a, b, d in res}
    finally:
        _C["busy"] = False

def _handrig_col_tick():
    try:
        _step()
    except Exception as e:
        print("HandRig kolize – chyba:", e)
        _C["busy"] = False
    return 0.05

# ---------- operatory ----------
class HANDRIG_OT_col_sweep(bpy.types.Operator):
    bl_idname = "handrig.col_sweep"; bl_label = "Zkontrolovat rozsah"
    bl_description = "Projde posuvniky pest / roztazeni / opozice (FK) a najde kolize"
    def execute(self, context):
        arm = bpy.data.objects.get(RIG)
        _load()
        margin = arm.get("col_margin_mm", 2.0) / 1000.0
        saved = _snap(arm)
        tips = [pb for pb in arm.pose.bones if pb.name.startswith("CTRL_ik_tip_")]
        tests = [("pest", {"fist": i / 10}) for i in range(11)]
        tests += [("roztazeni", {"spread": -1 + i / 10}) for i in range(21)]
        tests += [("opozice", {"thumb_opp": i / 10}) for i in range(11)]
        tests += [("pest+opozice", {"fist": i / 10, "thumb_opp": i / 10}) for i in range(11)]
        worst = {}
        _C["busy"] = True
        try:
            for pb in tips:
                pb["ik_fk"] = 0.0
            for label, vals in tests:
                for k in PROPS:
                    arm[k] = vals.get(k, 0.0)
                context.view_layer.update()
                for a, b, d in check(arm, margin):
                    w = worst.get((a, b))
                    if w is None or d < w[0]:
                        worst[(a, b)] = (d, label, dict(vals))
        finally:
            _apply(arm, saved); context.view_layer.update()
            _C["busy"] = False; _C["last"] = None; _C["pending"] = True
        rows = sorted(((d, a, b, lab, vals) for (a, b), (d, lab, vals) in worst.items()))
        _C["sweep"] = rows
        print(f"\n=== Kontrola rozsahu (bezpecna vzdalenost {margin*1000:.1f} mm) ===")
        if not rows:
            print("  zadne kolize ani priblizeni pod bezpecnou vzdalenost")
        for d, a, b, lab, vals in rows:
            st = "PRUNIK" if d < 0 else "blizko"
            v = ", ".join(f"{k}={x:.1f}" for k, x in vals.items())
            print(f"  {st:6s} {d*1000:6.2f} mm  {a:15s} – {b:15s}  ({lab}: {v})")
        n_pen = sum(1 for r in rows if r[0] < 0)
        self.report({'INFO'}, f"Kolize: {n_pen} pruniku, {len(rows) - n_pen} priblizeni (vypis v terminalu)")
        return {'FINISHED'}

class HANDRIG_OT_col_refresh(bpy.types.Operator):
    bl_idname = "handrig.col_refresh"; bl_label = "Prepocitat"
    bl_description = "Znovu nacte proxy, prepocita kolize a vezme aktualni pozu jako platnou"
    def execute(self, context):
        _C.update(proxies=None, last=None, valid=None, valid_map={}, ctrl=None, pending=True)
        return {'FINISHED'}

# ---------- panel ----------
class HANDRIG_PT_collisions(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'
    bl_category = "Hand Rig"; bl_label = "Hand Rig – kolize"
    @classmethod
    def poll(cls, context):
        return bpy.data.objects.get(RIG) is not None
    def draw(self, context):
        arm = bpy.data.objects.get(RIG); L = self.layout
        row = L.row(align=True)
        row.prop(arm, '["col_enable"]', text="Kontrola kolizi")
        row.operator("handrig.col_refresh", text="", icon='FILE_REFRESH')
        sub = L.column(); sub.enabled = bool(arm.get("col_enable", False))
        sub.prop(arm, '["col_stop"]', text="Zastavit pohyb pri kolizi")
        sub.prop(arm, '["col_margin_mm"]', text="Bezpecna vzdalenost [mm]", slider=True)
        if arm.get("col_stop", False):
            sub.label(text="Pri tazeni G/R se oprava provede po uvolneni", icon='INFO')
        res = _C["result"]
        box = L.box()
        if not arm.get("col_enable", False):
            box.label(text="Kontrola vypnuta")
        elif not res:
            box.label(text="Bez kolizi", icon='CHECKMARK')
        else:
            for a, b, d in res[:8]:
                box.label(text=f"{a} – {b}: {d*1000:.1f} mm", icon='ERROR' if d < 0 else 'INFO')
            if len(res) > 8:
                box.label(text=f"... a dalsich {len(res) - 8}")
        L.operator("handrig.col_sweep", icon='VIEWZOOM')
        if _C["sweep"]:
            box = L.box(); box.label(text="Nejhorsi z kontroly rozsahu:")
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

print("\nFaze 4b hotova.")
print(f"  Zastaveni pohybu pri kolizi: {'zapnuto' if STOP_DEFAULT else 'vypnuto'} "
      f"(prepinac v panelu N -> Hand Rig -> 'Hand Rig – kolize')")
print(f"  Bezpecna vzdalenost: {arm['col_margin_mm']} mm")
