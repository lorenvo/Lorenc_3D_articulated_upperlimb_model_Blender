# =============================================================================
# 00a_prep_units.py — Faze 0: prevod mm -> m, jednotky sceny, kontrola fragmentu
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : meshe kosti importovane z STL (mm, vrcholy v souradnicich CT)
# Vystup    : meshe v metrech, origin ve stredu bounding boxu, zobrazeni v mm,
#             vypis souvislych casti kazdeho meshe
# Opakovani : NE – spustit jen jednou (pojistka scene["rig_prep_done"])
# Pred spustenim: File -> Save Copy (zaloha)
# =============================================================================
import bpy, bmesh
from mathutils import Matrix

# --- 1. Parametry ---
SCALE = 0.001
scene = bpy.context.scene

if scene.get("rig_prep_done"):
    raise RuntimeError("Faze 0 uz byla provedena – nespoustej znovu.")

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

meshes = [o for o in scene.objects if o.type == 'MESH']

# --- 2. Skalovani geometrie (loc = 0, scale = 1 -> vrcholy jsou ve world) ---
S = Matrix.Scale(SCALE, 4)
done = set()
for o in meshes:
    if o.data.name not in done:
        o.data.transform(S)
        o.data.update()
        done.add(o.data.name)
    o.location *= SCALE

# --- 3. Origin do stredu bounding boxu ---
bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
bpy.ops.object.select_all(action='DESELECT')

# --- 4. Jednotky: interne metry, zobrazeni v mm ---
us = scene.unit_settings
us.system = 'METRIC'
us.scale_length = 1.0
us.length_unit = 'MILLIMETERS'

# --- 5. Orezove roviny viewportu (po spusteni stisknout Home ve viewportu) ---
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        sp = area.spaces.active
        sp.clip_start = 1e-4
        sp.clip_end = 10.0

# --- 6. Kontrola souvislych casti (fragmenty ze segmentace) ---
def islands(me):
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    vis = [False] * len(bm.verts); sizes = []
    for v in bm.verts:
        if vis[v.index]:
            continue
        stack = [v]; vis[v.index] = True; cnt = 0
        while stack:
            w = stack.pop(); cnt += 1
            for e in w.link_edges:
                ov = e.other_vert(w)
                if not vis[ov.index]:
                    vis[ov.index] = True; stack.append(ov)
        sizes.append(cnt)
    bm.free()
    return sorted(sizes, reverse=True)

print("\n=== Kontrola souvislosti ===")
for o in sorted(meshes, key=lambda x: x.name):
    s = islands(o.data)
    d = o.dimensions * 1000
    flag = "  <-- VICE CASTI" if len(s) > 1 else ""
    print(f"{o.name:25s} casti={len(s):3d}  nejvetsi={s[0]:7d}  "
          f"zbytek={sum(s[1:]):6d}  dim_mm=({d.x:.1f}, {d.y:.1f}, {d.z:.1f}){flag}")

scene["rig_prep_done"] = True
print("\nFaze 0 hotova.")
