# =============================================================================
# 00a_prep_units.py — Phase 0: mm -> m conversion, scene units, fragment check
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : bone meshes imported from STL (mm, vertices in CT coordinates)
# Output    : meshes in metres, origin at bounding-box centre, display in mm,
#             list of connected parts of each mesh
# Re-run    : NO – run only once (guard scene["rig_prep_done"])
# Before running: File -> Save Copy (backup)
# =============================================================================
import bpy, bmesh
from mathutils import Matrix

# --- 1. Parameters ---
SCALE = 0.001
scene = bpy.context.scene

if scene.get("rig_prep_done"):
    raise RuntimeError("Phase 0 has already been run – do not run it again.")

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

meshes = [o for o in scene.objects if o.type == 'MESH']

# --- 2. Scale geometry (loc = 0, scale = 1 -> vertices are in world space) ---
S = Matrix.Scale(SCALE, 4)
done = set()
for o in meshes:
    if o.data.name not in done:
        o.data.transform(S)
        o.data.update()
        done.add(o.data.name)
    o.location *= SCALE

# --- 3. Origin to bounding-box centre ---
bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
bpy.ops.object.select_all(action='DESELECT')

# --- 4. Units: metres internally, display in mm ---
us = scene.unit_settings
us.system = 'METRIC'
us.scale_length = 1.0
us.length_unit = 'MILLIMETERS'

# --- 5. Viewport clipping (press Home in the viewport afterwards) ---
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        sp = area.spaces.active
        sp.clip_start = 1e-4
        sp.clip_end = 10.0

# --- 6. Connected-part check (segmentation fragments) ---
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

print("\n=== Connectivity check ===")
for o in sorted(meshes, key=lambda x: x.name):
    s = islands(o.data)
    d = o.dimensions * 1000
    flag = "  <-- MULTIPLE PARTS" if len(s) > 1 else ""
    print(f"{o.name:25s} parts={len(s):3d}  largest={s[0]:7d}  "
          f"rest={sum(s[1:]):6d}  dim_mm=({d.x:.1f}, {d.y:.1f}, {d.z:.1f}){flag}")

scene["rig_prep_done"] = True
print("\nPhase 0 done.")
