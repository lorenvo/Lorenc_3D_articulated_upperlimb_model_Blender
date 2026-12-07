# =============================================================================
# 00b_remove_fragments.py — Phase 0b: removal of segmentation fragments
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : meshes after 00a; TARGETS = meshes for which 00a reported several parts
# Output    : only the largest connected part of each TARGETS mesh is kept
# Re-run    : harmless (a second run removes nothing)
# Original result: Humerus -112 vertices (5 fragments), Phal_V_Prox -40 vertices
# =============================================================================
import bpy, bmesh

# --- 1. Parameters ---
TARGETS = ["Humerus", "Phal_V_Prox"]

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# --- 2. Remove all parts except the largest ---
for name in TARGETS:
    o = bpy.data.objects[name]
    bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
    vis = [False] * len(bm.verts); comps = []
    for v in bm.verts:
        if vis[v.index]:
            continue
        stack = [v]; vis[v.index] = True; comp = []
        while stack:
            w = stack.pop(); comp.append(w)
            for e in w.link_edges:
                ov = e.other_vert(w)
                if not vis[ov.index]:
                    vis[ov.index] = True; stack.append(ov)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    junk = [v for c in comps[1:] for v in c]
    bmesh.ops.delete(bm, geom=junk, context='VERTS')
    bm.to_mesh(o.data); bm.free(); o.data.update()

# --- 3. Check (bounding box recomputed) ---
bpy.context.view_layer.update()
for name in TARGETS:
    o = bpy.data.objects[name]
    d = o.dimensions * 1000
    print(f"{name:15s} verts={len(o.data.vertices):7d}  dim_mm=({d.x:.1f}, {d.y:.1f}, {d.z:.1f})")
