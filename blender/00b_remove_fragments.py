# =============================================================================
# 00b_remove_fragments.py — Faze 0b: odstraneni fragmentu ze segmentace
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : meshe po 00a; TARGETS = meshe, u nichz 00a nahlasil vice casti
# Vystup    : u kazdeho meshe z TARGETS zustane jen nejvetsi souvisla cast
# Opakovani : neskodi (podruhe uz nic neodstrani)
# Puvodni vysledek: Humerus -112 vrcholu (5 fragmentu), Phal_V_Prox -40 vrcholu
# =============================================================================
import bpy, bmesh

# --- 1. Parametry ---
TARGETS = ["Humerus", "Phal_V_Prox"]

if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

# --- 2. Odstraneni vsech casti krome nejvetsi ---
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

# --- 3. Kontrola (prepocet bounding boxu) ---
bpy.context.view_layer.update()
for name in TARGETS:
    o = bpy.data.objects[name]
    d = o.dimensions * 1000
    print(f"{name:15s} verts={len(o.data.vertices):7d}  dim_mm=({d.x:.1f}, {d.y:.1f}, {d.z:.1f})")
