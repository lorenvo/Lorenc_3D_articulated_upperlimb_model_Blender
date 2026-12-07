# =============================================================================
# 01e_export_joints.py — Faze 1e: export stredu a os kloubu do JSON
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : vsechny Empties JC_* v kolekci "JointCenters"
# Vystup    : JSON se stredy [mm], osami a parametry fitu (polomer, RMS, ...)
#             -> archivace v repozitari (results/joint_centers.json)
# Opakovani : ano – prepise soubor
# =============================================================================
import bpy, json, os
from datetime import datetime

# --- 1. Parametry ---
# "//" = slozka .blend souboru; zmen na cestu do klonu repozitare, napr.
# "/Users/vojtechlorenc/Diplomova_prace_Lorenc/results/joint_centers.json"
OUT = bpy.path.abspath("//joint_centers.json")

# --- 2. Sber dat ---
data = {"blend_file": os.path.basename(bpy.data.filepath),
        "exported": datetime.now().isoformat(timespec="seconds"),
        "units": "mm (stredy), jednotkove vektory (osy)",
        "joints": {}}
coll = bpy.data.collections["JointCenters"]
for o in sorted(coll.objects, key=lambda x: x.name):
    if not o.name.startswith("JC_"):
        continue
    rec = {"center_mm": [round(v * 1000.0, 4) for v in o.matrix_world.translation]}
    for k in o.keys():
        v = o[k]
        if hasattr(v, "to_list"):
            v = v.to_list()
        elif hasattr(v, "__len__") and not isinstance(v, str):
            v = list(v)
        rec[k] = v
    data["joints"][o.name[3:]] = rec

# --- 3. Zapis ---
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
print(f"Exportovano {len(data['joints'])} kloubu do {OUT}")
