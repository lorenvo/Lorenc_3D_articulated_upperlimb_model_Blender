# =============================================================================
# 01e_export_joints.py — Phase 1e: export of joint centres and axes to JSON
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : all Empties JC_* in collection "JointCenters"
# Output    : JSON with centres [mm], axes and fit parameters (radius, RMS, ...)
#             -> archived in the repository (results/joint_centers.json)
# Re-run    : yes – overwrites the file
# =============================================================================
import bpy, json, os
from datetime import datetime

# --- 1. Parameters ---
# "//" = folder of the .blend file; change to a path in the repository clone, e.g.
# "/Users/vojtechlorenc/Diplomova_prace_Lorenc/results/joint_centers.json"
OUT = bpy.path.abspath("//joint_centers.json")

# --- 2. Collect data ---
data = {"blend_file": os.path.basename(bpy.data.filepath),
        "exported": datetime.now().isoformat(timespec="seconds"),
        "units": "mm (centres), unit vectors (axes)",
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

# --- 3. Write ---
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
print(f"Exported {len(data['joints'])} joints to {OUT}")
