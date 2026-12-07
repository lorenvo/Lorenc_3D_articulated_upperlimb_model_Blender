# =============================================================================
# 99_run_rig.py — Build the whole rig from Empties JC_* (phases 02 -> 03)
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : Empties JC_* (phase 01), bone meshes in metres (phase 00)
# Output    : complete HandRig
# Re-run    : yes
# Notes     : phases 00 and 01 are not run – 00 is one-off, 01 contains manual fits
# =============================================================================
import os, runpy, time

# --- 1. Parameters ---
REPO  = "/Users/vojtechlorenc/Diplomova_prace_Lorenc/blender"   # adjust to the location of your clone
STEPS = ["02_build_armature.py", "03a_controls_rom.py", "03b_ik.py",
         "03c_coupling_sliders_ui.py"]

# --- 2. Run ---
T0 = time.time()
for s in STEPS:
    path = os.path.join(REPO, s)
    if not os.path.exists(path):
        print(f"!! {s} missing – skipping")
        continue
    print(f"\n########## {s} ##########")
    runpy.run_path(path, run_name="__main__")
print(f"\nRig built in {time.time() - T0:.1f} s.")
