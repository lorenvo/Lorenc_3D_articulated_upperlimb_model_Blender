# =============================================================================
# 99_run_rig.py — Sestaveni celeho rigu z Empties JC_* (faze 02 -> 03)
# -----------------------------------------------------------------------------
# Projekt   : Diplomova prace – rig horni koncetiny (Blender 4.5.3)
# Vstup     : Empties JC_* (faze 01), meshe kosti v metrech (faze 00)
# Vystup    : kompletni HandRig
# Opakovani : ano
# Pozn.     : faze 00 a 01 se nespousti – 00 je jednorazova, 01 obsahuje rucni fity
# =============================================================================
import os, runpy, time

# --- 1. Parametry ---
REPO  = "/Users/vojtechlorenc/Diplomova_prace_Lorenc/blender"   # uprav podle umisteni klonu
STEPS = ["02_build_armature.py", "03a_controls_rom.py", "03b_ik.py",
         "03c_coupling_sliders_ui.py"]

# --- 2. Spusteni ---
T0 = time.time()
for s in STEPS:
    path = os.path.join(REPO, s)
    if not os.path.exists(path):
        print(f"!! chybi {s} – preskakuji")
        continue
    print(f"\n########## {s} ##########")
    runpy.run_path(path, run_name="__main__")
print(f"\nRig sestaven za {time.time() - T0:.1f} s.")
