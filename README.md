# Master's thesis – upper-limb rig in Blender

An anatomically based rig of the upper limb (elbow, forearm, wrist, fingers) built in
Blender on bone models from CT. Joint centres and axes are obtained by fitting geometric
primitives to the articular surfaces and the armature is built from them by script, so the
whole procedure is reproducible.

- **Software:** Blender 4.5.3 (Python API, numpy)
- **Data:** Kerkhof et al. (2018), *digital human forearm and hand* (MorphoSource).
  The data are not part of the repository (size, licence) – see `.gitignore`.
- **Units:** scene in metres, display in mm; fit results in mm.

## Structure

```
blender/   Blender scripts (run in the Text Editor or via 99_run_rig.py)
results/   exported results (joint centres and axes, logs)
```

## Scripts and run order

| File | Content | Re-runnable |
|---|---|---|
| `00a_prep_units.py` | mm → m conversion, scene units, fragment check | no, once only |
| `00b_remove_fragments.py` | removal of segmentation fragments | harmless |
| `01a_joint_fit_auto.py` | automatic articular-surface detection + fit (sphere, cylinder, saddle) | yes |
| `01b_joint_fit_manual.py` | manual fit on selected vertices (elbow: `CAPITULUM`, `TROCHLEA_CYL`) | manual selection |
| `01c_trochlea_groove.py` | trochlear groove floor → `TROCHLEA`, elbow axis check | yes |
| `01d_check_axes.py` | numerical axis check (perpendicularity, PIP vs DIP, CMC I) | yes |
| `01e_export_joints.py` | export of joint centres and axes to JSON | yes |
| `02_build_armature.py` | armature, pronation/supination axis, `CTRL_wrist`, rigid mesh binding | yes* |
| `03a_controls_rom.py` | control rings, range-of-motion (ROM) limits | yes |
| `03b_ik.py` | finger and thumb IK, FK/IK switch | yes |
| `03c_coupling_sliders_ui.py` | DIP–PIP coupling, sliders (fist, spread, opposition), wrist motion ratio, *Hand Rig* panel | yes |
| `04a_collisions_detect.py` | finger-bone collision detection (proxies, safety distance, colouring, range check), *Hand Rig – collisions* panel | yes |
| `04b_collisions_stop.py` | stop motion on collision (bisection to the last valid pose), panel toggle; replaces the 04a module | yes |
| `05a_collision_deflect.py` | collision-avoiding trajectories: correction layer `MCH_cor_*`, contact Jacobian + weighted QP, decay, sub-steps, trajectory baking; response mode Off / Stop / Deflect; replaces the 04a/04b module | yes |
| `99_run_rig.py` | runs 02 → 03a → 03b → 03c | yes |

\* `02` deletes and rebuilds the rig → always re-run `03a`, `03b`, `03c` afterwards (easiest via `99_run_rig.py`).

## Rig conventions

- Bone collections: `DEF` (deforming, hidden), `MCH` (helper, hidden), `CTRL` (controls).
- Bone local **X** = fitted joint axis (flexion), **Z** = abduction/deviation, **Y** = along the bone.
- Euler order `YZX` = intrinsic sequence flexion → deviation → axial rotation (ISB).
- Rest pose = scanned position; anatomical angles in the scan are stored on `CTRL_*`
  as properties `<axis>_scan_deg`, the flexion sign as `<axis>_sign`.

## Range-of-motion and kinematic sources

- AAOS – fingers, wrist, elbow, forearm
- El-Shennawy M. et al. (2001), *J Hand Surg* 26A:1030–1035 – CMC II–V
- Cooney W. P. et al. (1981), *J Bone Joint Surg* – CMC I (F/E 53°, A/A 42°)
- Hollister A. et al. (1992) – skew axes of CMC I
- Mentzel M. et al. (2011) – DIP/PIP coupling when making a fist (II 0.77; III 0.75; IV 0.75; V 0.57)
- Kim et al. (2006), *J Korean Orthop Assoc* 41:315–321 – radiocarpal vs midcarpal share of wrist flexion/extension

## Hand Rig panel

3D viewport → `N` → **Hand Rig** tab: pose sliders, DIP–PIP coupling, FK/IK per finger
(the button selects the IK target), wrist motion ratio, default pose, collision check.
The panels live in the text blocks `handrig_ui.py` and `handrig_collisions.py` (Register) –
they load when the `.blend` is opened if
*Preferences → Save & Load → Auto Run Python Scripts* is enabled.
