# Diplomová práce – rig horní končetiny v Blenderu

Anatomicky podložený rig horní končetiny (loket, předloktí, zápěstí, prsty) postavený
v Blenderu nad modely kostí z CT. Středy a osy kloubů se určují fitováním geometrických
primitiv na kloubní plochy, armatura se z nich staví skriptem, takže je celý postup
reprodukovatelný.

- **Software:** Blender 4.5.3 (Python API, numpy)
- **Data:** Kerkhof et al. (2018), *digital human forearm and hand* (MorphoSource).
  Data nejsou součástí repozitáře (velikost, licence) – viz `.gitignore`.
- **Jednotky:** scéna v metrech, zobrazení v mm; výsledky fitů v mm.

## Struktura

```
blender/   skripty pro Blender (spouštět v Text Editoru nebo přes 99_run_rig.py)
results/   exportované výsledky (středy a osy kloubů, výpisy)
```

## Skripty a pořadí spouštění

| Soubor | Obsah | Opakovatelně |
|---|---|---|
| `00a_prep_units.py` | převod mm → m, jednotky scény, kontrola fragmentů | ne, jen jednou |
| `00b_remove_fragments.py` | odstranění fragmentů ze segmentace | neškodí |
| `01a_joint_fit_auto.py` | automatická detekce kloubních ploch + fit (koule, válec, sedlo) | ano |
| `01b_joint_fit_manual.py` | ruční fit na vybrané vrcholy (loket: `CAPITULUM`, `TROCHLEA_CYL`) | ruční výběr |
| `01c_trochlea_groove.py` | dno žlábku trochley → `TROCHLEA`, kontrola osy lokte | ano |
| `01d_check_axes.py` | číselná kontrola os (kolmost, PIP vs DIP, CMC I) | ano |
| `01e_export_joints.py` | export středů a os kloubů do JSON | ano |
| `02_build_armature.py` | armatura, osa pronace/supinace, `CTRL_wrist`, tuhé navázání meshů | ano* |
| `03a_controls_rom.py` | ovládací kroužky, limity rozsahu pohybu (ROM) | ano |
| `03b_ik.py` | IK prstů a palce, přepínač FK/IK | ano |
| `03c_coupling_sliders_ui.py` | vazba DIP–PIP, posuvníky (pěst, roztažení, opozice), poměr pohybu zápěstí, panel *Hand Rig* | ano |
| `04a_collisions_detect.py` | detekce kolizí kostí prstů (proxy, bezpečná vzdálenost, obarvení, kontrola rozsahu), panel *Hand Rig – kolize* | ano |
| `04b_collisions_stop.py` | zastavení pohybu při kolizi (bisekce k poslední platné póze), přepínač v panelu; nahrazuje modul z 04a | ano |
| `99_run_rig.py` | spustí 02 → 03a → 03b → 03c | ano |

\* `02` rig smaže a postaví znovu → vždy po něm spustit `03a`, `03b`, `03c` (nejsnáze `99_run_rig.py`).

## Konvence rigu

- Kolekce kostí: `DEF` (deformační, skryté), `MCH` (pomocné, skryté), `CTRL` (ovladače).
- Lokální **X** kosti = nafitovaná osa kloubu (flexe), **Z** = abdukce/dukce, **Y** = podél kosti.
- Pořadí Eulerových úhlů `YZX` = vnitřní sekvence flexe → dukce → axiální rotace (ISB).
- Rest pose = poloha ve skenu; anatomické úhly ve skenu jsou uložené na `CTRL_*`
  jako vlastnosti `<osa>_scan_deg`, znaménko flexe jako `<osa>_sign`.

## Zdroje rozsahů pohybu

- AAOS – prsty, zápěstí, loket, předloktí
- El-Shennawy M. et al. (2001), *J Hand Surg* 26A:1030–1035 – CMC II–V
- Cooney W. P. et al. (1981), *J Bone Joint Surg* – CMC I (F/E 53°, A/A 42°)
- Hollister A. et al. (1992) – mimoběžné osy CMC I
- Mentzel M. et al. (2011) – vazba DIP/PIP při sevření pěsti (II 0,77; III 0,75; IV 0,75; V 0,57)
- Kim et al. (2006), *J Korean Orthop Assoc* 41:315–321 – podíl radiokarpálního a mediokarpálního kloubu na flexi/extenzi zápěstí

## Panel Hand Rig

3D viewport → `N` → záložka **Hand Rig**: posuvníky pozic, vazba DIP–PIP, FK/IK pro každý prst
(tlačítko vybere IK cíl), poměr pohybu zápěstí, výchozí póza. Panel je v textovém bloku
`handrig_ui.py` (Register) – po otevření `.blend` se načte, pokud je povoleno
*Preferences → Save & Load → Auto Run Python Scripts*.
