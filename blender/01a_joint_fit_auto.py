# =============================================================================
# 01a_joint_fit_auto.py — Phase 1a: automatic articular-surface detection + fits
# -----------------------------------------------------------------------------
# Project   : Master's thesis – upper-limb rig (Blender 4.5.3)
# Input     : bone meshes in metres (00a, 00b)
# Output    : Empties JC_<joint> in collection "JointCenters" (centre, axis, radius,
#             RMS, validation by the opposing surface), vertex groups JC_<joint>
#             (convex surface) and JC_<joint>_P (opposing surface)
# Re-run    : yes – overwrites its Empties and vertex groups
# Method    : articular surface = vertices closer than d_min + D_EXTRA to the adjacent bone
#             with the normal facing it (CT does not show cartilage, gap ~ its
#             thickness). Fits: sphere (Gauss-Newton), cylinder (axis restricted to a cone
#             around the bone's ML direction from PCA), saddle (quadric surface -> 2 principal
#             curvatures -> 2 skew axes, Hollister).
# WARNING   : the elbow is fitted manually (01b, 01c) – deliberately absent here
#             so that JC_CAPITULUM and JC_TROCHLEA are not overwritten.
# =============================================================================
import bpy, time
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

# --- 1. Parameters ---
D_EXTRA  = 2.0    # mm above the minimum gap between bones
D_CAP    = 6.0    # mm absolute distance cap
EPS_PEN  = 0.3    # mm – points closer than this are taken regardless of the normal
R_MAX_MM = 30.0   # cylinder radius limit
MIN_PTS  = 30

def J(name, bone, partners, fit, ref=None, dex=D_EXTRA, cap=D_CAP, prior=None, cone=30.0):
    return dict(name=name, bone=bone, partners=partners, fit=fit, ref=ref,
                dex=dex, cap=cap, prior=prior, cone=cone)

# REF restricts the selection to the half of the bone closer to object REF
JOINTS = [
    J("ULNAR_HEAD",    "Ulna",        ["Radius"],              "SPHERE",   ref="Lunatum"),
    J("RADIOCARPAL",   "Radius",      ["Scaphoid", "Lunatum"], "SPHERE"),
    J("CAPITATE_HEAD", "Capitatum",   ["Lunatum", "Scaphoid"], "SPHERE"),
    J("CMC_I",         "Trapezium",   ["MC_I"],                "SADDLE"),
    J("MCP_I",         "MC_I",        ["Phal_I_Prox"],         "SPHERE"),
    J("IP_I",          "Phal_I_Prox", ["Phal_I_Dist"],         "CYLINDER", prior="ML"),
]
for f in ["II", "III", "IV", "V"]:
    JOINTS += [
        J(f"MCP_{f}", f"MC_{f}",         [f"Phal_{f}_Prox"],  "SPHERE"),
        J(f"PIP_{f}", f"Phal_{f}_Prox",  [f"Phal_{f}_Inter"], "CYLINDER", prior="ML"),
        J(f"DIP_{f}", f"Phal_{f}_Inter", [f"Phal_{f}_Dist"],  "CYLINDER", prior="ML"),
    ]

# --- 2. Geometry (world, mm) ---
_cache = {}
def geo(name):
    if name in _cache:
        return _cache[name]
    o = bpy.data.objects[name]; me = o.data; n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
    nr = np.empty(n * 3, np.float32); me.vertex_normals.foreach_get("vector", nr)
    M = np.array(o.matrix_world); R = M[:3, :3]; t = M[:3, 3]
    P = (co.reshape(-1, 3).astype(np.float64) @ R.T + t) * 1000.0
    N = nr.reshape(-1, 3).astype(np.float64) @ np.linalg.inv(R)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    flipped = False
    if np.mean(np.einsum('ij,ij->i', P - P.mean(0), N)) < 0:
        N = -N; flipped = True
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    bvh = BVHTree.FromPolygons(P.tolist(), tri.reshape(-1, 3).tolist())
    Y = P - P.mean(0); _, V = np.linalg.eigh(np.cov(Y.T))
    _cache[name] = dict(obj=o, P=P, N=N, bvh=bvh, c=P.mean(0), lo=P.min(0), hi=P.max(0),
                        ml=V[:, 1], long=V[:, 2], flipped=flipped)
    return _cache[name]

def contact(a, partners, ref, dex, cap):
    A = geo(a); P, N = A["P"], A["N"]
    idx = np.arange(len(P))
    if ref:
        dvec = geo(ref)["c"] - A["c"]
        idx = idx[(P[idx] - A["c"]) @ dvec > 0]
    best_d = np.full(len(P), np.inf); best_q = np.zeros_like(P)
    for b in partners:
        B = geo(b)
        m = np.all((P[idx] > B["lo"] - cap) & (P[idx] < B["hi"] + cap), axis=1)
        for i in idx[m]:
            loc, _, _, dist = B["bvh"].find_nearest(Vector(P[i]), cap)
            if loc is not None and dist < best_d[i]:
                best_d[i] = dist; best_q[i] = loc
    cand = np.where(np.isfinite(best_d))[0]
    diag = dict(n_cap=len(cand))
    if len(cand) == 0:
        return np.array([], int), np.nan, np.nan, diag
    d = best_d[cand]; dmin = d.min(); thr = min(dmin + dex, cap)
    facing = np.einsum('ij,ij->i', best_q[cand] - P[cand], N[cand]) > 0
    within = d <= thr
    sel = cand[within & (facing | (d < EPS_PEN))]
    diag.update(n_thr=int(within.sum()), p=np.percentile(d, [5, 25, 50]))
    return sel, dmin, thr, diag

# --- 3. Fits ---
def fit_sphere(X):
    mu = X.mean(0); Y = X - mu
    A = np.c_[2 * Y, np.ones(len(Y))]; b = (Y ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]; r = np.sqrt(max(x[3] + c @ c, 1e-12))
    for _ in range(30):
        d = Y - c; dist = np.linalg.norm(d, axis=1)
        Jm = np.c_[-d / dist[:, None], -np.ones(len(Y))]
        delta, *_ = np.linalg.lstsq(Jm, -(dist - r), rcond=None)
        c += delta[:3]; r += delta[3]
        if np.linalg.norm(delta) < 1e-8:
            break
    res = np.linalg.norm(Y - c, axis=1) - r
    return c + mu, r, np.sqrt((res ** 2).mean())

def basis(a):
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, h); u /= np.linalg.norm(u)
    return u, np.cross(a, u)

def circle2d(Q):
    A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:2]; r = np.sqrt(max(x[2] + c @ c, 1e-12))
    res = np.linalg.norm(Q - c, axis=1) - r
    return c, r, np.sqrt((res ** 2).mean())

def eval_dir(X, a):
    u, v = basis(a)
    c2, r, rms = circle2d(np.c_[X @ u, X @ v])
    return rms + max(r - R_MAX_MM, 0.0), c2, r, rms, u, v

def fib_hemisphere(k):
    i = np.arange(k) + 0.5
    z = i / k; phi = i * np.pi * (3 - np.sqrt(5)); rr = np.sqrt(1 - z ** 2)
    return np.c_[rr * np.cos(phi), rr * np.sin(phi), z]

def fit_cylinder(X, prior=None, cone_deg=30.0):
    mu = X.mean(0); Y = X - mu
    rng = np.random.default_rng(0)
    Ys = Y if len(Y) <= 1500 else Y[rng.choice(len(Y), 1500, replace=False)]
    cmin = np.cos(np.radians(cone_deg))
    if prior is None:
        dirs = fib_hemisphere(3000)
    else:
        dirs = fib_hemisphere(20000); dirs = dirs[np.abs(dirs @ prior) >= cmin]
    costs = np.array([eval_dir(Ys, a)[0] for a in dirs])
    best = dirs[int(costs.argmin())]; best_cost = costs.min(); spread = 0.1
    for _ in range(8):
        cand = best + rng.normal(scale=spread, size=(300, 3))
        cand /= np.linalg.norm(cand, axis=1)[:, None]
        if prior is not None:
            cand = cand[np.abs(cand @ prior) >= cmin]
        for a in cand:
            cst = eval_dir(Ys, a)[0]
            if cst < best_cost:
                best_cost, best = cst, a
        spread *= 0.5
    _, c2, r, rms, u, v = eval_dir(Y, best)
    p0 = c2[0] * u + c2[1] * v
    t = (Y - p0) @ best
    p0 = p0 + best * 0.5 * (t.min() + t.max())
    return p0 + mu, best, r, rms

def fit_saddle(X, toward):
    mu = X.mean(0); Y = X - mu
    _, V = np.linalg.eigh(np.cov(Y.T)); n = V[:, 0]
    if n @ toward < 0:
        n = -n
    e1 = V[:, 2]; e2 = np.cross(n, e1)
    x, y, z = Y @ e1, Y @ e2, Y @ n
    A = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    co, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b, c, _, _, f = co
    k, U = np.linalg.eigh(np.array([[2 * a, b], [b, 2 * c]]))
    rms = np.sqrt(((z - A @ co) ** 2).mean())
    p0 = mu + f * n; axes = {}
    for i in range(2):
        j = 1 - i
        ax = U[0, j] * e1 + U[1, j] * e2; ax /= np.linalg.norm(ax)
        axes["partner" if k[i] > 0 else "own"] = dict(c=p0 + n / k[i], a=ax, r=abs(1 / k[i]))
    return axes, rms, (k[0] * k[1] < 0)

# --- 4. Scene outputs ---
coll = bpy.data.collections.get("JointCenters")
if coll is None:
    coll = bpy.data.collections.new("JointCenters")
    bpy.context.scene.collection.children.link(coll)

def make_empty(name, c_mm, axis, kind, size_m, props):
    emp = bpy.data.objects.get(name)
    if emp is None:
        emp = bpy.data.objects.new(name, None); coll.objects.link(emp)
    for k in list(emp.keys()):
        del emp[k]
    emp.empty_display_type = kind; emp.empty_display_size = size_m
    rot = Vector(axis).to_track_quat('Z', 'Y').to_matrix().to_4x4()
    emp.matrix_world = Matrix.Translation(Vector(c_mm / 1000.0)) @ rot
    for k, v in props.items():
        emp[k] = v

def store_vg(objname, gname, idx):
    o = bpy.data.objects[objname]
    vg = o.vertex_groups.get(gname) or o.vertex_groups.new(name=gname)
    vg.remove(list(range(len(o.data.vertices))))
    if len(idx):
        vg.add([int(i) for i in idx], 1.0, 'REPLACE')

def perp_dist(p, a, q):
    w = q - p
    return np.linalg.norm(w - (w @ a) * a)

def ang(a, b):
    return np.degrees(np.arccos(min(1.0, abs(a @ b))))

# --- 5. Main loop ---
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

print("\n=== PHASE 1a – automatic joint fit ===")
T0 = time.time()
for jd in JOINTS:
    Jn, a, partners, fit = jd["name"], jd["bone"], jd["partners"], jd["fit"]
    sA, dmin, thr, dg = contact(a, partners, jd["ref"], jd["dex"], jd["cap"])
    PA = geo(a)["P"][sA]; store_vg(a, f"JC_{Jn}", sA)
    PB_list = []
    for b in partners:
        sB, _, _, _ = contact(b, [a], jd["ref"], jd["dex"], jd["cap"])
        PB_list.append(geo(b)["P"][sB]); store_vg(b, f"JC_{Jn}_P", sB)
    PB = np.vstack(PB_list) if PB_list else np.zeros((0, 3))
    pct = dg.get("p", [np.nan] * 3)
    diag = (f"gap_min={dmin:.2f} thr={thr:.2f} gap_p5/25/50={pct[0]:.1f}/{pct[1]:.1f}/{pct[2]:.1f} "
            f"n_thr={dg.get('n_thr', 0)} n_sel={len(PA)}"
            f"{' (normals flipped)' if geo(a)['flipped'] else ''}")
    if len(PA) < MIN_PTS:
        print(f"[{Jn:13s}] !! too few points | {diag}")
        continue
    meta = dict(fit=fit, bone=a, partners=",".join(partners), n_pts=int(len(PA)),
                gap_min_mm=float(dmin), thr_mm=float(thr))
    print(f"[{Jn:13s}] {fit:8s} | {diag}")

    if fit == "SPHERE":
        c, r, rms = fit_sphere(PA)
        val = ""
        if len(PB) >= MIN_PTS:
            cB, rB, _ = fit_sphere(PB)
            val = f" | opposing: dc={np.linalg.norm(c - cB):.2f} mm rP={rB:.1f}"
        meta.update(radius_mm=float(r), rms_mm=float(rms))
        make_empty(f"JC_{Jn}", c, np.array([0, 0, 1.0]), 'SPHERE', r / 1000.0, meta)
        print(f"    r={r:5.2f} RMS={rms:.3f} ({100*rms/r:4.1f} %){val}")

    elif fit == "CYLINDER":
        prior = geo(a)["ml"] if jd["prior"] == "ML" else None
        p, ax, r, rms = fit_cylinder(PA, prior, jd["cone"])
        dev = ang(ax, prior) if prior is not None else np.nan
        edge = "  !! at the cone boundary" if prior is not None and dev > jd["cone"] - 1 else ""
        val = ""
        if len(PB) >= MIN_PTS:
            pB, axB, rB, _ = fit_cylinder(PB, prior, jd["cone"])
            val = (f" | opposing: angle={ang(ax, axB):4.1f} deg d_perp={perp_dist(p, ax, pB):.2f} mm"
                   f" rP={rB:.1f}")
        meta.update(radius_mm=float(r), rms_mm=float(rms), axis=[float(x) for x in ax],
                    prior_dev_deg=float(dev))
        make_empty(f"JC_{Jn}", p, ax, 'SINGLE_ARROW', 0.02, meta)
        print(f"    r={r:5.2f} RMS={rms:.3f} ({100*rms/r:4.1f} %) deviation_from_ML={dev:4.1f} deg"
              f"{val}{edge}")

    elif fit == "SADDLE":
        toward = PB.mean(0) - PA.mean(0); toward /= np.linalg.norm(toward)
        axA, rmsA, sadA = fit_saddle(PA, toward)    # trapezium: own = FE
        axB, rmsB, sadB = fit_saddle(PB, -toward)   # MC I:      own = AA
        # each axis from the surface that is convex in that direction (centre inside its own bone)
        FE, AA = axA.get("own"), axB.get("own")
        FEv, AAv = axB.get("partner"), axA.get("partner")
        print(f"    saddle trapezium={'YES' if sadA else 'NO !!'}  MC_I={'YES' if sadB else 'NO !!'}"
              f"  RMS={rmsA:.3f}/{rmsB:.3f}")
        for key, A_, V_ in [("FE", FE, FEv), ("AA", AA, AAv)]:
            if A_ is None:
                print(f"    CMC_I_{key}: cannot be determined"); continue
            s = ""
            if V_ is not None:
                s = (f" | opposing: r={V_['r']:5.2f} angle={ang(A_['a'], V_['a']):4.1f} deg"
                     f" d_perp={perp_dist(A_['c'], A_['a'], V_['c']):.2f} mm")
            make_empty(f"JC_CMC_I_{key}", A_["c"], A_["a"], 'SINGLE_ARROW', 0.02,
                       dict(meta, radius_mm=float(A_["r"]), axis=[float(x) for x in A_["a"]]))
            print(f"    CMC_I_{key}: r={A_['r']:5.2f} mm{s}")

print(f"\nDone in {time.time()-T0:.0f} s.")
