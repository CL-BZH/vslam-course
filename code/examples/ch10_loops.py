"""Chapter 10 practical: place recognition and loop closure.

Produces four figures in course/figures, and the numbers that the chapter
quotes (numbers-ch10.tex):

  ch10_similarity.pdf  bag-of-words similarity between all keyframes of the
                       garden run, next to the true covisibility
  ch10_pr.pdf          precision and recall of the best candidate per
                       keyframe, with and without idf weighting, and after
                       geometric verification
  ch10_loops.pdf       the VO keyframes corrected by the loops found from
                       the images (correct and wrong loops shown), for the
                       default garden and for a strongly aliased fence
  ch10_valley.pdf      the worst wrong loop: least-squares cost and position
                       of the second keyframe when its heading is held

Usage:
  python examples/ch10_loops.py [--outdir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from numbers_file import Numbers  # noqa: E402
from vslam import ba, bow, features, lie, loop, optim, pnp  # noqa: E402
from vslam import posegraph as pg, robust, sim, twoview, vo  # noqa: E402

SIGMA = 0.5
SIG_T, SIG_R = 0.02, 0.004      # odometry factors (Chapter 9)

# The figures are drawn at the printed width (16 cm text width), so that
# the font sizes below are the sizes on paper. main() applies them; the
# notebooks, which import this module, keep their own settings.
FIG_W = 6.3
RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
      "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
      "lines.linewidth": 1.2}


def train_vocabulary(k: int = 500, seed: int = 99) -> bow.Vocabulary:
    """Learn the vocabulary (and idf) on a DIFFERENT garden, as a real
    system learns it offline on generic images."""
    world = sim.garden(np.random.default_rng(seed))
    base = sim.landmark_descriptors(world, np.random.default_rng(seed - 1))
    frames = sim.GardenSim().run(world, sim.boustrophedon(),
                                 sim.camera_mount(),
                                 np.random.default_rng(seed - 2))
    rng = np.random.default_rng(seed - 3)
    images = [sim.observe_descriptors(base, f, world, rng)
              for f in frames[::12]]
    return bow.Vocabulary.train(images, k=k, iters=8,
                                rng=np.random.default_rng(0))


def garden_keyframes(seed: int = 1, n_fence: int = 40,
                     personal: float = 0.04):
    """The test garden, the Chapter 7 keyframe VO, and per keyframe: its
    measurements, descriptors, VO pose, true pose and structure
    landmarks. `n_fence` and `personal` set the aliasing of the fence."""
    world = sim.garden(np.random.default_rng(0))
    base = sim.landmark_descriptors(world, np.random.default_rng(1),
                                    n_fence=n_fence, personal=personal)
    S = sim.GardenSim()
    frames = S.run(world, sim.boustrophedon(), sim.camera_mount(),
                   np.random.default_rng(seed))
    V = vo.StereoVO(S.stereo, SIGMA, rng=np.random.default_rng(seed))
    est = V.run(frames, frames[0].T_wc)
    kf = V.stats.keyframes
    rng = np.random.default_rng(5)
    desc = [sim.observe_descriptors(base, frames[k], world, rng) for k in kf]
    P = [est[k] for k in kf]
    G = [frames[k].T_wc for k in kf]
    sets = [set(frames[k].landmark[~world.grass[frames[k].landmark]]
                .tolist()) for k in kf]
    return world, S, [frames[k] for k in kf], desc, P, G, sets


def shared_matrix(sets):
    n = len(sets)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = len(sets[i] & sets[j])
    return M


def rms(A, B) -> float:
    return float(np.sqrt(np.mean([np.sum((a[:3, 3] - b[:3, 3]) ** 2)
                                  for a, b in zip(A, B)])))


def best_candidates(det: loop.LoopDetector):
    """Best (unverified) candidate of every keyframe: (j, i, normalised)."""
    out = []
    for j in range(len(det.kfs)):
        c = det.candidates(j)
        if c:
            out.append((j, c[0].i, c[0].normalised))
    return out


def pr_curve(cands, shared, positives, thresholds, min_shared=30):
    prec, rec = [], []
    for t in thresholds:
        acc = [(j, i) for j, i, s in cands if s >= t]
        good = sum(shared[i, j] >= min_shared for j, i in acc)
        prec.append(good / len(acc) if acc else 1.0)
        rec.append(good / max(positives, 1))
    return np.array(prec), np.array(rec)


# --------------------------------------------------------------------------
# Place recognition: the numbers of Sections 10.3 and 10.4
# --------------------------------------------------------------------------
def rows_of(G):
    """The lawn row (0, 1, ...) of each keyframe, and -1 in a turn (the
    optical axis more than 3 degrees away from the direction of the
    rows)."""
    heading = np.array([np.degrees(np.arctan2(T[1, 2], T[0, 2]))
                        for T in G])
    straight = np.minimum(abs(heading), abs(abs(heading) - 180)) < 3
    y = np.array([T[1, 3] for T in G])
    ys = np.unique(np.round(y[straight], 2))
    return np.where(straight, np.argmin(abs(y[:, None] - ys), axis=1), -1)


def score_numbers(num, voc, det, G, shared, gap=20) -> None:
    n = len(G)
    S = bow.score_matrix(np.array([k.bow for k in det.kfs]))
    row = rows_of(G)
    i, j = np.triu_indices(n, 1)
    both = (row[i] >= 0) & (row[j] >= 0) & (row[i] != row[j])
    same = (row[i] - row[j]) % 2 == 0           # driven the same way
    num.put("same", S[i, j][both & same].mean(), "{:.2f}")
    num.put("opposite", S[i, j][both & ~same].mean(), "{:.2f}")
    before = np.array([S[k, k - 1] for k in range(1, n)])
    num.put("denrow", np.median(before[row[1:] >= 0]), "{:.2f}")
    num.put("denturn", before.min(), "{:.2f}")
    old = j - i >= gap
    i, j = i[old], j[old]
    eta = S[i, j] / before[j - 1]
    num.put("base", 100 * np.mean(shared[i, j] >= 30), "{:.0f}")
    num.put("above", 100 * np.mean(eta >= det.min_norm), "{:.0f}")
    num.put("lowest", min(eta[j == k].max() for k in range(gap, n)),
            "{:.2f}")
    num.put("idfrare", 100 * np.exp(-voc.idf.max()), "{:.0f}")
    num.put("idfcommon", 100 * np.exp(-voc.idf.min()), "{:.0f}")


# --------------------------------------------------------------------------
# The two-keyframe bundle adjustment, looked at from inside
# --------------------------------------------------------------------------
def true_loop(G, c):
    return lie.se3_inv(G[c.i]) @ G[c.j]


def off(Z, T) -> float:
    """Distance between two positions of the second keyframe."""
    return float(np.linalg.norm(Z[:3, 3] - T[:3, 3]))


class HeadingHeld(ba.BAProblem):
    """The BA of two keyframes in which the second one does not turn about
    the vertical `up` (a unit vector in the frame of the first one)."""

    up: np.ndarray

    def _free(self, T):
        a = T[:3, :3].T @ self.up
        P = np.eye(6)
        P[3:, 3:] -= np.outer(a, a)
        return P

    def residuals_jacobians(self, cams=None, points=None):
        cams = self.cams if cams is None else cams
        r, A, B, depth = super().residuals_jacobians(cams, points)
        return r, A @ self._free(cams[1]), B, depth

    def schur(self, *blocks):
        S, *rest = super().schur(*blocks)     # singular about `up`
        return S + np.trace(S) * (np.eye(6) - self._free(self.cams[1])), *rest

    def retract(self, dc, dp):
        dc = dc.copy()
        dc[1] = self._free(self.cams[1]) @ dc[1]
        return super().retract(dc, dp)


def two_keyframe_problem(det, c, ia, ib, T, X, cls=ba.BAProblem):
    """The matches (ia, ib) of the keyframes c.i and c.j, the second one
    at T in the frame of the first one, the points at X."""
    A, B, m = det.kfs[c.i], det.kfs[c.j], len(ia)
    return cls(det.st.cam.K, [np.eye(4), T], X.copy(),
               np.r_[np.zeros(m, int), np.ones(m, int)],
               np.r_[np.arange(m), np.arange(m)],
               np.vstack([A.z[ia], B.z[ib]]), det.st.baseline, det.sigma,
               {0})


def verification(det, c, start="five-point", threshold=1.5, truth=None):
    """The steps of LoopDetector.verify, with a choice of the start of the
    BA ("five-point", "pnp" or "truth") and of the RANSAC threshold (in
    sigma / f). None if fewer than min_inliers matches are left; else the
    start, the relative pose, the points, the matches, the robust cost, the
    squared whitened residuals per degree of freedom, the covariance."""
    A, B, cam = det.kfs[c.i], det.kfs[c.j], det.st.cam
    ia = np.nonzero(A.valid)[0]
    m = features.match(A.desc[ia], B.desc, ratio=0.8, mutual=True)
    ia, ib = ia[m[:, 0]], m[:, 1]

    def norm(z):
        return np.column_stack([(z[:, 0] - cam.cx) / cam.fx,
                                (z[:, 1] - cam.cy) / cam.fy])

    xa, xb = norm(A.z[ia]), norm(B.z[ib])
    E, inl = twoview.five_point_ransac(xa, xb,
                                       threshold * det.sigma / cam.fx)
    if E is None or inl.sum() < det.min_inliers:
        return None
    if start == "five-point":
        rel = twoview.recover_pose(E, xa[inl], xb[inl])
        ok = B.valid[ib[inl]]
        d = (B.points[ib[inl]][ok] - A.points[ia[inl]][ok] @ rel.R.T) @ rel.t
        T0 = lie.se3_inv(lie.make_T(rel.R, np.median(d) * rel.t))
    elif start == "pnp":                   # as the VO does, on the matches
        T0 = lie.se3_inv(pnp.pnp_ransac(
            A.points[ia], xb, 3 * det.sigma / cam.fx,
            rng=np.random.default_rng(0)).model)
    else:
        T0 = truth
    ia, ib = ia[inl], ib[inl]
    pb = two_keyframe_problem(det, c, ia, ib, T0, A.points[ia])
    sol = ba.solve(pb, kernel=robust.Cauchy(2.0), max_iters=30)
    r, _, _, depth = pb.residuals_jacobians()
    k = len(ia)
    s = np.sum(r * r, axis=1).reshape(2, k)
    ok = np.all((s < 27.0) & (depth.reshape(2, k) > 0), axis=0)
    if ok.sum() < det.min_inliers:
        return None
    last = two_keyframe_problem(det, c, ia[ok], ib[ok], sol.cams[1],
                                sol.points[ok])
    return dict(start=T0, Z=sol.cams[1], X=sol.points[ok], ia=ia[ok],
                ib=ib[ok], cost=sol.costs[-1],
                fit=s[:, ok].sum() / (3 * ok.sum() - 6),
                cov=ba.camera_covariance(last)[1])


def verification_numbers(num, det, found, G) -> None:
    """Section 10.5: depths of the shared landmarks, honesty of the
    covariance, and what the start of the BA changes."""
    row = rows_of(G)
    num.put("looprows", sum(row[c.i] >= 0 and row[c.j] >= 0 for c in found))
    default = [verification(det, c) for c in found]
    for c, v in zip(found, default):
        assert np.allclose(v["Z"], c.Z), "not the steps of verify"
    # true depths in keyframe i: the points of the BA are close enough
    Z = np.concatenate([v["X"][:, 2] for v in default])
    num.put("depthlow", np.percentile(Z, 25), "{:.0f}")
    num.put("depthhigh", np.percentile(Z, 75), "{:.0f}")

    def squared_errors(vs):
        out = []
        for c, v in zip(found, vs):
            if v is not None:
                e = lie.se3_log(lie.se3_inv(v["Z"]) @ true_loop(G, c))
                out.append(e @ np.linalg.solve(v["cov"], e))
        return np.array(out)

    chi2_median = 5.348                   # 6 degrees of freedom
    wide = [verification(det, c, threshold=6.0) for c in found]
    for key, vs in [("nees", default), ("neeswide", wide)]:
        num.put(key, np.median(squared_errors(vs)) / chi2_median, "{:.1f}")
    p = [verification(det, c, start="pnp") for c in found]
    first = [off(v["start"], true_loop(G, c)) for c, v in zip(found, p)
             if v is not None]
    num.put("pnplow", np.percentile(first, 25), "{:.1f}")
    num.put("pnphigh", np.percentile(first, 75), "{:.1f}")
    num.put("pnpwrong", sum(off(v["Z"], true_loop(G, c)) > 0.5
                            for c, v in zip(found, p) if v is not None))
    print("start of the BA from PnP: quartiles of the error",
          np.round(np.percentile(first, [25, 50, 75]), 2))


# --------------------------------------------------------------------------
# The wrong loops (Section 10.6)
# --------------------------------------------------------------------------
def heading_error(G, c) -> float:
    """Rotation of the measured second keyframe about the vertical,
    relative to the true one [rad], positive to the left."""
    R = G[c.i][:3, :3] @ c.Z[:3, :3] @ G[c.j][:3, :3].T
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrong_loop_numbers(num, world, kfr, det, found, err, G):
    """The three kinds of wrong loops. Returns the worst loop and the
    loops that are wrong and certain."""
    kinds = {"imprecise": [], "valley": [], "certain": []}
    fits, dist = [], []
    for c, e in zip(found, err):
        v = verification(det, c)
        if e <= 0.5:
            fits.append(v["fit"])
            continue
        w = verification(det, c, start="truth", truth=true_loop(G, c))
        lm = kfr[c.i].landmark[c.pairs[:, 0]]
        dist += [np.median(np.linalg.norm(world.points[lm] - G[k][:3, 3],
                                          axis=1)) for k in (c.i, c.j)]
        kind = ("imprecise" if off(v["Z"], w["Z"]) < 0.05 else
                "certain" if v["fit"] > 1.5 else "valley")
        sd = np.sqrt(np.trace(c.cov[:3, :3]))
        kinds[kind].append((c, e, v, w, sd))
        print(f"    ({c.i:3d},{c.j:3d}) {kind:9s} {e:.2f} m, announced "
              f"{sd:.2f} m, heading {np.degrees(heading_error(G, c)):6.1f} "
              f"deg, residuals {v['fit']:.2f}, {len(c.pairs)} inliers")
    num.put("objmin", min(dist), "{:.1f}")
    num.put("objmax", max(dist), "{:.1f}")
    pairs = [len(k[0].pairs) for ks in kinds.values() for k in ks]
    num.put("pairsmin", min(pairs))
    num.put("pairsmax", max(pairs))
    imp = kinds["imprecise"]
    num.put("nimp", len(imp))
    num.put("impmin", min(k[1] for k in imp), "{:.1f}")
    num.put("impmax", max(k[1] for k in imp), "{:.1f}")
    num.put("impsdmin", min(k[4] for k in imp), "{:.1f}")
    num.put("impsdmax", max(k[4] for k in imp), "{:.1f}")
    ratio = [k[1] / k[4] for k in imp]          # error / announced
    num.put("impratmin", min(ratio), "{:.1f}")
    num.put("impratmax", max(ratio), "{:.1f}")
    (c, e, v, w, _), = kinds["valley"]
    a = abs(heading_error(G, c))
    num.put("worst", e, "{:.1f}")
    num.put("worstdeg", np.degrees(a), "{:.0f}")
    num.put("worstrad", a, "{:.2f}")
    num.put("worstratio", e / a, "{:.0f}")
    num.put("worstx", -c.Z[0, 3], "{:.1f}")
    num.put("worsttrue", true_loop(G, c)[0, 3], "{:.0f}")
    num.put("worstcost", v["cost"], "{:.0f}")
    num.put("worstbest", w["cost"], "{:.0f}")
    cer = kinds["certain"]
    num.put("ncer", len(cer))
    num.put("cermin", min(k[1] for k in cer), "{:.1f}")
    num.put("cermax", max(k[1] for k in cer), "{:.1f}")
    num.put("cersd", 100 * max(k[4] for k in cer), "{:.0f}")
    num.put("cerfit", min(k[2]["fit"] for k in cer), "{:.1f}")
    fits += [k[2]["fit"] for k in imp + kinds["valley"]]
    num.put("fitmax", max(fits), "{:.1f}")
    num.put("fitmed", np.median(fits), "{:.1f}")
    # the spread of the inliers over the width of the image
    x = np.array([np.std(det.kfs[c.i].z[c.pairs[:, 0], 0]) for c in found])
    lost = np.mean(x[err <= 0.5] <= x[err > 0.5].max())
    num.put("spreadlost", 100 * lost, "{:.0f}")
    return c, [k[0] for k in cer]


def follow_valley(det, c, G, headings):
    """Least-squares cost and position of the second keyframe, its heading
    error held at each value of `headings` [deg] in turn and everything
    else optimised, starting from the truth."""
    T = true_loop(G, c)
    up = G[c.i][:3, :3].T @ np.array([0.0, 0.0, 1.0])
    ia, ib = c.pairs.T
    out = {}
    for side in (1, -1):
        Tk, X, last = T, det.kfs[c.i].points[ia], 0.0
        for a in sorted((h for h in headings if h * side >= 0), key=abs):
            # start: the last answer, turned round the middle of the object
            D = lie.so3_exp(np.radians(a - last) * up)
            mid = np.median(X, axis=0)
            Tk = lie.make_T(D @ Tk[:3, :3], mid + D @ (Tk[:3, 3] - mid))
            pb = two_keyframe_problem(det, c, ia, ib, Tk, X, HeadingHeld)
            pb.up = up
            sol = ba.solve(pb, max_iters=300, tol=1e-10)
            Tk, X, last = sol.cams[1], sol.points, a
            out[a] = (sol.costs[-1], Tk)
    return [out[a] for a in headings]


def fig_valley(outdir, num, world, kfr, det, c, G) -> None:
    deg = np.arange(-40, 25, 1.0)
    res = follow_valley(det, c, G, deg)
    cost = np.array([r[0] for r in res])
    W = [G[c.i] @ r[1] for r in res]              # in the world
    at = {d: k for k, d in enumerate(deg)}
    flat = slice(at[0], at[12] + 1)
    num.put("flat", np.ptp(cost[flat]), "{:.1f}")
    num.put("flatmove", off(res[at[12]][1], res[at[0]][1]), "{:.1f}")
    # the angle by which the second camera has gone round the trunk, and the
    # held heading error at which it would be back at the first one
    mid = np.median(world.points[kfr[c.i].landmark[c.pairs[:, 0]]], axis=0)
    a1, a2 = [np.arctan2(*(G[k][:3, 3] - mid)[1::-1]) for k in (c.i, c.j)]
    num.put("goneround", np.degrees(abs(a2 - a1)), "{:.0f}")
    num.put("ridge", -deg[np.argmax(cost)], "{:.0f}")
    left = deg < -15
    k2, k1 = np.argmin(np.where(left, cost, np.inf)), \
        np.argmin(np.where(left, np.inf, cost))
    print(f"valley: bottoms at {deg[k1]:.0f} and {deg[k2]:.0f} deg, costs "
          f"{cost[k1]:.1f} and {cost[k2]:.1f}, top {cost.max():.0f}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIG_W, 2.85),
                               gridspec_kw={"width_ratios": [1, 1.06]})
    a.semilogy(deg, cost, "-", color="0.3")
    low = np.where(cost < cost[k2] + 10, cost, np.nan)
    a.plot(deg, low, "-", color="tab:orange", lw=2.5)
    a.plot(0, cost[at[0]], "o", color="k", ms=5, label="true heading")
    h = np.degrees(heading_error(G, c))
    a.plot(h, np.interp(h, deg, cost), "*", color="tab:red", ms=9,
           label="accepted loop")
    a.set_xlabel("heading error, held [degrees]")
    a.set_ylabel("least-squares cost")
    a.set_yticks([100, 200, 400, 800], ["100", "200", "400", "800"])
    a.minorticks_off()
    a.legend(loc="upper right")
    tree = world.points[world.kind == "tree"]
    b.scatter(tree[:, 0], tree[:, 1], s=1, color="0.5")
    lm = world.points[kfr[c.i].landmark[c.pairs[:, 0]]]
    b.text(*(np.median(lm[:, :2], axis=0) + [0.6, 0.0]), "the trunk",
           color="0.4", va="center")
    q = np.array([T[:2, 3] for T in W])
    b.plot(q[:, 0], q[:, 1], "-", color="0.3")
    b.plot(*np.where(np.isfinite(low)[:, None], q, np.nan).T, "-",
           color="tab:orange", lw=2.5)

    def camera(T, col, label, at, **kw):
        z = T[:2, 2] / np.linalg.norm(T[:2, 2])
        b.annotate("", T[:2, 3] + 1.8 * z, T[:2, 3],
                   arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        b.plot(*T[:2, 3], "o", color=col, ms=4)
        b.annotate(label, T[:2, 3], xytext=at, color=col, va="center",
                   textcoords="offset points", **kw)

    camera(G[c.i], "tab:blue", "$i$", (6, 0))
    camera(G[c.j], "k", "$j$, true", (6, 0))
    camera(G[c.i] @ c.Z, "tab:red", "$j$, accepted", (6, 0))
    b.set_aspect("equal")
    b.set_xlim(-4, 11.5)
    b.set_ylim(-3.8, 10.2)
    b.set_xticks(range(-2, 11, 4))
    b.set_xlabel("x [m]")
    b.set_ylabel("y [m]")
    fig.tight_layout(pad=0.2, w_pad=2.0)
    fig.savefig(outdir / "ch10_valley.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    args = ap.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    num = Numbers("10", out)

    voc = train_vocabulary()
    world, S, kfr, desc, P, G, sets = garden_keyframes()
    n = len(P)
    shared = shared_matrix(sets)
    gap = 20
    positives = sum(any(shared[i, j] >= 30 for i in range(0, j - gap + 1))
                    for j in range(n))

    dets = {}
    for name, idf in [("tf-idf", True), ("tf only", False)]:
        d = loop.LoopDetector(voc, S.stereo, use_idf=idf,
                              rng=np.random.default_rng(0))
        for f, ds in zip(kfr, desc):
            d.add(f.z, ds)
        dets[name] = d

    # ---------------------------------------------------- similarity
    det = dets["tf-idf"]
    num.put("nkf", n)
    num.put("positives", positives)
    score_numbers(num, voc, det, G, shared)
    V = np.array([k.bow for k in det.kfs])
    Sm = bow.score_matrix(V)
    np.fill_diagonal(Sm, np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 2.75))
    im0 = ax[0].imshow(Sm, cmap="Greens")
    ax[0].set_title("bag-of-words score (tf-idf)")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    im1 = ax[1].imshow(shared, cmap="Greys", vmax=150)
    ax[1].set_title("structure landmarks seen by both")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xlabel("keyframe $j$")
        a.set_ylabel("keyframe $i$")
    fig.tight_layout(pad=0.2, w_pad=2.0)
    fig.savefig(out / "ch10_similarity.pdf")

    # ---------------------------------------------------- precision/recall
    ths = np.linspace(0.2, 1.2, 41)
    fig, ax = plt.subplots(figsize=(FIG_W, 2.8))
    for (name, d), col in zip(dets.items(), ["tab:green", "tab:orange"]):
        p, r = pr_curve(best_candidates(d), shared, positives, ths)
        ax.plot(r, p, "-", color=col, label=f"best BoW candidate, {name}")
        k = np.argmin(np.abs(ths - d.min_norm))
        ax.plot(r[k], p[k], "o", color=col)
        print(f"best candidate, {name}, threshold {d.min_norm}: "
              f"precision {p[k]:.2f}, recall {r[k]:.2f}")
        if d is det:
            num.put("prec", 100 * p[k], "{:.0f}")
            num.put("rec", 100 * r[k], "{:.0f}")
    found = [c for j in range(n) if (c := det.detect(j)) is not None]
    err = np.array([np.linalg.norm((lie.se3_inv(G[c.i]) @ G[c.j])[:3, 3]
                                   - c.Z[:3, 3]) for c in found])
    good = err < 0.5            # a loop is correct if its translation
                                # error is below 0.5 m
    js = {c.j for c, g in zip(found, good) if g}
    print(f"after verification: precision {np.mean(good):.2f}, "
          f"recall {len(js) / positives:.2f}")
    ax.plot(len(js) / positives, np.mean(good), "*", ms=10,
            color="tab:blue", label="after geometric verification")
    ax.set_xlabel("recall (keyframes with a true loop, found)")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "ch10_pr.pdf")
    verification_numbers(num, det, found, G)

    # ---------------------------------------------------- pose graph
    # two gardens: the default fence (40 picket prototypes, 4 % personal
    # bits) and a strongly aliased one (5 prototypes, 2 %)
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 4.25))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.95, bottom=0.41,
                        wspace=0.2)
    for ax, (nf, pers) in zip(axes, [(40, 0.04), (5, 0.02)]):
        if nf == 40:
            res = (world, kfr, P, G, det, found, err)
        else:
            w2, S2, kfr2, desc2, P2, G2, _ = garden_keyframes(
                n_fence=nf, personal=pers)
            d2 = loop.LoopDetector(voc, S2.stereo,
                                   rng=np.random.default_rng(0))
            for f, ds in zip(kfr2, desc2):
                d2.add(f.z, ds)
            f2 = [c for j in range(n) if (c := d2.detect(j)) is not None]
            e2 = np.array([np.linalg.norm(
                (lie.se3_inv(G2[c.i]) @ G2[c.j])[:3, 3] - c.Z[:3, 3])
                for c in f2])
            res = (w2, kfr2, P2, G2, d2, f2, e2)
        wd, kf_, P_, G_, d_, f_, e_ = res
        wrong = e_ > 0.5
        edges = pg.odometry_edges(P_, SIG_T, SIG_R) + loop.loop_edges(f_)
        Q_l2 = optim.levenberg_marquardt(pg.PoseGraphProblem(edges, n),
                                         P_).x
        Q = optim.levenberg_marquardt(pg.PoseGraphProblem(edges, n), P_,
                                      kernel=robust.Cauchy(1.0)).x
        s = wd.points
        ax.scatter(s[~wd.grass, 0], s[~wd.grass, 1], s=1, color="0.75")
        g = np.array([T[:3, 3] for T in G_])
        for c, w in zip(f_, wrong):
            ax.plot(g[[c.i, c.j], 0], g[[c.i, c.j], 1],
                    color="tab:red" if w else "tab:blue",
                    lw=1.2 if w else 0.5, alpha=0.9 if w else 0.4)
        ax.plot([], [], color="tab:blue", lw=1.2,
                label=f"{(~wrong).sum()} correct loops")
        ax.plot([], [], color="tab:red", lw=1.2,
                label=f"{wrong.sum()} wrong loop{'s'[:wrong.sum() - 1]} "
                "(> 0.5 m)")
        ax.plot(g[:, 0], g[:, 1], "k", lw=2, label="truth")
        for X, col, lab in [(P_, "tab:orange", "VO keyframes"),
                            (Q_l2, "0.4", "least squares"),
                            (Q, "tab:green", "Cauchy kernel")]:
            p = np.array([T[:3, 3] for T in X])
            ax.plot(p[:, 0], p[:, 1], ".-", color=col, ms=2, lw=0.8,
                    label=f"{lab}: RMS {100 * rms(X, G_):.1f} cm")
        ax.set_aspect("equal")
        ax.set_xlim(-4, 16)
        ax.set_ylim(-4, 13)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{nf} picket prototypes, "
                     f"{100 * pers:.0f} % personal bits")
        ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.18))
        # are the inlier matches of the wrong loops wrong?
        right = [np.mean(kf_[c.i].landmark[c.pairs[:, 0]]
                         == kf_[c.j].landmark[c.pairs[:, 1]])
                 for c, w in zip(f_, wrong) if w]
        print(f"[{nf} prototypes] {len(f_)} verified loops, {wrong.sum()} "
              f"wrong, median error of the others "
              f"{100 * np.median(e_[~wrong]):.1f} cm; correct matches "
              f"among the inliers of the wrong loops: "
              f"{100 * np.mean(right) if right else 100:.0f} %")
        print(f"    RMS: VO {100 * rms(P_, G_):.1f} cm, least squares "
              f"{100 * rms(Q_l2, G_):.1f} cm, Cauchy {100 * rms(Q, G_):.1f} cm")
        key = "" if nf == 40 else "a"        # default, aliased
        for k, v, fmt in [
                ("loops", len(f_), "{}"), ("wrong", wrong.sum(), "{}"),
                ("med", 100 * np.median(e_), "{:.0f}"),
                ("wmin", e_[wrong].min(), "{:.2f}" if nf == 40 else "{:.1f}"),
                ("wmax", e_[wrong].max(), "{:.1f}"),
                ("ls", 100 * rms(Q_l2, G_), "{:.1f}"),
                ("cauchy", 100 * rms(Q, G_), "{:.1f}")]:
            num.put(key + k, v, fmt)
        if nf != 40:
            worst, certain = wrong_loop_numbers(num, wd, kf_, d_, f_, e_, G_)
            rest = [c for c in f_ if c not in certain]
            Q_r = optim.levenberg_marquardt(pg.PoseGraphProblem(
                pg.odometry_edges(P_, SIG_T, SIG_R) + loop.loop_edges(rest),
                n), P_).x
            num.put("cerwithout", 100 * rms(Q_r, G_), "{:.1f}")
            aliased = (wd, kf_, d_, worst, G_)
        # temporal consistency (DBoW2): keep a loop (i, j) only if
        # keyframe j - 1 or j + 1 also closed a loop near i
        by_j = {c.j: c for c in f_}
        cons = [w for c, w in zip(f_, wrong)
                if any(k in by_j and abs(by_j[k].i - c.i) <= 4
                       for k in (c.j - 1, c.j + 1))]
        print(f"    temporal consistency keeps {len(cons)} loops, "
              f"{sum(cons)} wrong")
        num.put(key + "temporal", len(cons))
        num.put(key + "temporalwrong", sum(cons))
    fig.savefig(out / "ch10_loops.pdf")
    fig_valley(out, num, *aliased)
    num.save()
    print("figures and numbers written to", out)


if __name__ == "__main__":
    main()
