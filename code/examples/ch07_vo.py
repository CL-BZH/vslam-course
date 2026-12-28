"""Chapter 7 practical: PnP and stereo visual odometry in a garden.

Produces three figures and a file of numbers in course/figures:

  ch07_pnp.pdf    camera pose from known points: error versus outliers,
                  and versus the relief of the scene (the DLT needs it)
  ch07_vo.pdf     top view of the simulated garden with the true and the
                  estimated mower trajectories (keyframe and
                  frame-to-frame stereo VO)
  ch07_drift.pdf  position error versus distance driven, and while the
                  mower stands still
  numbers-ch07.tex  numbers quoted in the course

Usage:
  python examples/ch07_vo.py [--outdir DIR] [--seeds N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vslam import lie, metrics, optim, pnp, robust, sim, vo  # noqa: E402
from vslam.camera import look_at  # noqa: E402
from numbers_file import Numbers  # noqa: E402

K = np.array([[458.7, 0, 367.2], [0, 457.3, 248.4], [0, 0, 1.0]])
SIGMA = 0.5

# The figures are drawn at the printed width (16 cm text width), so that
# the font sizes below are the sizes on paper. main() applies them; the
# notebooks, which import this module, keep their own settings.
FIG_W = 6.3
RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
      "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
      "lines.linewidth": 1.2}


def pnp_trial(rng, outlier_frac=0.0, relief=1.0, n=100):
    """Errors (metres) of three PnP estimators on one random scene."""
    T_wc = look_at(np.array([0.0, -5.0, 1.0]), np.array([0.0, 2.0, 0.4]))
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(0, 6, n),
                         np.abs(rng.normal(0, relief, n))])
    T_cw = lie.se3_inv(T_wc)
    q = X @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = q[:, :2] / q[:, 2:] @ K[:2, :2].T + K[:2, 2]
    z += rng.normal(0, SIGMA, z.shape)
    out = rng.random(n) < outlier_frac
    z[out] = rng.uniform([0, 0], [752, 480], (out.sum(), 2))
    x = (z - K[:2, 2]) / np.diag(K)[:2]
    res = {}
    T = pnp.pnp_dlt(X, x)
    res["DLT (all points)"] = np.inf if T is None else \
        np.linalg.norm(lie.se3_inv(T)[:3, 3] - T_wc[:3, 3])
    r = pnp.pnp_ransac(X, x, 3 * SIGMA / K[0, 0], rng=rng)
    T0 = lie.se3_inv(r.model)
    res["P3P + RANSAC"] = np.linalg.norm(T0[:3, 3] - T_wc[:3, 3])
    sol = optim.levenberg_marquardt(pnp.MonoPoseProblem(K, X, z, SIGMA), T0,
                                    kernel=robust.Cauchy(2.0))
    res["P3P + RANSAC + LM (Cauchy)"] = np.linalg.norm(sol.x[:3, 3]
                                                       - T_wc[:3, 3])
    return res


def pnp_example(num: Numbers) -> None:
    """The numbers of sections 2 and 3 of the notebook: the solutions of one
    P3P sample, and three ways to use the RANSAC pose with 35 % of outliers.
    The draws are those of the notebook, in the same order."""
    rng = np.random.default_rng(0)
    T_wc = look_at(np.array([0.0, -5.0, 1.0]), np.array([0.0, 2.0, 0.4]))
    T_cw = lie.se3_inv(T_wc)

    def image(X):
        q = X @ T_cw[:3, :3].T + T_cw[:3, 3]
        return q[:, :2] / q[:, 2:]

    def error(T):
        return np.linalg.norm(T[:3, 3] - T_wc[:3, 3])

    for relief in (1.0, 0.0):               # section 1, not used here
        rng.uniform(-3, 3, 50), rng.uniform(0, 6, 50)
        rng.normal(0, relief, 50)
    X = np.column_stack([rng.uniform(-3, 3, 4), rng.uniform(0, 6, 4),
                         rng.uniform(0, 2, 4)])
    x = image(X)
    far, px = max((error(lie.se3_inv(T)),
                   pnp.reprojection_errors(T, X[3:], x[3:])[0] * K[0, 0])
                  for T in pnp.p3p(X[:3], x[:3]))
    num.put("ptpfar", far, "{:.0f}")        # m
    num.put("ptppx", px, "{:.0f}")
    n = 120
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(0, 6, n),
                         rng.uniform(0, 2.5, n)])
    z = image(X) @ K[:2, :2].T + K[:2, 2] + rng.normal(0, SIGMA, (n, 2))
    out = rng.random(n) < 0.35
    z[out] = rng.uniform([0, 0], [752, 480], (out.sum(), 2))
    r = pnp.pnp_ransac(X, (z - K[:2, 2]) / np.diag(K)[:2],
                       3 * SIGMA / K[0, 0], rng=rng)
    T0 = lie.se3_inv(r.model)
    pb = pnp.MonoPoseProblem(K, X, z, SIGMA)
    lsq = optim.levenberg_marquardt(pb, T0).x
    rob = optim.levenberg_marquardt(pb, T0, kernel=robust.Cauchy(2.0)).x
    num.put("refransac", 100 * error(T0), "{:.0f}")     # cm
    num.put("reflsq", error(lsq), "{:.0f}")             # m
    num.put("refcauchy", 1000 * error(rob), "{:.0f}")   # mm


def fig_pnp(outdir: Path, trials: int, num: Numbers) -> None:
    rng = np.random.default_rng(0)
    cols = {"DLT (all points)": "tab:orange", "P3P + RANSAC": "tab:blue",
            "P3P + RANSAC + LM (Cauchy)": "tab:green"}
    fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    gain = []
    for a, xs, key, xlabel in [
            (ax[0], [0.0, 0.1, 0.2, 0.3, 0.5, 0.7], "outlier_frac",
             "outliers [%]"),
            (ax[1], [0.0, 0.01, 0.03, 0.1, 0.3, 1.0], "relief",
             "relief $r$ [m], drawn at $r$ + 3 mm")]:
        med = {m: [] for m in cols}
        for v in xs:
            runs = [pnp_trial(rng, **{key: v}) for _ in range(trials)]
            for m in cols:
                med[m].append(np.median([r_[m] for r_ in runs]))
        xx = 100 * np.array(xs) if key == "outlier_frac" else \
            np.array(xs) + 0.003
        gain += [a_ / b_ for a_, b_ in zip(med["P3P + RANSAC"],
                                           med["P3P + RANSAC + LM (Cauchy)"])]
        for m, c in cols.items():
            a.plot(xx, med[m], "o-", color=c, ms=4, label=m)
        a.set_yscale("log")
        if key == "relief":
            a.set_xscale("log")
        a.set_xlabel(xlabel)
        a.set_ylabel("median position error [m]")
    ax[0].set_title("100 points, relief 1 m")
    ax[1].set_title("100 points, no outliers")
    ax[0].legend(loc="center right", bbox_to_anchor=(1, 0.52))
    fig.tight_layout(pad=0.2, w_pad=1.5)
    fig.savefig(outdir / "ch07_pnp.pdf")
    num.put("gainmin", min(gain), "{:.0f}")
    num.put("gainmax", max(gain), "{:.0f}")


def run_vo(seed: int, poses, survive: float = 0.97):
    rng = np.random.default_rng(seed)
    world = sim.garden(np.random.default_rng(0))
    S = sim.GardenSim(survive=survive)
    frames = S.run(world, poses, sim.camera_mount(), rng)
    out = {}
    for name, every in [("keyframes", False), ("frame-to-frame", True)]:
        V = vo.StereoVO(S.stereo, SIGMA, keyframe_every_frame=every,
                        rng=np.random.default_rng(seed))
        out[name] = (V.run(frames, frames[0].T_wc), V)
    return world, frames, out


def fig_vo(outdir: Path, num: Numbers) -> None:
    world, frames, out = run_vo(0, sim.boustrophedon())
    gt = np.array([f.T_wc[:3, 3] for f in frames])
    fig, ax = plt.subplots(figsize=(FIG_W, 3.7))
    s = world.points
    ax.scatter(s[~world.grass, 0], s[~world.grass, 1], s=1, color="0.6",
               label="structure landmarks")
    ax.scatter(s[world.grass, 0], s[world.grass, 1], s=1,
               color="tab:green", alpha=0.3, label="grass landmarks")
    ax.plot(gt[:, 0], gt[:, 1], "k", lw=2, label="truth (camera)")
    for (name, (est, V)), col in zip(out.items(), ["tab:orange",
                                                   "tab:blue"]):
        e = np.array([T[:3, 3] for T in est])
        rmse = np.sqrt(np.mean(np.sum((e - gt) ** 2, axis=1)))
        ax.plot(e[:, 0], e[:, 1], color=col, lw=1.2,
                label=f"{name}:\nRMS error {100 * rmse:.0f} cm")
        num.put("rmskf" if name == "keyframes" else "rmsff", 100 * rmse,
                "{:.0f}")
        if name == "keyframes":
            kf = e[V.stats.keyframes]
            ax.plot(kf[:, 0], kf[:, 1], ".", color=col, ms=4)
    ax.set_aspect("equal")
    ax.set_xlim(-4, 16)
    ax.set_ylim(-4, 12.6)
    ax.set_xticks(range(-4, 17, 2))
    ax.set_anchor("W")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), markerscale=4,
              frameon=False, borderaxespad=0.3, labelspacing=0.9)
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / "ch07_vo.pdf")
    L = np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1))
    print(f"trajectory length {L:.1f} m, {len(frames)} frames")
    for name, (est, V) in out.items():
        e = np.array([T[:3, 3] for T in est])
        print(f"{name:>15}: {len(V.stats.keyframes)} keyframes, "
              f"final error {100 * np.linalg.norm(e[-1] - gt[-1]):.1f} cm, "
              f"failures {V.stats.failures}")


class TrueDepthVO(vo.StereoVO):
    """The keyframe VO with one change: the points stored at a keyframe are
    the true landmarks (seen from the estimated pose of the keyframe)
    instead of the triangulated ones. Needs the true frames and the world."""

    def __init__(self, stereo, sigma, frames, world, **kw) -> None:
        super().__init__(stereo, sigma, **kw)
        self.frames, self.world = frames, world

    def _keyframe(self, T_wc, ids, z, frame):
        T = super()._keyframe(T_wc, ids, z, frame)
        f = self.frames[frame]
        landmark = dict(zip(f.track_ids.tolist(), f.landmark))
        to_est = T_wc @ lie.se3_inv(f.T_wc)
        self.map = {i: to_est[:3, :3] @ self.world.points[landmark[i]]
                    + to_est[:3, 3] for i in self.map}
        return T


def drift_numbers(runs, world, exact_seeds: int = 3) -> dict[str, float]:
    """Where the drift of the keyframe VO comes from. `runs` holds
    (frames, estimated poses, keyframe indices), one per noise draw."""
    # heading error after 5 m (frame 100): mean and spread over the draws
    head = [np.degrees(lie.so3_log(est[100][:3, :3]
                                   @ fr[100].T_wc[:3, :3].T)[2])
            for fr, est, _ in runs]
    # error of each keyframe-to-keyframe step along the optical axis
    steps, length = [], []
    for fr, est, kf in runs:
        e = []
        for a, b in zip(kf[:-1], kf[1:]):
            true = lie.se3_inv(fr[a].T_wc) @ fr[b].T_wc
            meas = lie.se3_inv(est[a]) @ est[b]
            e.append(lie.se3_log(lie.se3_inv(true) @ meas)[2])
            length.append(np.linalg.norm(true[:3, 3]))
        steps.append(np.array(e))
    allsteps = np.concatenate(steps)
    m, var = allsteps.mean(), allsteps.var()

    # n successive steps: the RMS of the sum of their errors, its mean and
    # its spread, and what independent errors of zero mean would give
    n = 20
    sums = np.concatenate([np.convolve(e, np.ones(n), "valid")
                           for e in steps])

    def corr(lag):
        return np.mean(np.concatenate([(e[:-lag] - m) * (e[lag:] - m)
                                       for e in steps])) / var

    def rmse(fr, est):
        return np.sqrt(np.mean([np.sum((T[:3, 3] - f.T_wc[:3, 3]) ** 2)
                                for f, T in zip(fr, est)]))

    exact, plain = [], []
    for seed, (fr, est, _) in enumerate(runs[:exact_seeds], start=1):
        V = TrueDepthVO(sim.GardenSim().stereo, SIGMA, fr, world,
                        rng=np.random.default_rng(seed))
        exact.append(rmse(fr, V.run(fr, fr[0].T_wc)))
        plain.append(rmse(fr, est))
    return {"headmean": abs(np.mean(head)), "headstd": np.std(head, ddof=1),
            "short": -100 * m / np.mean(length),
            "kfstep": 100 * np.mean(length),
            "corrone": corr(1), "corrthree": corr(3),
            "sumreal": 100 * np.sqrt(np.mean(sums**2)),
            "sumindep": 100 * np.sqrt(n * var),
            "summean": 100 * abs(sums.mean()), "sumstd": 100 * sums.std(),
            "truedepth": 100 * np.sqrt(np.mean(np.square(exact))),
            "triangulated": 100 * np.sqrt(np.mean(np.square(plain)))}


def evaluation_numbers(frames, est) -> dict[str, float]:
    """One run scored without alignment, by the ATE and by the RPE, and the
    median length of the tracks in frames."""
    gt = [f.T_wc for f in frames]
    e, g = (np.array([T[:3, 3] for T in P]) for P in (est, gt))
    life = np.unique(np.concatenate([f.track_ids for f in frames]),
                     return_counts=True)[1]
    return {"noalign": 100 * np.sqrt(np.mean(np.sum((e - g) ** 2, axis=1))),
            "ate": 100 * np.sqrt(np.mean(metrics.ate(e, g) ** 2)),
            "rpeone": 100 * metrics.rpe(est, gt, 1.0)[0].mean() / 1.0,
            "rpetwenty": 100 * metrics.rpe(est, gt, 20.0)[0].mean() / 20.0,
            "tracklen": np.median(life)}


def fig_drift(outdir: Path, seeds: int, num: Numbers) -> None:
    poses = sim.boustrophedon()
    fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    errs = {"keyframes": [], "frame-to-frame": []}
    runs = []
    for seed in range(seeds):
        world, frames, out = run_vo(seed + 1, poses)
        est, V = out["keyframes"]
        runs.append((frames, est, V.stats.keyframes))
        gt = np.array([f.T_wc[:3, 3] for f in frames])
        for name, (est, _) in out.items():
            e = np.array([T[:3, 3] for T in est])
            errs[name].append(np.linalg.norm(e - gt, axis=1))
    if seeds == 5:  # the numbers quoted belong to the default seeds
        vals = drift_numbers(runs, world)
        vals |= evaluation_numbers(*runs[0][:2])        # seed 1
        print({k: round(float(v), 3) for k, v in vals.items()})
        for k, v in vals.items():
            num.put(k, v, "{:.0f}" if k in ("truedepth", "triangulated",
                                            "noalign", "ate", "tracklen",
                                            "sumreal", "sumindep", "summean",
                                            "sumstd", "kfstep")
                    else "{:.1f}")
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt, axis=0),
                                                         axis=1))])
    for (name, E), col in zip(errs.items(), ["tab:orange", "tab:blue"]):
        rms = np.sqrt(np.mean(np.array(E) ** 2, axis=0))
        ax[0].loglog(dist[1:], rms[1:], color=col, label=name)
    # reference power laws through the frame-to-frame curve at 2 m
    i2 = np.searchsorted(dist, 2.0)
    anchor = np.sqrt(np.mean(np.array(errs["frame-to-frame"]) ** 2,
                             axis=0))[i2]
    for p_, ls in [(0.5, ":"), (1.0, "-."), (1.5, "--")]:
        ax[0].loglog(dist[1:], anchor * (dist[1:] / 2.0) ** p_, "k" + ls,
                     lw=0.8, label=f"slope {p_:g}")
    ax[0].set_xlabel("distance driven [m]")
    ax[0].set_ylabel(f"RMS position error over {seeds} runs [m]")
    ax[0].set_ylim(1e-3, 1)
    ax[0].legend()
    # standing still with long-lived tracks
    still = [lie.make_T(np.eye(3), np.array([2.0, 3.0, 0.0]))] * 400
    for (name, every), col in zip([("keyframes", False),
                                   ("frame-to-frame", True)],
                                  ["tab:orange", "tab:blue"]):
        E = []
        for seed in range(seeds):
            world = sim.garden(np.random.default_rng(0))
            S = sim.GardenSim(survive=0.999)
            frames = S.run(world, still, sim.camera_mount(),
                           np.random.default_rng(10 + seed))
            V = vo.StereoVO(S.stereo, SIGMA, keyframe_every_frame=every,
                            rng=np.random.default_rng(seed))
            est = V.run(frames, frames[0].T_wc)
            E.append([np.linalg.norm(T[:3, 3] - frames[0].T_wc[:3, 3])
                      for T in est])
        t = np.arange(400) / 20.0
        rms = 100 * np.sqrt(np.mean(np.array(E) ** 2, axis=0))
        ax[1].plot(t, rms, color=col, label=name)
        if every and seeds == 5:
            num.put("still", rms[-1], "{:.0f}")         # cm after 20 s
    ax[1].set_xlabel("time standing still [s] (20 Hz)")
    ax[1].set_ylabel("RMS position error [cm]")
    ax[1].set_title("long-lived tracks (survival 0.999 per frame)")
    ax[1].legend()
    fig.tight_layout(pad=0.2, w_pad=1.5)
    fig.savefig(outdir / "ch07_drift.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--drift-only", action="store_true",
                    help="only regenerate ch07_drift.pdf")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    num = Numbers("07", args.outdir)
    if not args.drift_only:
        pnp_example(num)
        fig_pnp(args.outdir, args.trials, num)
        fig_vo(args.outdir, num)
    fig_drift(args.outdir, args.seeds, num)
    num.save()
    print("figures and numbers written to", args.outdir)


if __name__ == "__main__":
    main()
