"""Chapter 9 practical: pose graphs, loop closures and marginalisation.

Produces three figures and a file of numbers in course/figures:

  ch09_pgo.pdf     the keyframes of the Chapter 7 VO before and after
                   pose-graph optimisation with loop closures between rows
  ch09_robust.pdf  wrong loop closures: error after optimisation with
                   least squares and with a Cauchy kernel
  ch09_fej.pdf     marginalisation and the linearisation point: the
                   spectrum of the information matrix of a pose graph,
                   with the prior linearised consistently or not
  numbers-ch09.tex  numbers quoted in the course

Usage:
  python examples/ch09_posegraph.py [--outdir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vslam import lie, optim, posegraph as pg, robust, sim, vo  # noqa: E402
from numbers_file import Numbers  # noqa: E402

SIGMA = 0.5
# per-edge odometry noise. The empirical spread of the VO's keyframe-to-
# keyframe errors is about (0.6 cm, 0.06 deg), but those errors are
# correlated from edge to edge, and using them as independent noise makes
# the odometry overconfident (see the chapter); we inflate them by ~3-4.
SIG_T, SIG_R = 0.02, 0.004

# The figures are drawn at the printed width (16 cm text width), so that
# the font sizes below are the sizes on paper. main() applies them; the
# notebooks, which import this module, keep their own settings.
FIG_W = 6.3
RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
      "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
      "lines.linewidth": 1.2}


def keyframe_graph(seed: int = 1, ba_vo: bool = False):
    """Run a VO on the simulated garden and return its keyframe poses, the
    true ones, and the sets of structure landmarks each keyframe sees."""
    world = sim.garden(np.random.default_rng(0))
    S = sim.GardenSim()
    frames = S.run(world, sim.boustrophedon(), sim.camera_mount(),
                   np.random.default_rng(seed))
    if ba_vo:
        V = vo.StereoVOBA(S.stereo, SIGMA, rng=np.random.default_rng(seed))
        V.run(frames, frames[0].T_wc)
        kf = [k["frame"] for k in V.kfs]
        P = [k["T"] for k in V.kfs]
    else:
        V = vo.StereoVO(S.stereo, SIGMA, rng=np.random.default_rng(seed))
        est = V.run(frames, frames[0].T_wc)
        kf = V.stats.keyframes
        P = [est[k] for k in kf]
    G = [frames[k].T_wc for k in kf]
    sets = [set(frames[k].landmark[~world.grass[frames[k].landmark]]
                .tolist()) for k in kf]
    return world, P, G, sets


def rms(P, G) -> float:
    return float(np.sqrt(np.mean([np.sum((a[:3, 3] - b[:3, 3]) ** 2)
                                  for a, b in zip(P, G)])))


def optimise(P, edges, kernel=None):
    return optim.levenberg_marquardt(pg.PoseGraphProblem(edges, len(P)),
                                     P, kernel=kernel).x


def spread(P, G) -> tuple[float, float]:
    """Standard deviations (m, rad) of the errors between successive
    keyframes: root mean square over the three axes."""
    e = np.array([lie.se3_log(lie.se3_inv(lie.se3_inv(a) @ b)
                              @ lie.se3_inv(p) @ q)
                  for a, b, p, q in zip(G[:-1], G[1:], P[:-1], P[1:])])
    v = e.var(axis=0)
    return np.sqrt(v[:3].mean()), np.sqrt(v[3:].mean())


def count_loops(loops, G) -> tuple[int, int]:
    """Loops between two different straight rows, and loops with at least
    one keyframe in a turn."""
    y = np.array([T[1, 3] for T in G])
    row = np.round((y - 1.0) / 1.5).astype(int)
    row[np.abs(y - (1.0 + 1.5 * row)) > 0.02] = -1          # in a turn
    pairs = [(row[ed.i], row[ed.j]) for ed in loops]
    turns = sum(1 for a, b in pairs if min(a, b) < 0)
    rows = [(a, b) for a, b in pairs if min(a, b) >= 0 and a != b]
    assert all((a - b) % 2 == 0 for a, b in rows)   # same direction
    return len(rows), turns


def fig_pgo(outdir: Path, num: Numbers) -> None:
    world, P, G, sets = keyframe_graph()
    loops = pg.covisible_loops(sets, G, np.random.default_rng(0))
    edges = pg.odometry_edges(P, SIG_T, SIG_R) + loops
    Q = optimise(P, edges)
    # whitened residual norms of the loops before the optimisation
    res, _ = pg.PoseGraphProblem(loops, len(P)).linearize(P)
    start = np.linalg.norm(res.reshape(-1, 6), axis=1)
    for key, v in [("loopmin", start.min()), ("loopmed", np.median(start)),
                   ("loopmax", start.max())]:
        num.put(key, v, "{:.0f}")
    over = pg.odometry_edges(P, 0.006, 0.001) + loops   # overconfident
    st, sr = spread(P, G)
    for key, v, fmt in [
            ("nkf", len(P), "{}"), ("nloops", len(loops), "{}"),
            ("before", 100 * rms(P, G), "{:.1f}"),
            ("after", 100 * rms(Q, G), "{:.1f}"),
            ("spreadt", 100 * st, "{:.1f}"),
            ("spreadr", np.degrees(sr), "{:.2f}"),
            ("over", 100 * rms(optimise(P, over), G), "{:.1f}"),
            ("overcauchy", 100 * rms(optimise(P, over, robust.Cauchy(1.0)),
                                     G), "{:.0f}")]:
        num.put(key, v, fmt)
    rows, turns = count_loops(loops, G)
    num.put("looprows", rows)
    num.put("loopturns", turns)
    print("whitened loop residuals at the start: min, median, max",
          np.round([start.min(), np.median(start), start.max()], 2))
    fig, ax = plt.subplots(figsize=(FIG_W, 3.55))
    s = world.points
    ax.scatter(s[~world.grass, 0], s[~world.grass, 1], s=1, color="0.75")
    g = np.array([T[:3, 3] for T in G])
    p = np.array([T[:3, 3] for T in P])
    q = np.array([T[:3, 3] for T in Q])
    for ed in loops:
        ax.plot(g[[ed.i, ed.j], 0], g[[ed.i, ed.j], 1], color="tab:red",
                lw=0.6, alpha=0.6)
    ax.plot([], [], color="tab:red", lw=0.6, label=f"{len(loops)} loop "
            "closures\n(between true poses)")
    ax.plot(g[:, 0], g[:, 1], "k", lw=2, label="truth")
    ax.plot(p[:, 0], p[:, 1], ".-", color="tab:orange", ms=3, lw=0.8,
            label=f"VO keyframes:\nRMS {100 * rms(P, G):.1f} cm")
    ax.plot(q[:, 0], q[:, 1], ".-", color="tab:green", ms=3, lw=0.8,
            label=f"after optimisation:\nRMS {100 * rms(Q, G):.1f} cm")
    ax.set_aspect("equal")
    ax.set_xlim(-4, 16)
    ax.set_ylim(-4, 12.6)
    ax.set_xticks(range(-4, 17, 2))
    ax.set_anchor("W")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              borderaxespad=0.3, labelspacing=0.9)
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / "ch09_pgo.pdf")
    print(f"keyframe VO: {len(P)} keyframes, {len(loops)} loops, "
          f"RMS {100 * rms(P, G):.1f} -> {100 * rms(Q, G):.1f} cm")
    _, P2, G2, sets2 = keyframe_graph(ba_vo=True)
    loops2 = pg.covisible_loops(sets2, G2, np.random.default_rng(0))
    Q2 = optimise(P2, pg.odometry_edges(P2, SIG_T / 2, SIG_R / 2) + loops2)
    print(f"VO + local BA: {len(P2)} keyframes, {len(loops2)} loops, "
          f"RMS {100 * rms(P2, G2):.1f} -> {100 * rms(Q2, G2):.1f} cm")
    for key, v, fmt in [("bankf", len(P2), "{}"),
                        ("banloops", len(loops2), "{}"),
                        ("babefore", 100 * rms(P2, G2), "{:.1f}"),
                        ("baafter", 100 * rms(Q2, G2), "{:.1f}")]:
        num.put(key, v, fmt)


def fig_robust(outdir: Path, num: Numbers, trials: int = 10) -> None:
    world, P, G, sets = keyframe_graph()
    loops = pg.covisible_loops(sets, G, np.random.default_rng(0))
    odo = pg.odometry_edges(P, SIG_T, SIG_R)
    n_false = [0, 1, 2, 5, 10, 20]
    res = {"least squares": [], "Cauchy, $k=1$": []}
    rng = np.random.default_rng(5)
    for nf in n_false:
        vals = {k: [] for k in res}
        for _ in range(trials):
            false = []
            for _ in range(nf):   # perceptual aliasing: "same place"
                i, j = sorted(rng.choice(len(P), 2, replace=False))
                Z = lie.se3_exp(np.concatenate([rng.normal(0, 0.3, 3),
                                                rng.normal(0, 0.05, 3)]))
                false.append(pg.Edge(i, j, Z, loops[0].info, loop=True))
            edges = odo + loops + false
            for name, k in [("least squares", None),
                            ("Cauchy, $k=1$", robust.Cauchy(1.0))]:
                vals[name].append(rms(optimise(P, edges, k), G))
        for k in res:
            res[k].append(np.median(vals[k]))
    ls, cauchy = res["least squares"], res["Cauchy, $k=1$"]
    print("medians [cm]: least squares", np.round(100 * np.array(ls), 1),
          "Cauchy", np.round(100 * np.array(cauchy), 1))
    num.put("lsone", ls[1], "{:.1f}")                       # m
    num.put("cauchyzero", 100 * cauchy[0], "{:.1f}")        # cm
    num.put("cauchytwenty", 100 * cauchy[-1], "{:.1f}")
    fig, ax = plt.subplots(figsize=(FIG_W, 2.7))
    for (name, v), col in zip(res.items(), ["tab:orange", "tab:green"]):
        ax.semilogy(n_false, 100 * np.array(v), "o-", color=col, label=name)
    ax.set_xticks(n_false)
    ax.axhline(100 * rms(P, G), color="0.5", ls=":", lw=0.8)
    ax.text(4, 100 * rms(P, G) * 1.15, "VO without loops", color="0.4")
    ax.set_xlabel(f"wrong loop closures added (to {len(loops)} correct "
                  "ones)")
    ax.set_ylabel("median RMS error [cm]")
    ax.legend(loc="center right")
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / "ch09_robust.pdf")


def fej_spectra():
    """Smallest eigenvalues of a pose-graph information matrix (no fixed
    node) built (a) at one estimate, (b) with node 0 marginalised at the
    same estimate, (c) with node 0 marginalised at a slightly different
    estimate (as happens when the prior is kept while the remaining nodes
    move on)."""
    rng = np.random.default_rng(3)
    truth = [lie.se3_exp(np.concatenate([[0.5 * k, 0.2 * np.sin(k), 0.0],
                                         [0.0, 0.0, 0.1 * k]]))
             for k in range(8)]
    edges = pg.odometry_edges(truth, 0.01, 0.002)
    edges.append(pg.Edge(0, 7, lie.se3_inv(truth[0]) @ truth[7],
                         pg.information(0.01, 0.002), loop=True))
    est_a = [T @ lie.se3_exp(rng.normal(0, 0.05, 6)) for T in truth]
    est_b = [T @ lie.se3_exp(rng.normal(0, 0.05, 6)) for T in est_a]

    def H_of(poses, which):
        sub = [e for e in edges if which(e)]
        pb = pg.PoseGraphProblem(sub, len(poses), fixed=set())
        r, J = pb.linearize(poses)
        return J.T @ J, J.T @ r

    full, _ = H_of(est_b, lambda e: True)
    # factors touching node 0, marginalised at estimate a or b
    out = {}
    for name, lin in [("consistent", est_b), ("inconsistent", est_a)]:
        H0, b0 = H_of(lin, lambda e: 0 in (e.i, e.j))
        Hr, _ = H_of(est_b, lambda e: 0 not in (e.i, e.j))
        keep, drop = np.arange(6, 48), np.arange(6)
        Hp, _ = pg.marginalize(H0 + 1e-12 * np.eye(48), b0, keep, drop)
        out[name] = Hp + Hr[np.ix_(keep, keep)]
    return np.linalg.eigvalsh(full), {k: np.linalg.eigvalsh(v)
                                      for k, v in out.items()}


def fig_fej(outdir: Path) -> None:
    full, marg = fej_spectra()
    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    k = np.arange(1, 13)

    def shown(ev):
        """Relative eigenvalues for a log axis: the zero eigenvalues come
        out of the computation as +-1e-17 or so; the negative ones would
        not be drawn, so everything below the floor 1e-18 is drawn on it."""
        return np.maximum(ev[:12] / full[-1], 1e-18)

    ax.semilogy(k, shown(full), "o-", color="0.3", ms=7, mfc="none",
                label="full graph (8 nodes)")
    ax.semilogy(k, shown(marg["consistent"]), "s-", ms=4,
                color="tab:green", label="node 0 marginalised, same "
                "linearisation point")
    ax.semilogy(k, shown(marg["inconsistent"]), "^-", ms=4,
                color="tab:orange", label="node 0 marginalised at an older "
                "estimate")
    ax.axvline(6.5, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("eigenvalue index (smallest first)")
    ax.set_ylabel("eigenvalue / largest")
    ax.set_ylim(1e-19, 1)
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / "ch09_fej.pdf")
    for name, ev in [("full", full)] + list(marg.items()):
        print(f"{name:>12}: zero eigenvalues "
              f"{np.sum(ev < 1e-9 * full[-1])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    ap.add_argument("--skip-fej", action="store_true")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    if not args.skip_fej:
        fig_fej(args.outdir)
    num = Numbers("09", args.outdir)
    fig_pgo(args.outdir, num)
    num.save()
    fig_robust(args.outdir, num)
    num.save()
    print("figures and numbers written to", args.outdir)


if __name__ == "__main__":
    main()
