"""Chapter 15 practical: the localisation stack, evaluated.

The garden drive of Chapters 13-14, with the camera, the IMU, the wheels
and the RTK receiver. Produces in course/figures:

  ch15_eval.pdf     position errors and NEES of the stereo VO, the VIO,
                    VIO + wheels and the full stack (VIO + wheels + gated
                    RTK-GNSS)
  ch15_failure.pdf  error against the reported 3-sigma: camera blind in
                    the first turn (VIO, VIO + wheels), and camera blind
                    under the tree's canopy (full stack, with the GNSS
                    gate's decisions)
  ch15_map.pdf      the mowing map fused with the stack's poses, and the
                    planner grid with a coverage path
  numbers-ch15.tex  the numbers quoted in the chapter; those of the
                    repeated drives come from --drives 6 only, and the
                    other options keep them

Usage:
  python examples/ch15_stack.py [--outdir DIR]
  python examples/ch15_stack.py --drives 6
      (no figure: repeats the evaluation on 6 drives that differ by all
      the random draws, about half an hour; drive 0 is that of the figures)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from vslam import evaluation, fusion, lie, maps, scene, stack, vio  # noqa
from ch13_vio import setup, stereo_vo, CAM_RATE, KF_EVERY  # noqa: E402
from ch14_fusion import sensors, LEVER, ENC_RATE  # noqa: E402
from ch11_maps import keyframe_clouds, scores, draw, SPEC, EXTENT  # noqa
from ch11_maps import CMAP  # noqa: E402
from numbers_file import Numbers  # noqa: E402

# Figures are drawn at the size at which they are printed (the text is
# 6.3 in wide), so that their lettering is read at its nominal size.
TEXTWIDTH = 6.3
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def run_stack(m, P, data, S, Tbc, ts, frames, sens, wheels=True, gnss=True,
              gate=0.999, blind=None, t_end=None, inflate=1.0):
    """The stack on the drive; the VIO starts in the true frame after a
    static initialisation (Chapter 13)."""
    k0 = int(round(m.still * CAM_RATE))
    n0 = int(round(m.still / P.dt))
    R0, bg = vio.static_init(data.gyro[:n0], data.accel[:n0])
    yaw = np.arctan2(m.R(m.still)[1, 0], m.R(m.still)[0, 0])
    R0 = lie.so3_exp(np.array([0.0, 0.0, yaw])) @ R0
    s0 = vio.KFState(R0, np.zeros(3), m.p(m.still), bg, np.zeros(3))
    st = stack.LocalisationStack(S.stereo, Tbc, P, LEVER, wheels=wheels,
                                 gnss=gnss, gate=gate, inflate=inflate)
    sig = np.r_[[1e-2] * 2, [1e-6], [1e-3] * 3, [1e-6] * 3, [1e-3] * 3,
                [0.1] * 3]

    def speed(t):
        i = int(round(t * ENC_RATE))
        return fusion.diff_drive(sens["vl"][i], sens["vr"][i],
                                 sens["enc"].track)[0]

    st.start(ts[k0], s0, sig, frames[k0].track_ids, frames[k0].z,
             speed(ts[k0]))
    last = n0
    tic = time.time()
    for k in range(k0 + KF_EVERY, len(frames), KF_EVERY):
        t = ts[k]
        if t_end and t > t_end:
            break
        n = int(round(t / P.dt))
        f = frames[k]
        ids, z = f.track_ids, f.z
        if blind and blind[0] <= t < blind[1]:
            ids, z = ids[:0], z[:0]
        j = int(round(t * sens["rx"].rate))
        st.step(t, data.gyro[last:n], data.accel[last:n], ids, z, speed(t),
                (sens["z"][j], sens["sig"][j]))
        last = n
    st.runtime = time.time() - tic
    return st


def summary(m, st):
    t = np.array([r.t for r in st.reports])
    e = np.array([r.state.p - m.p(r.t) for r in st.reports])
    C = np.array([r.cov_p for r in st.reports])
    sig_h = np.array([np.sqrt(np.linalg.eigvalsh(c[:2, :2]).max())
                      for c in C])
    return t, e, evaluation.nees(e, C), sig_h


def drives(n: int, out: Path) -> None:
    """ATE and ANEES of the systems on n drives: same path, other draws of
    the biases and of the noise of every sensor. The course quotes n = 6:
    only then are the numbers written."""
    systems = [("VIO", dict(wheels=False, gnss=False), {}),
               ("VIO + wheels", dict(wheels=True, gnss=False), {}),
               ("VIO + wheels, no slip", dict(wheels=True, gnss=False),
                dict(slip=0.0)),
               ("full stack", dict(wheels=True, gnss=True), {}),
               ("full stack, no gate",
                dict(wheels=True, gnss=True, gate=None), {})]
    res = {name: [] for name, _, _ in systems}
    for seed in range(n):
        m, P, data, S, Tbc, ts, frames = setup(seed)
        for name, kw, sk in systems:
            sens = sensors(m, seed=7 + 100 * seed, **sk)
            st = run_stack(m, P, data, S, Tbc, ts, frames, sens, **kw)
            _, e, ne, _ = summary(m, st)
            res[name].append((100 * np.sqrt(np.mean(np.sum(e ** 2, 1))),
                              ne.mean()))
            print(f"drive {seed}, {name}: RMS {res[name][-1][0]:.2f} cm, "
                  f"ANEES {res[name][-1][1]:.2f}", flush=True)
    num = Numbers("15", out)
    key = {"VIO": "drvio", "VIO + wheels": "drwheels",
           "VIO + wheels, no slip": "drnoslip", "full stack": "drfull"}
    for name, r in res.items():
        r = np.array(r)
        sd = r[:, 1].std(ddof=1) if n > 1 else np.nan
        # the mean of k independent chi2_3 has the variance 6 / k
        print(f"{name:22s} RMS {r[:, 0].min():.1f}-{r[:, 0].max():.1f} cm; "
              f"ANEES {r[:, 1].min():.1f}-{r[:, 1].max():.1f}, mean "
              f"{r[:, 1].mean():.1f}, standard deviation {sd:.1f}: a drive "
              f"is worth {6 / sd ** 2:.1f} independent samples")
        if name in key:
            k = key[name]
            num.put(k + "rmslo", r[:, 0].min(), "{:.1f}")
            num.put(k + "rmshi", r[:, 0].max(), "{:.1f}")
            num.put(k + "lo", r[:, 1].min(), "{:.1f}")
            num.put(k + "hi", r[:, 1].max(), "{:.1f}")
            num.put(k + "mean", r[:, 1].mean(), "{:.1f}")
            num.put(k + "sd", sd, "{:.1f}")
            num.put(k + "worth", 6 / sd ** 2, "{:.0f}")
    a = {name: np.array(r) for name, r in res.items()}
    print("ANEES with the wheels above that of the VIO on",
          np.sum(a["VIO + wheels"][:, 1] > a["VIO"][:, 1]), "of", n,
          "drives, without slip on",
          np.sum(a["VIO + wheels, no slip"][:, 1] > a["VIO"][:, 1]))
    gate = 10 * np.abs(a["full stack"] - a["full stack, no gate"])[:, 0]
    print(f"gate or no gate: the RMS changes by at most {gate.max():.2f} mm")
    num.put("drgate", gate.max(), "{:.2f}")
    if n == 6:
        num.save()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    ap.add_argument("--drives", type=int, default=0,
                    help="only repeat the evaluation on this many drives")
    args = ap.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    if args.drives:
        drives(args.drives, out)
        return
    num = Numbers("15", out)            # the numbers quoted in the course

    m, P, data, S, Tbc, ts, frames = setup()
    sens = sensors(m)
    q99 = chi2.ppf(0.99, 3)

    # ---------------------------------------------------- configurations
    vo_est = stereo_vo(m, S, Tbc, ts, frames)
    res = {}
    for name, kw in [("VIO", dict(wheels=False, gnss=False)),
                     ("VIO + wheels", dict(wheels=True, gnss=False)),
                     ("full stack", dict(wheels=True, gnss=True))]:
        st = run_stack(m, P, data, S, Tbc, ts, frames, sens, **kw)
        res[name] = (st, summary(m, st))
    print(f"{'':14s} {'ATE none':>9s} {'ATE 4dof':>9s} {'RPE 5 m':>8s} "
          f"{'ANEES':>6s} {'med.NEES':>8s} {'>99%':>5s} {'time':>5s}")
    # the stereo VO
    tvo = np.array([t for t, _, _ in vo_est])
    pvo = np.array([p for _, _, p in vo_est])
    gvo = np.array([m.p(t) for t in tvo])
    Tvo = [lie.make_T(R, p) for _, R, p in vo_est]
    Tg = [m.T(t) for t in tvo]
    rt, _ = evaluation.rpe_distance(Tvo, Tg, 5.0)
    rows = {"stereo VO": (100 * np.sqrt(np.mean(evaluation.ate(pvo, gvo) ** 2)),
                          100 * np.sqrt(np.mean(evaluation.ate(pvo, gvo,
                                                               "4dof") ** 2)),
                          100 * np.median(rt), np.nan, np.nan, np.nan,
                          np.nan)}
    for name, (st, (t, e, ne, _)) in res.items():
        est = np.array([r.state.p for r in st.reports])
        gt = np.array([m.p(r.t) for r in st.reports])
        Te = [lie.make_T(r.state.R, r.state.p) for r in st.reports]
        Tgt = [m.T(r.t) for r in st.reports]
        rt, _ = evaluation.rpe_distance(Te, Tgt, 5.0)
        rows[name] = (100 * np.sqrt(np.mean(evaluation.ate(est, gt) ** 2)),
                      100 * np.sqrt(np.mean(evaluation.ate(est, gt, "4dof")
                                            ** 2)),
                      100 * np.median(rt), ne.mean(), np.median(ne),
                      100 * np.mean(ne > q99), st.runtime)
    for name, r in rows.items():
        print(f"{name:14s} {r[0]:8.1f}c {r[1]:8.1f}c {r[2]:7.1f}c "
              f"{r[3]:6.2f} {r[4]:8.2f} {r[5]:4.0f}% {r[6]:5.0f}")
    for name, k in [("stereo VO", "vo"), ("VIO", "vio"),
                    ("VIO + wheels", "wheels"), ("full stack", "full")]:
        r = rows[name]
        num.put(k + "ate", r[0], "{:.1f}")
        num.put(k + "ateal", r[1], "{:.1f}")
        num.put(k + "rpe", r[2], "{:.1f}")
        if name != "stereo VO":
            num.put(k + "anees", r[3], "{:.2f}")
            num.put(k + "med", r[4], "{:.2f}")
            num.put(k + "over", r[5], "{:.0f}")
    num.put("better", rows["stereo VO"][0] / rows["VIO"][0], "{:.0f}")
    lo, hi = evaluation.anees_bounds(len(res["VIO"][1][2]), 3)
    num.put("nkf", len(res["VIO"][1][2]))
    num.put("aneeslo", lo, "{:.2f}")
    num.put("aneeshi", hi, "{:.2f}")
    ne = res["VIO"][1][2]
    print(f"NEES of the VIO between {ne.min():.2f} and {ne.max():.1f}")
    num.put("neeslo", ne.min(), "{:.1f}")
    num.put("neeshi", ne.max(), "{:.0f}")
    print(f"ANEES 95 % bounds (independent samples): [{lo:.2f}, {hi:.2f}]; "
          f"median of chi2(3): {chi2.ppf(0.5, 3):.2f}")
    st_full = res["full stack"][0]
    dec = [r.gnss for r in st_full.reports]
    print(f"GNSS decisions: {dec.count('accepted')} accepted, "
          f"{dec.count('rejected')} rejected")
    # what the receiver was doing at the rejected fixes
    st_at = [sens["status"][int(round(r.t * sens["rx"].rate))]
             for r in st_full.reports]
    rej = [s for s, d in zip(st_at, dec) if d == "rejected"]
    print(f"  rejected: {rej.count(0)} fixed, {rej.count(1)} float, "
          f"{rej.count(2)} multipath of {st_at.count(2)}; (t, status):",
          [(float(r.t), int(s)) for r, s in zip(st_full.reports, st_at)
           if r.gnss == "rejected"])
    num.put("reject", len(rej))
    num.put("rejectfloat", rej.count(1))
    num.put("rejectout", rej.count(2))
    # here all the outliers, no fixed solution, and the float ones follow
    # each other
    k = [i for i, d in enumerate(dec) if d == "rejected" and st_at[i] == 1]
    num.put("rejectfrom", st_full.reports[k[0]].t, "{:.2f}")
    num.put("rejectto", st_full.reports[k[-1]].t, "{:.2f}")
    # inflation that brings the median NEES of VIO + wheels to that of chi2
    for name in ("VIO", "VIO + wheels"):
        ne = res[name][1][2]
        print(f"{name}: inflation for a median NEES of chi2(3): "
              f"{np.median(ne) / chi2.ppf(0.5, 3):.2f}")
        num.put("inflate" + name.replace(" + ", "").lower(),
                np.median(ne) / chi2.ppf(0.5, 3), "{:.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9),
                           layout="constrained")
    ax[0].semilogy(tvo, 100 * np.linalg.norm(pvo - gvo, axis=1),
                   color="tab:orange", lw=0.8, label="stereo VO")
    for (name, (_, (t, e, ne, _))), c in zip(res.items(),
                                             ["tab:blue", "tab:purple",
                                              "tab:green"]):
        ax[0].semilogy(t, 100 * np.linalg.norm(e, axis=1), color=c, lw=0.8,
                       label=name)
        ax[1].semilogy(t, ne, ".", ms=2, color=c, label=name)
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("position error [cm]")
    ax[0].legend(fontsize=6, ncol=2, loc="lower right")
    a, b = chi2.ppf([0.025, 0.975], 3)
    ax[1].axhspan(a, b, color="0.9", label=r"95 % of $\chi^2_3$")
    ax[1].axhline(3, color="k", lw=0.6)
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("NEES of the position")
    ax[1].legend(fontsize=6, markerscale=4, loc="lower right", ncol=2)
    fig.savefig(out / "ch15_eval.pdf")

    # ---------------------------------------------------- failures
    fig = plt.figure(figsize=(TEXTWIDTH, 5.2), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
          fig.add_subplot(gs[1, :])]
    for a_, key, (name, kw, blind, t_end) in zip(
            ax, ("failvio", "failwheels", "failfull"), [
            ("VIO, blind in the first turn",
             dict(wheels=False, gnss=False), (12.5, 16.5), 20.0),
            ("VIO + wheels, blind in the first turn",
             dict(wheels=True, gnss=False), (12.5, 16.5), 20.0),
            ("full stack, camera blind under the tree",
             dict(wheels=True, gnss=True), (5.5, 9.5), 14.0)]):
        st = run_stack(m, P, data, S, Tbc, ts, frames, sens, blind=blind,
                       t_end=t_end, **kw)
        t, e, ne, sh = summary(m, st)
        eh = np.linalg.norm(e[:, :2], axis=1)
        a_.semilogy(t, 100 * eh, color="tab:blue", label="horizontal error")
        a_.semilogy(t, 300 * sh, color="tab:red", ls="--",
                    label=r"reported $3\sigma$ (largest axis)")
        a_.axvspan(*blind, color="0.9", label="camera blind")
        a_.axhline(15, color="k", lw=0.6, ls=":",
                   label="alarm: 3σ = 15 cm")
        if kw["gnss"]:
            for r in st.reports:
                if r.gnss == "rejected":
                    a_.plot(r.t, 300 * sh[np.argmin(np.abs(t - r.t))],
                            "kx", ms=6)
            a_.plot([], [], "kx", label="GNSS fix rejected by the gate")
        a_.set_title(name)
        a_.set_xlabel("time [s]")
        a_.set_ylabel("cm")
        kb = (t >= blind[0]) & (t <= blind[1] + 0.3)
        # the alarm is the health flag of the stack (3 sigma > 15 cm)
        healthy = np.array([r.healthy for r in st.reports])
        assert np.array_equal(healthy, 3 * sh < 0.15)
        alarm = t[~healthy]
        print(f"{name}: max error {100 * eh[kb].max():.1f} cm, reported "
              f"3 sigma {300 * sh[kb][np.argmax(eh[kb])]:.1f} cm there; "
              f"3 sigma at most {300 * sh.max():.0f} cm; "
              f"alarm (3 sigma > 15 cm) from "
              f"{alarm.min() if len(alarm) else 'never'}"
              + (f" to {alarm.max()}, error {100 * eh[~healthy][0]:.1f} cm"
                 f" at its start" if len(alarm) else ""))
        num.put(key + "err", 100 * eh[kb].max(), "{:.0f}")
        num.put(key + "sig", 300 * sh[kb][np.argmax(eh[kb])], "{:.0f}")
        num.put(key + "sigmax", 300 * sh.max(), "{:.0f}")
        if len(alarm):
            num.put(key + "alarm", alarm.min(), "{:.1f}")
            num.put(key + "alarmerr", 100 * eh[~healthy][0], "{:.0f}")
            # the images return at blind[1]: that keyframe only creates new
            # landmarks; the next one, and the one after it
            k = int(np.argmax(t >= blind[1] + 0.1))
            num.put(key + "backt", t[k], "{:.2f}")
            num.put(key + "backsig", 300 * sh[k], "{:.0f}")
            num.put(key + "backerr", 100 * eh[k], "{:.0f}")
            num.put(key + "nexterr", 100 * eh[k + 1], "{:.0f}")
        print("  after the blackout (t, error, reported 3 sigma [cm]):",
              ", ".join(f"({t[k]:.2f}, {100 * eh[k]:.1f}, "
                        f"{300 * sh[k]:.1f})"
                        for k in np.nonzero((t >= blind[1] - 0.3)
                                            & (t <= blind[1] + 1.0))[0]))
        for r in st.reports:
            if r.gnss == "rejected":
                print(f"  t = {r.t:5.2f} s: fix rejected, NIS {r.nis:.1f}")
                num.put(key + "rejectt", r.t, "{:.0f}")
                num.put(key + "nis", r.nis, "{:.0f}")
    h_, l_ = ax[2].get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside lower center", ncol=3)
    fig.savefig(out / "ch15_failure.pdf")

    # ---------------------------------------------------- the map
    garden = scene.Garden()
    truth = garden.truth_grid(EXTENT, SPEC.res)
    reps = st_full.reports
    T_true = [m.T(r.t) @ Tbc for r in reps]
    T_est = [lie.make_T(r.state.R, r.state.p) @ Tbc for r in reps]
    clouds, _ = keyframe_clouds(garden, S.stereo, T_true,
                                np.random.default_rng(11))
    cls = maps.fuse(SPEC, T_est, clouds).classes()
    sc = scores(cls, truth)
    print("map from the stack's poses:", sc)
    num.put("lawn", 100 * sc["lawn found"], "{:.0f}")
    mow = maps.coarsen(cls, 10)
    text = maps.to_lawn_text(mow, start=(3, 3))
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.0),
                           layout="constrained")
    draw(ax[0], cls, f"mowing map (stack poses):\nlawn found "
         f"{100 * sc['lawn found']:.0f} %, wrongly mowable "
         f"{sc['obstacle -> mowable'] + sc['not lawn -> mowable']}")
    x0, y0 = SPEC.x0, SPEC.y0
    Hc, Wc = mow.shape
    ax[1].imshow(np.where(mow, 0, 1), origin="lower", cmap=CMAP, vmin=0,
                 vmax=3, extent=(x0, x0 + Wc, y0, y0 + Hc), alpha=0.85)
    try:
        from lawnmower import Lawn, plan
        r = plan(Lawn.from_string(text), "stc")
        rows_, cols = np.array([c[0] for c in r.path]), \
            np.array([c[1] for c in r.path])
        ax[1].plot(x0 + cols - 0.5, y0 + (Hc - rows_) + 0.5, "-",
                   color="tab:blue", lw=1.2)
        md = r.metrics.as_dict()
        ax[1].set_title(f"planner grid (1 m cells) and STC path:\n"
                        f"{md['coverage_%']:.0f} % covered in {md['steps']} "
                        f"moves")
        print("STC:", r.metrics.as_dict())
        num.put("steps", md["steps"])
        num.put("revisits", md["revisits"])
    except ImportError:
        ax[1].set_title("planner grid (1 m cells)")
    ax[1].set_xlabel("x [m]")
    ax[1].set_ylabel("y [m]")
    fig.savefig(out / "ch15_map.pdf")
    print(f"{mow.sum()} mowable planner cells")
    num.put("cells", mow.sum())
    num.save()
    print("figures written to", out)


if __name__ == "__main__":
    main()
