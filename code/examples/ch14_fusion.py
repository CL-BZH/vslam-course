"""Chapter 14 practical: wheels and RTK-GNSS with the VIO.

Same drive as Chapter 13 (sim.GardenMotion), with wheel encoders on a
differential drive and an RTK-GNSS antenna on a mast. Produces in
course/figures:

  ch14_wheels.pdf  dead reckoning from the wheels alone and with the
                   gyroscope; VIO with the camera blind in the first turn,
                   with and without the wheel factor
  ch14_gnss.pdf    the GNSS measurements (fix, float under the tree and
                   near the house, multipath outliers) and the errors of
                   VIO, VIO + GNSS (least squares, Cauchy, no lever arm)
  ch14_align.pdf   aligning a VIO started with a wrong heading to ENU:
                   heading error against the length of the alignment, and
                   the VIO after it, with and without the uncertainty of
                   the alignment in the prior
  numbers-ch14.tex the numbers quoted in the chapter

Usage:
  python examples/ch14_fusion.py [--outdir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vslam import fusion, lie, robust, vio  # noqa: E402
from ch13_vio import setup, errors, CAM_RATE, KF_EVERY  # noqa: E402
from numbers_file import Numbers  # noqa: E402

LEVER = np.array([-0.4, 0.0, 1.4])      # antenna: behind and above
ENC_RATE = 50.0
BLIND = (12.5, 16.5)
# Figures are drawn at the size at which they are printed (the text is
# 6.3 in wide), so that their lettering is read at its nominal size.
TEXTWIDTH = 6.3
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def body_speed_rate(m, t):
    """Forward speed of the body origin and yaw rate (what a differential
    drive's wheels see)."""
    R, _, v, _, w = m.state(t)
    return (R.T @ v)[0], (R @ w)[2]


def sensors(m, seed=7, slip=None):
    """Encoder speeds at 50 Hz and RTK fixes at the keyframe epochs."""
    rng = np.random.default_rng(seed)
    enc = fusion.Encoders() if slip is None else fusion.Encoders(slip=slip)
    te = np.arange(0, m.duration - 0.05, 1 / ENC_RATE)
    vw = np.array([body_speed_rate(m, t) for t in te])
    vl, vr = enc.measure(vw[:, 0], vw[:, 1], rng)
    rx = fusion.RTKReceiver()
    tg = np.arange(0, m.duration - 0.05, 1 / rx.rate)
    ant = np.array([m.p(t) + m.R(t) @ LEVER for t in tg])
    z, sig, status = rx.measure(ant, rng)
    return dict(te=te, vw=vw, vl=vl, vr=vr, enc=enc, tg=tg, z=z, sig=sig,
                status=status, ant=ant, rx=rx)


def add_alignment_covariance(V, src, dst, sigma, sigma_z):
    """After V.transform with the alignment of the n points src to the
    fixes dst: add the covariance of that alignment (sigma, sigma_z: errors
    of a fix) to the prior of the window, P -> P + U S U^T, its mean kept.
    The columns of U are the translations and the yaw about the centroid c
    of the fixes. In information form (Proposition 14.16),
    H -> H - H U (S^-1 + U^T H U)^-1 U^T H, and the same factor for g."""
    n, c = len(src), dst.mean(axis=0)
    a = (src - src.mean(axis=0))[:, :2]
    Sinv = np.diag([n / sigma ** 2] * 2 + [n / sigma_z ** 2]
                   + [np.sum(a ** 2) / sigma ** 2])
    pr, ez = V.prior, np.array([0.0, 0.0, 1.0])
    U = np.zeros((len(pr.H), 4))
    for k, s in enumerate(pr.x_lin):
        o = vio.NX * k
        U[o:o + 3, 3] = s.R.T @ ez
        U[o + 3:o + 6, 3] = np.cross(ez, s.v)
        U[o + 6:o + 9, :3] = s.R.T
        U[o + 6:o + 9, 3] = s.R.T @ np.cross(ez, s.p - c)
    HU = pr.H @ U
    M = np.eye(len(pr.H)) - HU @ np.linalg.solve(Sinv + U.T @ HU, U.T)
    H = M @ pr.H
    V.prior = vio.Prior(pr.ids, 0.5 * (H + H.T), M @ pr.g, pr.x_lin)


def run(m, P, data, S, Tbc, ts, frames, sens, wheels=False, gnss=None,
        lever=LEVER, blind=None, yaw_err=0.0, p_err=(0.0, 0.0, 0.0),
        align_at=None, align_cov=False):
    """VIO of Chapter 13 with optional wheel and GNSS factors. gnss: None,
    "ls" (least squares) or "cauchy". With yaw_err/p_err the VIO starts in
    a wrong frame; with align_at it is aligned to ENU at that time by the
    4-DoF alignment of its antenna positions to the GNSS fixes, after
    which the GNSS factors are used; align_cov adds the covariance of the
    alignment to the prior."""
    k0 = int(round(m.still * CAM_RATE))
    n0 = int(round(m.still / P.dt))
    R0, bg = vio.static_init(data.gyro[:n0], data.accel[:n0])
    yaw = np.arctan2(m.R(m.still)[1, 0], m.R(m.still)[0, 0]) + yaw_err
    R0 = lie.so3_exp(np.array([0.0, 0.0, yaw])) @ R0
    s0 = vio.KFState(R0, np.zeros(3), m.p(m.still) + np.asarray(p_err),
                     bg, np.zeros(3))
    V = vio.SlidingWindowVIO(S.stereo, Tbc, P)
    sig = np.r_[[1e-2] * 2, [1e-6], [1e-3] * 3, [1e-6] * 3, [1e-3] * 3,
                [0.1] * 3]
    kern = robust.Cauchy(2.0) if gnss == "cauchy" else None
    aligned = align_at is None
    pairs = []

    def unary(t):
        out = []
        if wheels:
            i = int(round(t * ENC_RATE))
            v, _ = fusion.diff_drive(sens["vl"][i], sens["vr"][i],
                                     sens["enc"].track)
            out.append(fusion.WheelFactor(v, kernel=robust.Huber(2.0)))
        if gnss and aligned:
            j = int(round(t * sens["rx"].rate))
            out.append(fusion.GnssFactor(sens["z"][j], sens["sig"][j], lever,
                                         kernel=kern))
        return out

    V.initialise(ts[k0], s0, sig, frames[k0].track_ids, frames[k0].z,
                 unary(ts[k0]))
    out = [(ts[k0], s0.copy())]
    last = n0
    for k in range(k0 + KF_EVERY, len(frames), KF_EVERY):
        t = ts[k]
        n = int(round(t / P.dt))
        f = frames[k]
        ids, z = f.track_ids, f.z
        if blind and blind[0] <= t < blind[1]:
            ids, z = ids[:0], z[:0]
        s = V.add_keyframe(t, data.gyro[last:n], data.accel[last:n], ids, z,
                           unary(t))
        last = n
        if not aligned:
            j = int(round(t * sens["rx"].rate))
            if sens["status"][j] == 0:
                pairs.append((s.p + s.R @ lever, sens["z"][j]))
            if t >= align_at:
                src, dst = map(np.array, zip(*pairs))
                a, tr = fusion.align_4dof(src, dst)
                V.transform(lie.so3_exp(np.array([0.0, 0.0, a])), tr)
                if align_cov:
                    sf = sens["rx"].sigma_fix
                    add_alignment_covariance(V, src, dst, sf, 2 * sf)
                aligned = True
                V.align = (t, a, tr, src)
        out.append((t, V.kfs[-1].copy()))
    return V, out


def rms(e):
    return 100 * np.sqrt(np.mean(np.asarray(e) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    out = ap.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    num = Numbers("14", out)            # the numbers quoted in the course

    m, P, data, S, Tbc, ts, frames = setup()
    sens = sensors(m)
    tt = np.linspace(0, m.duration - 0.05, 3000)
    gt = np.array([m.p(t) for t in tt])

    # ---------------------------------------------------- wheels alone
    te, vw = sens["te"], sens["vw"]
    v_e, w_e = fusion.diff_drive(sens["vl"], sens["vr"], sens["enc"].track)
    psi0 = np.arctan2(m.R(0)[1, 0], m.R(0)[0, 0])
    x0 = (m.p(0)[0], m.p(0)[1], psi0)
    dt = 1 / ENC_RATE
    odo, _ = fusion.dead_reckon_2d(v_e, w_e, dt, x0)
    # heading from the gyroscope (bias known from the still phase)
    n0 = int(round(m.still / P.dt))
    bgz = data.gyro[:n0, 2].mean()
    gz = np.array([(m.R(t) @ data.gyro[int(round(t / P.dt))])[2] - bgz
                   for t in te])
    odo_g, _ = fusion.dead_reckon_2d(v_e, gz, dt, x0)
    e_odo = np.linalg.norm(odo[:-1, :2] - np.array([m.p(t)[:2] for t in te]),
                           axis=1)
    e_odg = np.linalg.norm(odo_g[:-1, :2] - np.array([m.p(t)[:2]
                                                      for t in te]), axis=1)
    psi_t = np.unwrap([np.arctan2(m.R(t)[1, 0], m.R(t)[0, 0]) for t in te])
    print(f"wheels alone: final error {e_odo[-1]:.2f} m, heading error "
          f"{np.degrees(odo[-2, 2] - psi_t[-1]):.1f} deg; wheels + gyro: "
          f"final {e_odg[-1]:.2f} m, heading "
          f"{np.degrees(odo_g[-2, 2] - psi_t[-1]):.1f} deg")
    num.put("odo", e_odo[-1], "{:.1f}")
    num.put("odoyaw", abs(np.degrees(odo[-2, 2] - psi_t[-1])), "{:.0f}")
    num.put("odogyro", e_odg[-1], "{:.2f}")
    num.put("odogyroyaw", abs(np.degrees(odo_g[-2, 2] - psi_t[-1])),
            "{:.1f}")

    # ---------------------------------------------------- VIO blind turn
    runs = {}
    for name, kw in [("VIO", {}),
                     ("VIO, blind", dict(blind=BLIND)),
                     ("VIO + wheels, blind", dict(blind=BLIND, wheels=True)),
                     ("VIO + wheels", dict(wheels=True))]:
        V, est = run(m, P, data, S, Tbc, ts, frames, sens, **kw)
        e, tilt, yaw = errors(m, [(t, s.R, s.p) for t, s in est])
        runs[name] = (np.array([t for t, _ in est]), e, yaw)
        kb = (runs[name][0] >= BLIND[0]) & (runs[name][0] < BLIND[1] + 0.3)
        print(f"{name:22s} RMS {rms(e):5.1f} cm, final {100 * e[-1]:5.1f}, "
              f"max {100 * e.max():5.1f}, max in blackout window "
              f"{100 * e[kb].max():5.1f} cm")
    t, e, _ = runs["VIO + wheels, blind"]
    num.put("blindwheels", 100 * e[(t >= BLIND[0])
                                   & (t < BLIND[1] + 0.3)].max(), "{:.0f}")
    after = 100 * e[t > BLIND[1] + 1]
    print(f"VIO + wheels, blind: {after.min():.1f} to {after.max():.1f} cm "
          "from one second after the blackout to the end")
    num.put("blindleftmin", after.min(), "{:.0f}")
    num.put("blindleftmax", after.max(), "{:.0f}")
    num.put("wheelsrms", rms(runs["VIO + wheels"][1]), "{:.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.6),
                           layout="constrained",
                           gridspec_kw={"width_ratios": [1.1, 1]})
    ax[0].plot(gt[:, 0], gt[:, 1], "k", lw=2, label="truth")
    ax[0].plot(odo[:, 0], odo[:, 1], color="tab:orange", lw=1,
               label=f"wheels alone: {e_odo[-1]:.1f} m at the end")
    ax[0].plot(odo_g[:, 0], odo_g[:, 1], color="tab:green", lw=1,
               label=f"wheel speed + gyroscope: {e_odg[-1]:.1f} m")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    fig.legend(*ax[0].get_legend_handles_labels(),
               loc="outside lower left", ncol=1)
    for name, c in [("VIO", "tab:blue"), ("VIO, blind", "tab:red"),
                    ("VIO + wheels, blind", "tab:green")]:
        t, e, _ = runs[name]
        ax[1].semilogy(t, 100 * e, color=c, label=name, lw=1)
    ax[1].axvspan(*BLIND, color="0.9", label="camera blind")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("position error [cm]")
    fig.legend(*ax[1].get_legend_handles_labels(),
               loc="outside lower right", ncol=2)
    fig.savefig(out / "ch14_wheels.pdf")

    # ---------------------------------------------------- GNSS
    z, st, tg = sens["z"], sens["status"], sens["tg"]
    e_g = np.linalg.norm(z - sens["ant"], axis=1)
    print(f"GNSS: {np.mean(st == 0) * 100:.0f} % fix, "
          f"{np.mean(st == 1) * 100:.0f} % float, {np.sum(st == 2)} outliers;"
          f" error fix {100 * np.median(e_g[st == 0]):.1f} cm (median), "
          f"float {100 * np.median(e_g[st == 1]):.0f} cm, outliers "
          f"{np.median(e_g[st == 2]):.1f} m")
    num.put("epochs", len(st))
    num.put("fix", 100 * np.mean(st == 0), "{:.0f}")
    num.put("float", 100 * np.mean(st == 1), "{:.0f}")
    num.put("out", np.sum(st == 2))
    num.put("outmed", np.median(e_g[st == 2]), "{:.1f}")
    # RMS error of a horizontal coordinate of the float solutions
    f_h = (z - sens["ant"])[st == 1][:, :2]
    num.put("floatrms", 100 * np.sqrt(np.mean(f_h ** 2)), "{:.0f}")
    print(f"float: RMS of a horizontal coordinate "
          f"{100 * np.sqrt(np.mean(f_h ** 2)):.1f} cm, reported 10 cm")
    key = {"VIO + GNSS, least squares": "ls", "VIO + GNSS, Cauchy": "cauchy",
           "VIO + GNSS, Cauchy, no lever arm": "nolever",
           "VIO + wheels + GNSS, Cauchy": "all"}
    for name, kw in [("VIO + GNSS, least squares", dict(gnss="ls")),
                     ("VIO + GNSS, Cauchy", dict(gnss="cauchy")),
                     ("VIO + GNSS, Cauchy, no lever arm",
                      dict(gnss="cauchy", lever=np.zeros(3))),
                     ("VIO + GNSS, least squares, no lever arm",
                      dict(gnss="ls", lever=np.zeros(3))),
                     ("VIO + wheels + GNSS, Cauchy",
                      dict(gnss="cauchy", wheels=True))]:
        V, est = run(m, P, data, S, Tbc, ts, frames, sens, **kw)
        e, tilt, yaw = errors(m, [(t, s.R, s.p) for t, s in est])
        runs[name] = (np.array([t for t, _ in est]), e, yaw)
        print(f"{name:34s} RMS {rms(e):5.1f} cm, final {100 * e[-1]:5.1f}, "
              f"max {100 * e.max():5.1f}; |yaw| final "
              f"{abs(yaw[-1]):.3f} deg")
        if name in key:
            fmt = "{:.0f}" if "lever" in kw else "{:.1f}"
            num.put(key[name] + "rms", rms(e), "{:.1f}")
            num.put(key[name] + "max", 100 * e.max(), fmt)
        if "lever" in kw:
            d = 100 * np.array([s.p - m.p(t) for t, s in est])
            h = np.linalg.norm(d[:, :2], axis=1)
            print(f"    horizontal RMS {np.sqrt(np.mean(h ** 2)):.1f}, max "
                  f"{h.max():.1f} cm; height RMS "
                  f"{np.sqrt(np.mean(d[:, 2] ** 2)):.1f}, max "
                  f"{abs(d[:, 2]).max():.1f} cm; largest error at "
                  f"{est[int(np.argmax(e))][0]:.2f} s")
            if kw["gnss"] == "cauchy":
                num.put("noleverhor", np.sqrt(np.mean(h ** 2)), "{:.1f}")
                num.put("noleverheight", abs(d[:, 2]).max(), "{:.0f}")
                num.put("nolevertime", est[int(np.argmax(e))][0], "{:.2f}")
            else:
                num.put("noleverlshor", np.sqrt(np.mean(h ** 2)), "{:.0f}")
                num.put("noleverlsheight",
                        np.sqrt(np.mean(d[:, 2] ** 2)) / 100, "{:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.6),
                           layout="constrained",
                           gridspec_kw={"width_ratios": [1.1, 1]})
    ax[0].plot(gt[:, 0], gt[:, 1], color="0.7", lw=1)
    for s_, c, lab in [(0, "tab:green", "RTK fix"),
                       (1, "tab:orange", "float"),
                       (2, "tab:red", "multipath outlier")]:
        sel = st == s_
        ax[0].plot(z[sel, 0], z[sel, 1], ".", ms=3, color=c,
                   label=f"{lab} ({sel.sum()})")
    th = np.linspace(0, 2 * np.pi, 100)
    for cx, cy in sens["rx"].canopy:
        r = sens["rx"].canopy_r
        ax[0].plot(cx + r * np.cos(th), cy + r * np.sin(th), "k:", lw=0.8)
    # near the house: y > house_y and x < 4
    xl, yl = ax[0].get_xlim(), ax[0].get_ylim()
    ax[0].plot([xl[0], 4, 4], [sens["rx"].house_y] * 2 + [yl[1]], "k:",
               lw=0.8)
    ax[0].set(xlim=xl, ylim=yl)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    fig.legend(*ax[0].get_legend_handles_labels(),
               loc="outside lower left", ncol=1, markerscale=2)
    for name, c in [("VIO", "tab:blue"),
                    ("VIO + GNSS, least squares", "tab:red"),
                    ("VIO + GNSS, Cauchy", "tab:green"),
                    ("VIO + GNSS, Cauchy, no lever arm", "tab:purple")]:
        t, e, _ = runs[name]
        ax[1].semilogy(t, 100 * e, color=c, label=name, lw=1)
    deg = np.array([sens["rx"].degraded(p) for p in sens["ant"]])
    for a in np.nonzero(np.diff(deg.astype(int)) == 1)[0]:
        b = a + 1 + np.argmax(~deg[a + 1:])
        ax[1].axvspan(tg[a + 1], tg[b], color="0.92")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("position error [cm]")
    fig.legend(*ax[1].get_legend_handles_labels(),
               loc="outside lower right", ncol=1)
    fig.savefig(out / "ch14_gnss.pdf")

    # ---------------------------------------------------- alignment
    yaw_err, p_err = np.radians(30.0), (3.0, -2.0, 0.0)
    Va, est_a = run(m, P, data, S, Tbc, ts, frames, sens, gnss="cauchy",
                    yaw_err=yaw_err, p_err=p_err, align_at=8.0)
    ta = np.array([t for t, _ in est_a])
    ea, _, ya = errors(m, [(t, s.R, s.p) for t, s in est_a])
    t_al, a, tr, src = Va.align
    npairs = len(src)
    print(f"aligned at {t_al:.2f} s on {npairs} fixes: yaw correction "
          f"{np.degrees(a):.2f} deg (true {-30:.0f}); after: final error "
          f"{100 * ea[-1]:.1f} cm, RMS after 10 s "
          f"{rms(ea[ta > 10]):.1f} cm, |yaw| final {abs(ya[-1]):.3f} deg")
    _, est_u = run(m, P, data, S, Tbc, ts, frames, sens, gnss="cauchy",
                   yaw_err=yaw_err, p_err=p_err, align_at=8.0,
                   align_cov=True)
    eu, _, yu = errors(m, [(t, s.R, s.p) for t, s in est_u])
    e0, y0 = runs["VIO + GNSS, Cauchy"][1:]
    for name, e, y in [("aligned", ea, ya),
                       ("aligned, covariance added", eu, yu),
                       ("started in the right frame", e0, y0)]:
        at = [int(np.argmin(np.abs(ta - q))) for q in (8.25, 15, 20, 30)]
        print(f"  {name:27s} RMS after 10 s {rms(e[ta > 10]):.1f}, after "
              f"40 s {rms(e[ta > 40]):.1f}, max after 8 s "
              f"{100 * e[ta > 8].max():.1f} cm; yaw error at 8.25, 15, 20, "
              f"30 s {np.round(y[at], 2)} deg")
    # from when on the aligned VIO is as good as the one started in the
    # right frame: position error within 5 mm, heading error within 0.05 deg
    lag_p = [ta[np.abs(e - e0) > 5e-3][-1] + 1 / sens["rx"].rate - t_al
             for e in (ea, eu)]
    lag_y = [ta[np.abs(y - y0) > 0.05][-1] + 1 / sens["rx"].rate - t_al
             for y in (ya, yu)]
    print(f"  after the alignment, without and with its covariance: as good "
          f"as the VIO started in the right frame after {lag_p[0]:.2f} and "
          f"{lag_p[1]:.2f} s (position), {lag_y[0]:.2f} and {lag_y[1]:.2f} s "
          "(heading)")
    num.put("alfixes", npairs)
    # Proposition 14.14: standard deviation of the heading
    c = src[:, :2] - src[:, :2].mean(axis=0)
    num.put("alsigma", np.degrees(sens["rx"].sigma_fix
                                  / np.sqrt(np.sum(c ** 2))), "{:.2f}")
    num.put("alyaw", abs(np.degrees(a)), "{:.2f}")
    num.put("alyawerr", abs(np.degrees(a)) - 30, "{:.2f}")
    num.put("almax", 100 * ea[ta > 8].max(), "{:.0f}")
    num.put("alyawmax", np.abs(ya[ta > 8]).max(), "{:.1f}")
    num.put("alrms", rms(ea[ta > 10]), "{:.1f}")
    num.put("alcovrms", rms(eu[ta > 10]), "{:.1f}")
    num.put("alrefrms", rms(e0[ta > 10]), "{:.1f}")
    num.put("allag", lag_p[0], "{:.0f}")
    num.put("alcovlag", lag_y[1], "{:.0f}")
    # heading error of the alignment against its length, from a VIO run
    # in the wrong frame (no GNSS factors)
    Vw, est_w = run(m, P, data, S, Tbc, ts, frames, sens, yaw_err=yaw_err,
                    p_err=p_err)
    lengths, yerr, theory = [], [], []
    tw = np.array([t for t, _ in est_w])
    for T in [2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]:
        src, dst = [], []
        for t, s in est_w:
            j = int(round(t * sens["rx"].rate))
            if t <= T and sens["status"][j] == 0:
                src.append(s.p + s.R @ LEVER)
                dst.append(sens["z"][j])
        a, _ = fusion.align_4dof(np.array(src), np.array(dst))
        # the residual heading error of the aligned VIO
        k = np.argmin(np.abs(tw - T))
        Rk = lie.so3_exp(np.array([0, 0, a])) @ est_w[k][1].R
        dR = Rk @ m.R(tw[k]).T
        lengths.append(np.linalg.norm(m.p(T) - m.p(m.still)))
        yerr.append(abs(np.degrees(np.arctan2(dR[1, 0], dR[0, 0]))))
        # Proposition 14.15: fixes spread along a straight segment of length
        # L; the fixes taken at rest add no direction information
        n_mov = sum(1 for t, _ in est_w
                    if m.still < t <= T and
                    sens["status"][int(round(t * sens["rx"].rate))] == 0)
        theory.append(np.degrees(sens["rx"].sigma_fix * np.sqrt(12) /
                                 (lengths[-1] * np.sqrt(max(n_mov, 1)))))
        print(f"  alignment on {lengths[-1]:4.1f} m of driving: heading "
              f"error {yerr[-1]:.3f} deg, prediction {theory[-1]:.3f} deg "
              f"(ratio {yerr[-1] / theory[-1]:.2f})")
    ratio = np.array(yerr) / np.array(theory)
    sel = np.round(lengths, 1) >= 1.5
    num.put("ratiofrom", np.array(lengths)[sel][0], "{:.1f}")
    num.put("ratiomax", ratio[sel].max(), "{:.1f}")
    # after 9.5 m the measured error and the prediction agree
    k = list(np.round(lengths, 1)).index(9.5)
    num.put("figlen", lengths[k], "{:.1f}")
    num.put("figerr", yerr[k], "{:.3f}")
    num.put("figpred", theory[k], "{:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9),
                           layout="constrained")
    ax[0].loglog(lengths, yerr, "o-", ms=4, label="alignment of the VIO")
    ax[0].loglog(lengths, theory, "k--", lw=0.8,
                 label=r"prediction $\sigma\sqrt{12}/(L\sqrt{n})$")
    ax[0].legend(loc="upper right")
    ax[0].set_xlabel("distance driven before the alignment [m]")
    ax[0].set_ylabel("heading error after alignment [deg]")
    ax[1].semilogy(ta, 100 * ea, color="tab:green",
                   label="started 30° and 3.6 m off,\naligned at 8 s", lw=1)
    ax[1].semilogy(ta[ta > 8], 100 * eu[ta > 8], color="tab:orange", lw=1,
                   label="same, uncertainty of the\nalignment in the prior")
    t, e, _ = runs["VIO + GNSS, Cauchy"]
    ax[1].semilogy(t, 100 * e, color="0.5", lw=0.8,
                   label="started in the right frame")
    ax[1].axvline(t_al, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("position error [cm]")
    ax[1].legend(loc="upper right")
    fig.savefig(out / "ch14_align.pdf")
    num.save()
    print("figures written to", out)


if __name__ == "__main__":
    main()
