"""Chapter 3 practical: lens distortion, Zhang calibration, stereo depth.

Produces three figures and a file of numbers in course/figures:

  ch03_distortion.pdf  displacement field of a wide-angle lens and the
                       image of a straight-line grid
  ch03_zhang.pdf       accuracy of the linear step of Zhang's method versus
                       pixel noise and number of views, without and with
                       (unmodelled) lens distortion
  ch03_stereo.pdf      depth uncertainty of a rectified stereo pair versus
                       depth, closed form and Monte Carlo
  numbers-ch03.tex     the numbers quoted in the course

Usage:
  python examples/ch03_cameras.py [--outdir DIR] [--trials N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from numbers_file import Numbers  # noqa: E402
from vslam import calib, lie  # noqa: E402
from vslam.camera import PinholeCamera, StereoCamera  # noqa: E402

# Drawn at the width of the text (6.3 in), so that the fonts keep their size.
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8})

# A wide-angle camera similar to those on small robots (EuRoC-like).
WIDE = PinholeCamera(458.7, 457.3, 367.2, 248.4,
                     dist=[-0.283, 0.074, 1.8e-4, 1.8e-5, 0.0],
                     width=752, height=480)


def fig_distortion(outdir: Path, num: Numbers) -> None:
    cam = WIDE
    # (left, bottom, width, height): one panel at each margin of the text
    w, height = 0.42, 2.35
    h = w * 6.3 * cam.height / cam.width / height
    fig = plt.figure(figsize=(6.3, height))
    ax = [fig.add_axes((0.082, 0.175, w, h)),
          fig.add_axes((0.995 - w, 0.175, w, h))]
    # (a) displacement field: where does each ideal pixel end up?
    us, vs = np.meshgrid(np.linspace(20, cam.width - 20, 19),
                         np.linspace(20, cam.height - 20, 13))
    x = np.column_stack([(us.ravel() - cam.cx) / cam.fx,
                         (vs.ravel() - cam.cy) / cam.fy])
    ud = cam.pixel(cam.distort(x))
    d = ud - np.column_stack([us.ravel(), vs.ravel()])
    shift = np.linalg.norm(d, axis=1).reshape(us.shape)[::12, ::18]
    num.put("arrowmin", shift.min(), "{:.0f}")  # px, the four outer arrows
    num.put("arrowmax", shift.max(), "{:.0f}")
    corners = np.array([[u, v] for u in (0, cam.width)
                        for v in (0, cam.height)], dtype=float)
    x_c = (corners - [cam.cx, cam.cy]) / [cam.fx, cam.fy]
    shift = np.linalg.norm(cam.pixel(cam.distort(x_c)) - corners, axis=1)
    num.put("cornermin", shift.min(), "{:.0f}")  # px, corners of the image
    num.put("cornermax", shift.max(), "{:.0f}")
    ax[0].quiver(us.ravel(), vs.ravel(), d[:, 0], d[:, 1], angles="xy",
                 scale_units="xy", scale=1, color="tab:green", width=0.003)
    ax[0].set_title("displacement ideal $\\to$ distorted (true scale)")
    # (b) a grid of straight lines in the world, as the lens sees it
    for c in np.linspace(-1.0, 1.0, 13):
        t = np.linspace(-1.0, 1.0, 200)
        for line in (np.column_stack([np.full_like(t, c * 0.95), t * 0.7]),
                     np.column_stack([t * 0.95, np.full_like(t, c * 0.7)])):
            u = cam.pixel(cam.distort(line))
            ax[1].plot(u[:, 0], u[:, 1], color="0.25", lw=0.7)
    ax[1].set_title("straight lines through the lens")
    for a in ax:
        a.set_xlim(0, cam.width)
        a.set_ylim(cam.height, 0)
        a.set_aspect("equal")
        a.set_xlabel("$u$ [px]")
    ax[0].set_ylabel("$v$ [px]")
    fig.savefig(outdir / "ch03_distortion.pdf")


def zhang_error(cam: PinholeCamera, n_views: int, noise: float,
                trials: int, rng: np.random.Generator) -> float:
    """Median relative error of the focal length fx over `trials` runs."""
    errs = []
    for _ in range(trials):
        board, views = calib.synthetic_views(cam, n_views, rng, noise)
        Hs = [calib.homography_dlt(board[:, :2], u) for _, u in views]
        try:
            K = calib.zhang_intrinsics(Hs)
        except np.linalg.LinAlgError:  # B not positive definite
            errs.append(np.inf)
            continue
        errs.append(abs(K[0, 0] - cam.fx) / cam.fx)
    return float(np.median(errs))


def fig_zhang(outdir: Path, trials: int, num: Numbers) -> None:
    rng = np.random.default_rng(0)
    noises = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    views = [3, 5, 10, 20]
    ideal = PinholeCamera(WIDE.fx, WIDE.fy, WIDE.cx, WIDE.cy,
                          width=WIDE.width, height=WIDE.height)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for a, cam, title in [(ax[0], ideal, "no lens distortion"),
                          (ax[1], WIDE, "wide-angle lens, distortion "
                                        "ignored")]:
        for n, col in zip(views, plt.cm.Greens(np.linspace(0.45, 1, 4))):
            e = [zhang_error(cam, n, s, trials, rng) for s in noises]
            a.loglog(noises, 100 * np.array(e), "o-", ms=3.5, lw=1.2,
                     color=col, label=f"{n} views")
        # per cent, 20 views, smallest noise
        num.put("zhangideal" if cam is ideal else "zhangwide", 100 * e[0],
                "{:.2f}" if cam is ideal else "{:.1f}")
        a.set_title(title)
        a.set_xlabel("pixel noise $\\sigma$ [px]")
        a.grid(True, which="both", lw=0.3)
    ax[0].set_ylabel("median $|\\hat f_x - f_x| / f_x$ [%]")
    ax[0].legend()
    fig.tight_layout(pad=0.2, w_pad=1.5)
    fig.savefig(outdir / "ch03_zhang.pdf")


def linear_residuals(cam: PinholeCamera) -> float:
    """RMS norm of the reprojection residuals [px] left by the linear step
    (25 views, 0.1 px of noise: the experiment of the notebook)."""
    board, views = calib.synthetic_views(cam, 25, np.random.default_rng(1),
                                         0.1, distance=0.5, spread=0.1)
    Hs = [calib.homography_dlt(board[:, :2], u) for _, u in views]
    K = calib.zhang_intrinsics(Hs)
    pin = PinholeCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    res = []
    for (_, u), H in zip(views, Hs):
        T_cb = calib.zhang_extrinsics(K, H)
        res.append(u - pin.project(board @ T_cb[:3, :3].T + T_cb[:3, 3]))
    return float(np.sqrt(np.mean(np.sum(np.vstack(res) ** 2, axis=1))))


def dlt_normalisation(num: Numbers, trials: int = 500) -> None:
    """Condition and accuracy of the DLT, without and with normalisation.

    Two images of 640x480 pixels (f = 500 px) taken before and after a turn
    of 10 degrees to the right: they are related by the homography K R K^-1.
    """
    rng = np.random.default_rng(4)
    K = PinholeCamera(500.0, 500.0, 320.0, 240.0).K
    H = K @ lie.so3_exp(np.array([0.0, np.radians(-10), 0.0])) \
        @ np.linalg.inv(K)

    def transfer(G, p):
        h = np.column_stack([p, np.ones(len(p))]) @ G.T
        return h[:, :2] / h[:, 2:]

    def ratio(src, dst):  # sigma_1 / sigma_8 of the matrix A
        p = np.column_stack([src, np.ones(len(src))])
        z = np.zeros_like(p)
        A = np.vstack([np.hstack([z, -p, dst[:, 1:] * p]),
                       np.hstack([p, z, -dst[:, :1] * p])])
        s = np.linalg.svd(A, compute_uv=False)
        return s[0] / s[7]

    # 100 points spread over the first image and visible in the second one
    p = rng.uniform([0, 0], [640, 480], size=(1000, 2))
    q = transfer(H, p)
    seen = np.all((q >= 0) & (q <= [640, 480]), axis=1)
    p, q = p[seen][:100], q[seen][:100]
    raw = ratio(p, q)
    e = int(np.floor(np.log10(raw)))
    lead = f"{raw / 10**e:.0f}"
    num.put("condraw", ("" if lead == "1" else lead + r"\times")
            + f"10^{{{e}}}")
    num.put("condnorm", ratio(calib.normalise_points(p)[0],
                              calib.normalise_points(q)[0]), "{:.0f}")
    # 20 noisy points in a window of the first image: median RMS distance
    # between the images of the points of this window by the estimated
    # homography and by the true one
    for name, low in [("all", [0, 0]), ("corner", [440, 330])]:
        err = {False: [], True: []}
        for _ in range(trials):
            p = rng.uniform(low, [640, 480], size=(20, 2))
            t = rng.uniform(low, [640, 480], size=(200, 2))
            src = p + rng.normal(scale=0.5, size=p.shape)
            dst = transfer(H, p) + rng.normal(scale=0.5, size=p.shape)
            for normalise in err:
                G = calib.homography_dlt(src, dst, normalise)
                d = transfer(G, t) - transfer(H, t)
                err[normalise].append(np.sqrt(np.mean(np.sum(d**2, 1))))
        num.put(name + "raw", np.median(err[False]), "{:.1f}")  # px
        num.put(name + "norm", np.median(err[True]), "{:.1f}")


def fig_stereo(outdir: Path, num: Numbers) -> None:
    rng = np.random.default_rng(1)
    cam = PinholeCamera(700.0, 700.0, 640.0, 360.0, width=1280, height=720)
    sigma_d = 0.25
    Z = np.linspace(0.5, 15.0, 100)
    fig, ax = plt.subplots(figsize=(6.3, 2.35))
    for b, col in zip([0.06, 0.12, 0.30], ["tab:orange", "tab:green",
                                           "tab:blue"]):
        st = StereoCamera(cam, b)
        ax.plot(Z, st.depth_std(Z, sigma_d), color=col,
                label=f"baseline {100 * b:.0f} cm")
        # Monte Carlo: add disparity noise and triangulate
        Zs = np.array([1, 3, 6, 10, 15], dtype=float)
        mc = []
        for z in Zs:
            m, _ = st.project(np.array([0.0, 0.0, z]))
            noisy = m[None, :] + np.column_stack([
                np.zeros(4000), np.zeros(4000),
                rng.normal(scale=sigma_d, size=4000)])
            depths = np.array([st.triangulate(n)[2] for n in noisy])
            mc.append(depths.std())
        ax.plot(Zs, mc, "o", color=col, ms=4)
    ax.axvspan(0.5, 10, color="tab:green", alpha=0.06)
    ax.text(0.7, 0.9 * ax.get_ylim()[1], "depths of interest on a lawn",
            color="tab:green", fontsize=8)
    ax.set_xlabel("depth $Z$ [m]")
    ax.set_ylabel("$\\sigma_Z$ [m]")
    ax.set_title(f"$f$ = 700 px, disparity noise {sigma_d} px "
                 "(lines: first order, dots: Monte Carlo)")
    ax.legend(loc="center left")
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / "ch03_stereo.pdf")
    # skewness of the depth at 15 m (many draws: the figure needs fewer)
    noise = np.random.default_rng(2).normal(scale=sigma_d, size=10**6)
    for b, key in [(0.06, "skewsmall"), (0.30, "skewlarge")]:
        depth = 700.0 * b / (700.0 * b / 15.0 + noise)
        dev = depth - depth.mean()
        num.put(key, np.mean(dev**3) / np.mean(dev**2) ** 1.5, "{:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "course" / "figures")
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    num = Numbers("03", args.outdir)
    fig_distortion(args.outdir, num)
    dlt_normalisation(num)
    fig_zhang(args.outdir, args.trials, num)
    ideal = PinholeCamera(WIDE.fx, WIDE.fy, WIDE.cx, WIDE.cy,
                          width=WIDE.width, height=WIDE.height)
    num.put("reswide", linear_residuals(WIDE), "{:.1f}")  # px
    num.put("resideal", linear_residuals(ideal), "{:.2f}")
    fig_stereo(args.outdir, num)
    num.save()
    print("figures and numbers written to", args.outdir)


if __name__ == "__main__":
    main()
