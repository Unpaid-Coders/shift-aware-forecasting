"""Live demo: what a sudden change does to a forecast's "90% sure", and how the online correction fixes it.

Runs in a few seconds on a laptop CPU with only numpy and matplotlib. It uses the project's real
correction code (shift_aware_forecasting.conformal.methods: ACI, quantile tracker, conformal PID) on top
of a small stand-in forecaster, so it needs no GPU, no checkpoint and no 156 GB trace.

Stand-in forecaster (RevIN-like, deliberately a bit overconfident like our PatchTST):
  median  = the VM's daily profile (fitted on training days) shifted by the mean recent residual
  range   = median +/- 1.645 * 0.9 * std of the residuals over the last two days (576 readings)
so a jump in variability is only noticed as it slowly enters the two-day window, which is the same
reason the real transformer needs about two days to recover.

  python demo/live_demo.py                      # 200 VMs, a 3x variability jump
  python demo/live_demo.py --factor 1.5         # the milder change
  python demo/live_demo.py --n-vm 500 --seed 3 --show

Real mode: rerun the correction on the real PatchTST forecasts saved on Zaratan (a small file made by
scripts/extract_demo_data.py). It prints coverage of the next-step 90% range by hours since the planted
change, the same table as logs/shift_report_valsel.txt ("aligned 90% h=1"), and saves a figure.

  python demo/live_demo.py --real data/demo/demo_shift_x3.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shift_aware_forecasting.conformal.methods import MethodConfig, cqr_scores, online_offsets  # noqa: E402

SPD, T, WIN = 288, 8639, 576          # readings per day, readings per VM, two-day input window
TRAIN_DAYS, TEST_START, BURNIN_END = 18, 21, 22
LEVEL, ALPHA = 0.9, 0.1
Z90 = 1.645 * 0.9                      # 10% too narrow, like the transformer (85% instead of 90%)

# illustrative settings, NOT the ones tuned in the report
CONFIGS = [MethodConfig("aci", lr=0.01), MethodConfig("qt", lr=0.05), MethodConfig("pid", lr=0.05, ki=0.2)]
LABELS = {"base": "Forecaster alone", "aci_lr0.01": "ACI", "qt_lr0.05": "Quantile tracker",
          "pid_lr0.05_ki0.2": "Conformal PID"}


def make_series(n: int, rng) -> np.ndarray:
    t = np.arange(T)
    base, amp = rng.uniform(5, 40, (n, 1)), rng.uniform(2, 20, (n, 1))
    phase, noise = rng.uniform(0, 2 * np.pi, (n, 1)), rng.uniform(1, 5, (n, 1))
    return np.clip(base + amp * np.sin(2 * np.pi * t / SPD + phase) + noise * rng.standard_normal((n, T)), 0, 100)


def plant_change(y: np.ndarray, factor: float, rng) -> np.ndarray:
    """Deviations from the previous day's mean become `factor` times larger from a random step in days 24-27."""
    y, step = y.copy(), rng.integers(23 * SPD, 27 * SPD, len(y))
    for i, s in enumerate(step):
        mu = y[i, s - SPD:s].mean()
        y[i, s:] = np.clip(mu + factor * (y[i, s:] - mu), 0, 100)
    return y, step


def forecast_next_step(y: np.ndarray):
    """Quantile forecast of y[:, t] made from readings before t, for every t >= WIN."""
    n = len(y)
    profile = y[:, :TRAIN_DAYS * SPD].reshape(n, TRAIN_DAYS, SPD).mean(1)          # daily profile
    seasonal = np.tile(profile, (1, T // SPD + 1))[:, :T]
    resid = y - seasonal
    c1, c2 = np.cumsum(resid, 1), np.cumsum(resid ** 2, 1)
    lo, hi = np.full((n, T), np.nan), np.full((n, T), np.nan)
    t = np.arange(WIN, T)
    s1 = c1[:, t - 1] - c1[:, t - 1 - WIN]
    s2 = c2[:, t - 1] - c2[:, t - 1 - WIN]
    mean = s1 / WIN
    std = np.sqrt(np.maximum(s2 / WIN - mean ** 2, 1e-6))
    med = np.clip(seasonal[:, t] + mean, 0, 100)
    lo[:, t], hi[:, t] = np.clip(med - Z90 * std, 0, 100), np.clip(med + Z90 * std, 0, 100)
    return lo, hi


# settings selected in the report (logs/shift_report_valsel.txt)
REAL_CONFIGS = {
    "tuned on normal days": [MethodConfig("aci", lr=0.001), MethodConfig("qt", lr=0.005),
                             MethodConfig("pid", lr=0.01, ki=0.05)],
    "tuned on a planted change": [MethodConfig("aci", lr=0.005), MethodConfig("qt", lr=0.05),
                                  MethodConfig("pid", lr=0.05, ki=0.05)],
}
BINS = [(-24, 0), (0, 1), (1, 3), (3, 6), (6, 12), (12, 24), (24, 48), (48, 72)]   # hours since the change


def run_real(path: Path, out: Path, show: bool) -> None:
    t0 = time.time()
    d = np.load(path, allow_pickle=False)
    lo, hi, y, obs, ts, step = d["lo"], d["hi"], d["y"], d["obs"], d["ts"].astype(np.int64), d["shift_step"]
    V, Tn = y.shape
    h = int(d["horizon"]) - 1
    eval_start = (int(ts.min()) // SPD + 1) * SPD          # first test day is the warm-up, as in run.py
    tt = ts + h
    obs = obs & (tt >= eval_start)[None, :]
    print(f"1/3 loaded real PatchTST forecasts: {V} VMs x {Tn} steps, next-step 90% range")
    s = cqr_scores(lo, hi, y)
    configs = [c for cs in REAL_CONFIGS.values() for c in cs]
    print(f"2/3 running ACI, quantile tracker and conformal PID ({len(configs)} settings) on every VM ...")
    q = online_offsets(s, 1 - LEVEL, h + 1, configs, 288, lower=-(hi - lo) / 2)
    q = {"base": np.zeros_like(s), **q}
    print(f"3/3 done in {time.time() - t0:.0f}s\n")

    rel = tt[None, :] - step[:, None]
    names = {"base": "Forecaster alone"}
    for tag, cs in REAL_CONFIGS.items():
        for c in cs:
            names[c.name] = f"{LABELS_REAL[c.method]}, {tag}"
    print("Coverage of the 90% range by hours since the planted change (all VMs, next-step forecast)")
    print(f"{'method':<42}" + "".join(f"{f'[{a},{b})':>9}" for a, b in BINS))
    cov = {}
    for n, qq in q.items():
        c = s <= qq
        cov[n] = c
        row = []
        for a, b in BINS:
            m = obs & (rel >= a * 12) & (rel < b * 12)
            row.append(f"{c[m].mean():9.3f}")
        print(f"{names[n]:<42}" + "".join(row))
    print("\nCompare with logs/shift_report_valsel.txt, lines 'aligned 90% h=1'.")

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = {"base": ("#8a8a8a", "Forecaster alone"),
            "aci_lr0.001": ("#8DB4F0", "ACI, tuned on normal days"),
            "aci_lr0.005": ("#2f6fd0", "ACI, tuned on a planted change"),
            "pid_lr0.05_ki0.05": ("#d9622b", "Conformal PID, tuned on a planted change")}
    R = np.arange(-24 * 12, 72 * 12)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for n, (col, lab) in pick.items():
        acc, cnt = np.zeros(len(R)), np.zeros(len(R))
        for v in range(V):
            j = rel[v] - R[0]
            m = (j >= 0) & (j < len(R)) & obs[v]
            np.add.at(acc, j[m], cov[n][v][m]); np.add.at(cnt, j[m], 1)
        c = acc / np.maximum(cnt, 1)
        sm = np.convolve(c, np.ones(12) / 12, mode="valid")
        ax.plot(R[6:6 + len(sm)] / 12, sm, color=col, lw=2.2 if n != "aci_lr0.001" else 1.6, label=lab)
    ax.axhline(LEVEL, color="k", ls="--", lw=1)
    ax.axvline(0, color="#d9622b", ls=":", lw=1.2)
    ax.set(xlabel="hours since the change", ylabel="coverage of the 90% range (1 h mean)", ylim=(0.2, 1.0),
           title=f"Real PatchTST forecasts, all {V} Azure VMs, 3x variability change")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"demo_real_{path.stem}.png"
    fig.savefig(png, dpi=150)
    print(f"figure saved to {png}")
    if show:
        plt.show()


LABELS_REAL = {"aci": "ACI", "qt": "Quantile tracker", "pid": "Conformal PID"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-vm", type=int, default=200)
    ap.add_argument("--factor", type=float, default=3.0, help="variability multiplier after the change")
    ap.add_argument("--seed", type=int, default=612)
    ap.add_argument("--out", type=Path, default=Path("demo_output"))
    ap.add_argument("--show", action="store_true", help="open the figure window")
    ap.add_argument("--real", type=Path, default=None, help="demo file from scripts/extract_demo_data.py")
    args = ap.parse_args()
    if args.real:
        return run_real(args.real, args.out, args.show)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    print(f"1/4 simulating {args.n_vm} VMs x 30 days of CPU usage, 1 reading / 5 min")
    y_clean = make_series(args.n_vm, rng)
    y, step = plant_change(y_clean, args.factor, rng)
    print(f"2/4 planted a {args.factor:g}x jump in variability at a random time in days 24-27 of every VM")

    lo, hi = forecast_next_step(y)
    a = TEST_START * SPD - 0                                  # online methods start here (day 21 = burn-in)
    s = cqr_scores(lo[:, a:], hi[:, a:], y[:, a:])
    print("3/4 running the online correction (ACI, quantile tracker, conformal PID) on top of the forecaster")
    q = online_offsets(s, ALPHA, 1, CONFIGS, window=SPD, lower=-(hi[:, a:] - lo[:, a:]) / 2)
    q = {"base": np.zeros_like(s), **q}
    inside = {k: (s <= v) for k, v in q.items()}               # covered <=> score <= offset
    width = {k: (hi[:, a:] - lo[:, a:]) + 2 * v for k, v in q.items()}

    tt = np.arange(a, T)
    normal = (tt >= BURNIN_END * SPD)[None, :] & (tt[None, :] < (step - SPD)[:, None])
    day_after = (tt[None, :] >= step[:, None]) & (tt[None, :] < (step + SPD)[:, None])
    print(f"4/4 done in {time.time() - t0:.0f}s\n")

    print(f"90% range, {args.n_vm} VMs, {args.factor:g}x variability jump")
    print(f"{'method':<20}{'coverage, normal days':>24}{'coverage, day after':>22}{'avg width, normal':>20}")
    rows = {}
    for k in ["base", *[c.name for c in CONFIGS]]:
        rows[k] = (inside[k][normal].mean(), inside[k][day_after].mean(), width[k][normal].mean())
        print(f"{LABELS[k]:<20}{rows[k][0]:>24.1%}{rows[k][1]:>22.1%}{rows[k][2]:>20.2f}")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"base": "#8a8a8a", "aci_lr0.01": "#2f6fd0", "qt_lr0.05": "#2a9d6f", "pid_lr0.05_ki0.2": "#d9622b"}
    hrs = np.arange(-24 * 12, 72 * 12)                       # 5-min steps around the change: -1 to +3 days
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for k in q:
        idx = (step[:, None] - a + hrs[None, :])
        cov = np.take_along_axis(inside[k].astype(float), np.clip(idx, 0, inside[k].shape[1] - 1), 1).mean(0)
        smooth = np.convolve(cov, np.ones(12) / 12, mode="valid")          # 1-hour moving mean
        ax[0].plot(hrs[6:6 + len(smooth)] / 12, smooth, color=colors[k], lw=2 if k != "base" else 2.5, label=LABELS[k])
    ax[0].axhline(LEVEL, color="k", ls="--", lw=1)
    ax[0].axvline(0, color="#d9622b", ls=":", lw=1.2)
    ax[0].set(xlabel="hours since the change", ylabel="coverage of the 90% range (1 h mean)", ylim=(0.2, 1.0),
              title=f"All {args.n_vm} VMs lined up at the moment of a {args.factor:g}x variability jump")
    ax[0].legend(loc="lower right", fontsize=9, frameon=False)

    i = 0                                                    # first VM as the example
    sl = slice(int(step[i]) - SPD, int(step[i]) + int(1.5 * SPD))
    x = (np.arange(T)[sl] - step[i]) / 12
    k = "aci_lr0.01"
    ax[1].plot(x, y[i, sl], color="#444", lw=0.8, label="CPU usage")
    ax[1].fill_between(x, lo[i, sl], hi[i, sl], color="#8a8a8a", alpha=0.35, label="forecaster alone")
    qk = q[k][i, sl.start - a:sl.stop - a]
    ax[1].fill_between(x, np.clip(lo[i, sl] - qk, 0, 100), np.clip(hi[i, sl] + qk, 0, 100),
                       color="#2f6fd0", alpha=0.25, label="with ACI correction")
    ax[1].axvline(0, color="#d9622b", ls=":", lw=1.2)
    ax[1].set(xlabel="hours since the change", ylabel="CPU %", title="One VM: the range before and after")
    ax[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    png = args.out / f"demo_x{args.factor:g}.png"
    fig.savefig(png, dpi=150)
    print(f"\nfigure saved to {png}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
