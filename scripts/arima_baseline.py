"""ARIMA baseline on a random subset of VMs, evaluated on the same test windows and metrics as the
transformer (scripts run from the repo root with PYTHONPATH=src).

Per VM: remove the daily profile (mean of each 5-minute slot over the 18 training days), fit an
ARIMA(2,0,1) with a constant to the last 7 training days of the residual, then, keeping the fitted
parameters, filter the whole series and make a 12-step forecast from every test origin (every hour,
as in evaluate.py with eval_stride 12) using only data before the origin. Gaussian forecast errors
give the same seven quantiles as the transformer. Values are clipped to [0, 100] CPU %.

  python scripts/arima_baseline.py --vm-limit 200 --out outputs/baseline_arima
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from shift_aware_forecasting.data.windows import STEPS_PER_DAY, SplitSpec, load_npz
from shift_aware_forecasting.metrics import interval_metrics, point_metrics

Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
H, STRIDE, SEQ_LEN = 12, 12, 576


def forecast_vm(y: np.ndarray, train_end: int, origins: np.ndarray, order=(2, 0, 1), fit_days=7):
    slot = np.arange(len(y)) % STEPS_PER_DAY
    prof = np.array([y[:train_end][slot[:train_end] == s].mean() for s in range(STEPS_PER_DAY)])
    resid = y - prof[slot]
    fit = SARIMAX(resid[train_end - fit_days * STEPS_PER_DAY:train_end], order=order, trend="c").fit(disp=False)
    full = fit.apply(resid)                                   # same parameters, filter the whole series
    z = norm.ppf(Q)
    out = np.empty((len(origins), H, len(Q)), np.float32)
    for k, t in enumerate(origins):
        p = full.get_prediction(start=t, end=t + H - 1, dynamic=0)   # uses data before t only
        mu = p.predicted_mean + prof[slot[t:t + H]]
        se = np.sqrt(p.var_pred_mean)
        out[k] = np.clip(mu[:, None] + se[:, None] * z[None, :], 0, 100)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/azure2019_cpu_2000vm.npz")
    ap.add_argument("--vm-limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=612)
    ap.add_argument("--out", type=Path, default=Path("outputs/baseline_arima"))
    args = ap.parse_args()
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.simplefilter("ignore", UserWarning)

    data = load_npz(args.data, ("avg_cpu",), args.vm_limit, args.seed)   # same subset rule as the configs
    x = data["x"][..., 0] * 100                                            # CPU %
    V, T = x.shape
    b = SplitSpec(18, 3).bounds(T)
    origins = np.arange(max(b["test"][0], SEQ_LEN), T - H + 1, STRIDE)   # as WindowDataset(test, stride 12)
    preds, t0 = [], time.time()
    for v in range(V):
        preds.append(forecast_vm(x[v].astype(np.float64), b["train"][1], origins))
        if (v + 1) % 10 == 0:
            print(f"{v + 1}/{V} VMs, {time.time() - t0:.0f}s", flush=True)
    pred = np.concatenate(preds)                                          # [V*N, H, Q], VM-major
    vm = np.repeat(np.arange(V), len(origins)); t = np.tile(origins, V)
    y = x[vm[:, None], t[:, None] + np.arange(H)]
    obs = data["observed"][vm[:, None], t[:, None] + np.arange(H)]
    persistence = x[vm, t - 1][:, None].repeat(H, 1)
    seasonal = x[vm[:, None], t[:, None] + np.arange(H) - STEPS_PER_DAY]
    m = {"n_windows": int(len(y)), "n_vms": V, "vm_ids": data["vm_ids"].tolist(), "stride": STRIDE,
         "arima_median": point_metrics(pred[..., Q.index(0.5)], y, obs),
         "persistence": point_metrics(persistence, y, obs), "seasonal_naive_1d": point_metrics(seasonal, y, obs)}
    for lo_q, name in [(0.05, "90%"), (0.1, "80%"), (0.25, "50%")]:
        m[f"interval_{name}"] = interval_metrics(pred[..., Q.index(lo_q)], pred[..., Q.index(round(1 - lo_q, 2))], y, obs)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "predictions_test_s12.npz", pred=pred, y=y.astype(np.float32), vm=vm, t=t,
                        observed=obs, quantiles=np.array(Q), vm_ids=data["vm_ids"])
    json.dump(m, open(args.out / "metrics_test_s12.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in m.items() if k != "vm_ids"}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
