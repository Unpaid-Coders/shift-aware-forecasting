"""Cut a small file for the live demo out of the saved test forecasts (run on Zaratan, CPU only).

Keeps what the demo needs to rerun the online correction on the real PatchTST forecasts: every VM,
the next-step forecast (horizon 1), the 90% range (5% and 95% quantiles), the true values, the
observed mask and each VM's planted shift step. About 50 MB instead of several GB.

  python scripts/extract_demo_data.py \
      --predictions outputs/baseline_zaratan/predictions_test_s1_shift_scale.npz \
      --shift-csv data/injected/shifts_scale.csv --out data/demo/demo_shift_x3.npz
"""
import argparse
from pathlib import Path

import numpy as np

from shift_aware_forecasting.conformal.run import load, shift_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--shift-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    d = load(args.predictions, [0.9], None)            # lo/hi: [V, H, T]
    h = 0                                               # next-step forecast
    shift_step = shift_info(args.shift_csv, d["vm_ids"], 2.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, lo=d["lo"][0][:, h].astype(np.float32), hi=d["hi"][0][:, h].astype(np.float32),
                        y=d["y"][:, h].astype(np.float32), obs=d["obs"][:, h], ts=d["ts"], vm_ids=d["vm_ids"],
                        shift_step=shift_step, level=0.9, horizon=h + 1, label=args.label,
                        source=str(args.predictions))
    V, T = d["y"].shape[0], d["y"].shape[2]
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB): {V} VMs x {T} steps, "
          f"{(shift_step >= 0).sum()} VMs with a planted shift")


if __name__ == "__main__":
    main()
