#!/bin/bash
# Make the small live-demo file from the saved real forecasts, then rerun the demo on it once so its
# table can be compared with logs/shift_report_valsel.txt ("aligned 90% h=1"). CPU only, a few minutes.
# Needs outputs/baseline_zaratan/predictions_test_s1_shift_scale.npz and data/injected/shifts_scale.csv
# (from slurm/injected_shifts.sbatch). Submit from the repo root: sbatch slurm/demo_extract.sbatch
#SBATCH --job-name=demo-extract
#SBATCH --account=msml612-class
#SBATCH --partition=standard
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
HIST=logs/job_history.log
echo "$(date '+%F %T') START  job=$SLURM_JOB_ID name=$SLURM_JOB_NAME node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-1}" >> "$HIST"
trap 'rc=$?; echo "$(date '"'"'+%F %T'"'"') $([ $rc -eq 0 ] && echo DONE || echo FAIL)   job=$SLURM_JOB_ID name=$SLURM_JOB_NAME exit=$rc see logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.err" >> "$HIST"' EXIT
set +u
module load python
source .venv/bin/activate
set -u
export PYTHONPATH=$PWD/src

RUN=outputs/baseline_zaratan
for f in "$RUN/predictions_test_s1_shift_scale.npz" data/injected/shifts_scale.csv; do
    [ -f "$f" ] || { echo "missing $f (run slurm/injected_shifts.sbatch first)"; exit 1; }
done

echo "=== extract: 3x variance change ==="
python scripts/extract_demo_data.py --predictions "$RUN/predictions_test_s1_shift_scale.npz" \
    --shift-csv data/injected/shifts_scale.csv --out data/demo/demo_shift_x3.npz --label "3x variance change"

if [ -f "$RUN/predictions_test_s1_shift_scale_x1.5.npz" ] && [ -f data/injected_x1.5/shifts_scale.csv ]; then
    echo "=== extract: 1.5x variance change ==="
    python scripts/extract_demo_data.py --predictions "$RUN/predictions_test_s1_shift_scale_x1.5.npz" \
        --shift-csv data/injected_x1.5/shifts_scale.csv --out data/demo/demo_shift_x1.5.npz --label "1.5x variance change"
fi

echo "=== check: rerun the demo on the real forecasts ==="
python demo/live_demo.py --real data/demo/demo_shift_x3.npz --out demo_output
echo
echo "=== expected (logs/shift_report_valsel.txt, 3x change, aligned 90% h=1) ==="
for sec in conformal_shift_scale conformal_shift_scale_valsel; do
    echo "--- $sec"
    awk -v s="##### outputs/$sec" '$0==s{f=1;next} /^#####/{f=0} f' logs/shift_report_valsel.txt | grep -A6 "aligned 90% h=1 " || true
done
ls -la data/demo/
