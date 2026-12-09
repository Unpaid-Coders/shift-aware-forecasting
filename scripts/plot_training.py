import json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = "logs/"
runs = {"Main model (seed 612)": "qpatchtst-23964176.out", "Seed 613": "qpatchtst-24015485.out",
        "Seed 614": "qpatchtst-24015486.out", "60-epoch run": "qpatchtst-24015487.out"}
data = {}
for name, f in runs.items():
    rows = [json.loads(l) for l in open(L + f) if l.startswith('{"epoch"')]
    best = re.search(r"best val pinball ([\d.]+)", open(L + f).read()).group(1)
    data[name] = rows
    print(name, len(rows), "epochs; first val", round(rows[0]["val_pinball"], 5), "last val", round(rows[-1]["val_pinball"], 5),
          "min val", round(min(r["val_pinball"] for r in rows), 5), "logged best", best,
          "mean s/epoch", round(sum(r["seconds"] for r in rows) / len(rows), 1))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
m = data["Main model (seed 612)"]
ep = [r["epoch"] + 1 for r in m]
ax[0].plot(ep, [r["train_pinball"] for r in m], color="#2A62BA", lw=2, label="Training loss")
ax[0].plot(ep, [r["val_pinball"] for r in m], color="#E21833", lw=2, label="Validation loss")
bi = min(range(len(m)), key=lambda i: m[i]["val_pinball"])
ax[0].scatter([ep[bi]], [m[bi]["val_pinball"]], color="#E21833", zorder=5)
ax[0].annotate(f"best: epoch {ep[bi]}\nval {m[bi]['val_pinball']:.5f}", (ep[bi], m[bi]["val_pinball"]),
               xytext=(-95, 25), textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", color="#888"))
ax[0].set(title="(a) Main model: 30 epochs on one A100", xlabel="Epoch", ylabel="Pinball loss")
ax[0].legend(frameon=False)
cols = {"Main model (seed 612)": "#E21833", "Seed 613": "#F28E9B", "Seed 614": "#B0B0B0", "60-epoch run": "#2A62BA"}
for name, rows in data.items():
    ax[1].plot([r["epoch"] + 1 for r in rows], [r["val_pinball"] for r in rows], color=cols[name], lw=1.8, label=name)
ax[1].set(title="(b) Validation loss across runs", xlabel="Epoch", ylabel="Validation pinball loss")
ax[1].legend(frameon=False)
for a in ax:
    a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("docs/figures/training_curves.png", dpi=200)
