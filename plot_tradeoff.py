"""
Curve di trade-off (over/under-spraying) e Decision Curve Analysis.

Legge benchmark_summary_micro_*.csv prodotto da `main.py benchmark-superpixels`,
che aggrega con media MICRO (somma dei numeratori / somma dei denominatori) e
riporta la prevalenza calcolata dai dati.

Differenze rispetto alla versione precedente, tutte necessarie per la correttezza
del net benefit:

1. La prevalenza pi NON e' piu' una costante hardcoded (era 0.0418). Il net
   benefit dipende da pi per costruzione — la baseline "tratta tutto" e'
   letteralmente pi - w(1-pi) — quindi usare la prevalenza sbagliata sposta ogni
   curva, modello e baseline insieme. Su WeedMap field 003 la prevalenza reale e'
   ~1.9%, meno della meta' del valore hardcoded, e il segno del net benefit si
   inverte su buona parte dello sweep. Con un secondo dataset (E1/E2) l'errore
   sarebbe silenzioso e nella direzione del risultato atteso.

2. sens/spec e pi devono descrivere la STESSA popolazione perche' l'identita' del
   net benefit chiuda. I tassi arrivano quindi micro-aggregati, non come media
   dei tassi per-immagine.

3. La baseline informativa a bassa prevalenza e' "non trattare" (NB = 0), non
   "tratta tutto": con pi di pochi punti percentuali il blanket spraying ha NB
   molto negativo e batterlo e' banale.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("default")
plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 13, "axes.titlesize": 15,
    "figure.titlesize": 16, "legend.fontsize": 10, "axes.grid": True,
    "grid.alpha": 0.4, "grid.linestyle": "--", "axes.edgecolor": "#333333",
    "axes.linewidth": 1.2,
})


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


CSV = sys.argv[1] if len(sys.argv) > 1 else "experiments/journal/field003_200seg/benchmark_summary_micro_200.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "evaluation_outputs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(CSV)
models = list(dict.fromkeys(df["Model"]))

# La prevalenza e' identica per tutte le righe (stesso test set), ma la leggiamo
# dai dati invece di assumerla.
prevalences = df["Prevalence"].unique()
if len(prevalences) > 1:
    raise ValueError(f"Prevalenze diverse nello stesso CSV: {prevalences}. "
                     "Aggregare per dataset prima di tracciare le curve.")
PI = float(prevalences[0])
print(f"Prevalenza weed calcolata dai dati: {PI:.4%}  (la versione precedente assumeva 4.18%)")

colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
model_colors = dict(zip(models, colors[:len(models)]))

# ---------------------------------------------------------------- trade-off --
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
for model in models:
    d = df[df["Model"] == model].sort_values("Threshold")
    c = model_colors.get(model, "#000000")
    ax1.plot(d["Threshold"], d["Over_spraying"] * 100, marker="o", markersize=5,
             markeredgecolor="white", markeredgewidth=1.2, linewidth=2.2, label=model, color=c)
    ax2.plot(d["Threshold"], d["Under_spraying"] * 100, marker="s", markersize=5,
             markeredgecolor="white", markeredgewidth=1.2, linewidth=2.2,
             linestyle="--", label=model, color=c)

ax1.set_title("Over-spraying rate")
ax1.set_xlabel(r"Soglia operativa $\tau$", labelpad=10)
ax1.set_ylabel("Pixel sani trattati (%)")
clean_spines(ax1)
ax2.set_title("Under-spraying rate")
ax2.set_xlabel(r"Soglia operativa $\tau$", labelpad=10)
ax2.set_ylabel("Pixel infestati mancati (%)")
clean_spines(ax2)
ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Modelli / Calibrazioni", frameon=False)
plt.tight_layout()
p1 = os.path.join(OUT, "tradeoff_curves.png")
plt.savefig(p1, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Salvato: {p1}")

# ---------------------------------------------------------------------- DCA --
fig, ax = plt.subplots(figsize=(10, 7))
for model in models:
    d = df[df["Model"] == model].sort_values("Threshold")
    tau = d["Threshold"].values
    w = tau / (1 - tau)
    nb = PI * (1 - d["Under_spraying"].values) - w * (1 - PI) * d["Over_spraying"].values
    ax.plot(tau, nb, marker="o", markersize=5, markeredgecolor="white",
            markeredgewidth=1.2, linewidth=2.2, label=model,
            color=model_colors.get(model, "#555555"))

tau_base = np.linspace(df["Threshold"].min(), df["Threshold"].max(), 200)
nb_all = PI - (tau_base / (1 - tau_base)) * (1 - PI)
ax.plot(tau_base, nb_all, label="Baseline: tratta tutto", color="#7f7f7f", linestyle=":", lw=2.2)
ax.axhline(0.0, label="Baseline: non trattare", color="#111111", lw=1.5, linestyle="--")

ax.set_title(f"Decision Curve Analysis — net benefit\n"
             f"prevalenza weed = {PI:.2%} (calcolata dai dati)", fontweight="bold", pad=16)
ax.set_xlabel(r"Soglia di rischio decisionale $\tau$ (= rapporto di costo)", labelpad=12)
ax.set_ylabel("Net benefit", labelpad=12)
# La baseline "tratta tutto" precipita a bassa prevalenza; limitiamo l'asse alle
# curve dei modelli piu' un margine, altrimenti schiaccia tutto il resto.
lo = min(0.0, float(min(
    (PI * (1 - df[df["Model"] == m].sort_values("Threshold")["Under_spraying"].values)
     - (df[df["Model"] == m].sort_values("Threshold")["Threshold"].values /
        (1 - df[df["Model"] == m].sort_values("Threshold")["Threshold"].values))
     * (1 - PI) * df[df["Model"] == m].sort_values("Threshold")["Over_spraying"].values).min()
    for m in models)))
ax.set_ylim(lo * 1.2 if lo < 0 else -PI * 0.2, PI * 1.25)
clean_spines(ax)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd",
          framealpha=0.9, fontsize=9.5)
plt.tight_layout()
p2 = os.path.join(OUT, "decision_curve_analysis.png")
plt.savefig(p2, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Salvato: {p2}")
