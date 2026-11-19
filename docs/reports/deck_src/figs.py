import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
S = sys.argv[1]; out = os.path.join(S, "docx", "fig")
F = json.load(open(os.path.join(S, "deck", "facts.json")))["configs"]
FT = json.load(open(r"K:\NLP\ml_pipeline\final_test.json", encoding="utf-8"))
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
INK, GRID = "#1B2A2F", "#DDE7E3"
LC = {"en": "#2E6F95", "hi": "#1F8A70", "bn": "#E0A030"}
rows = [("TF-IDF + SVM\n(translate-train)", "1699911b2e01"), ("mBERT", "83fb4a6df2ba"), ("XLM-R", "11c2ecb715be"), ("MuRIL", "ff7f9d4f946c")]
en_only = {c["name"].split("_")[0]: k for k, c in F.items() if "_en_only" in c["name"] and "hi" in c["dev_langs"]}
rows += [("mBERT\n(English only)", en_only["mbert"]), ("XLM-R\n(English only)", en_only["xlmr"]), ("MuRIL\n(English only)", en_only["muril"])]
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
w = 0.26
for j, L in enumerate(["en", "hi", "bn"]):
    xs = [i + (j - 1) * w for i in range(len(rows))]
    m = [F[k]["lang"][L]["mean"] for _, k in rows]
    sd = [F[k]["lang"][L]["sd"] or 0 for _, k in rows]
    ax.bar(xs, m, w, yerr=sd, color=LC[L], label={"en": "English", "hi": "Hindi", "bn": "Bengali"}[L], capsize=2, error_kw={"elinewidth": 0.8, "ecolor": INK})
ax.axvline(3.5, color="#6B7F8E", lw=0.8, ls="--")
ax.text(1.5, 0.79, "trained on English + hi/bn translations", ha="center", color="#6B7F8E", fontsize=10)
ax.text(5, 0.79, "trained on English only", ha="center", color="#6B7F8E", fontsize=10)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=10)
ax.set_ylim(0, 0.82); ax.set_ylabel("Dev Macro-F1 (mean of 3 seeds, ±1 sd)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout(); fig.savefig(os.path.join(out, "dev_results.png")); plt.close(fig)
# holdout confusion (rows true, cols predicted)
cm = FT["holdout"]["all"]["confusion"]; labs = ["FAVOUR", "AGAINST", "NONE"]
fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=200)
ax.imshow(cm, cmap="Greens")
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i][j], ha="center", va="center", color="white" if cm[i][j] > 120 else INK, fontsize=12)
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_yticks(range(3)); ax.set_yticklabels(labs)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(out, "holdout_confusion.png")); plt.close(fig)
# architecture: crop the rendered deck slide (drop title and footer)
im = Image.open(os.path.join(S, "render", "slide-06.png"))
im.crop((55, 160, 1545, 815)).save(os.path.join(out, "architecture.png"))
print("ok")
