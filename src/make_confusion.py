"""Figure 3: row-normalised confusion matrices of the activity recogniser on HAR70+ (18 adults aged 70 to 95),
summed over the 30 training seeds of e1_older_adults.py. Reads results/e1_recognition.json; trains nothing."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import RESULTS, FIGURES

CLASSES = ["Walking", "Ascending\nstairs", "Descending\nstairs", "Sitting", "Standing", "Lying\ndown"]
PANELS = [("A_uci21_on_har70", "(a) Trained on 21 UCI HAR adults aged 19–48"),
          ("B_har70_leave3out", "(b) Trained on other HAR70+ adults (leave three out)")]


def main():
    rec = json.load(open(os.path.join(RESULTS, "e1_recognition.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    for ax, (key, title) in zip(axes, PANELS):
        cm = np.sum([np.array(s["confusion"]) for s in rec[key]["per_seed"]], axis=0).astype(float)
        pct = 100 * cm / cm.sum(1, keepdims=True)
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, "%.1f" % pct[i, j], ha="center", va="center", fontsize=8.5,
                        color="white" if pct[i, j] > 55 else "black")
        ax.set_title("%s\naccuracy %.2f%%, balanced accuracy %.2f%%"
                     % (title, 100 * rec[key]["accuracy"]["mean"], 100 * rec[key]["balanced_accuracy"]["mean"]), fontsize=10)
        ax.set_xticks(range(6), CLASSES, fontsize=8.5)
        ax.set_yticks(range(6), CLASSES, fontsize=8.5)
        ax.set_xlabel("Predicted activity context")
        ax.set_ylabel("True activity context")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("Share of the true class (%)")
    fig.savefig(os.path.join(FIGURES, "fig03_confusion.png"), dpi=300)
    print("wrote fig03_confusion.png")


if __name__ == "__main__":
    main()
