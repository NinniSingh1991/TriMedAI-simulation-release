"""The recognition layer on people with disabilities (InclusiveHAR), and what its errors do to the decision layer.

InclusiveHAR (Kamel Tabbakh Farizani et al., Mendeley Data, 2026; DOI 10.17632/r78dn3f6nc.4, CC BY 4.0): 20 adults,
10 without and 10 with disabilities (cerebral palsy, multiple sclerosis, ataxia with a cane, muscle spasms with a
walker, polio, hip dislocation, and two wheelchair users whose "walking" is manual propulsion). An iPhone 14 Pro is
worn vertically in a waist pouch and sampled at 50 Hz, the placement and rate of UCI HAR.

Input representation. The placement-robust three-channel input of the HAR70+ experiment is used: acceleration along
the body's long axis, the magnitude across it, and the total magnitude, in g. The phone's long axis was device x for
most participants and device y for others, and its sign flips between recordings, so the body axis is the device
axis that carries most of gravity over each participant's whole data (no labels used) and its sign is set per window
so that it reads +1 g at rest, as UCI HAR's x axis does. Posture tilt (sitting) stays visible; the orientation of a
recording, which differs between activities of the same participant, does not.
Windows: 128 samples (2.56 s), 50 % overlap, within contiguous runs of one participant and one label.
Classes: walking (wheelchair propulsion included), ramp ascent -> stairs up, ramp descent -> stairs down (inclined
locomotion), sitting, standing. Jogging has no counterpart in the six contexts and is excluded (its count is
reported). InclusiveHAR has no lying windows.

Parts
  A  external test: trained on UCI HAR (21 training subjects), tested on all 20 InclusiveHAR participants
  B  in-population reference: leave-subjects-out cross-validation within InclusiveHAR (5 folds, each holding out
     two participants with and two without disabilities)
  C  disability shift with the device held fixed: trained on the 10 participants without disabilities,
     tested on the 10 participants with disabilities
Every result is reported separately for the participants with and without disabilities.
Every model is trained under the main experiments' budget (12 epochs, Adam 1e-3, batch 128) for 30 training seeds.
The decision-layer runs (e1d_decision_layer.py, conditions incl_*) use the windows of the participants with
disabilities only, with their own activity mix.
"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results"); os.makedirs(OUT, exist_ok=True)
CSV = os.environ.get("INCLUSIVEHAR_CSV", os.path.join(ROOT, "external", "inclusivehar", "InclusiveHAR_dataset_v2.csv"))
import e1_older_adults as E1
from e1_older_adults import CLASSES, WIN, STEP, fit_predict, scores, summarise, load_uci

LABEL_MAP = {"Walking": 0, "Ramp ascent": 1, "Ramp descent": 2, "Sitting": 3, "Standing": 4}
EXCLUDED = {"jogging", "Jogging"}


def load_inclusive():
    cols = ["accelerometerAccelerationX", "accelerometerAccelerationY", "accelerometerAccelerationZ",
            "motionGravityX", "motionGravityY", "motionGravityZ", "label", "UserID", "disabled"]
    d = pd.read_csv(CSV, usecols=cols)
    acc = d[cols[:3]].to_numpy(np.float64)
    g = d[cols[3:6]].to_numpy(np.float64)
    lab, uid, dis = d.label.to_numpy(), d.UserID.to_numpy(), d.disabled.to_numpy()
    # The phone sat in the pouch with its long axis along device x for most participants and along y for others,
    # and its sign flips between recordings. Each participant's body axis is the device axis that carries most of
    # gravity over all of that participant's data (no labels used); the sign is fixed per window below.
    axis = np.zeros(len(d), int)
    for u in np.unique(uid):
        k = uid == u
        axis[k] = int(np.argmax(np.abs(g[k]).mean(0)))
    rows = np.arange(len(d))
    v = acc[rows, axis]
    other = np.ones_like(acc, bool); other[rows, axis] = False
    h = np.linalg.norm(acc[other].reshape(-1, 2), axis=1)
    m = np.linalg.norm(acc, axis=1)
    F = np.stack([v, h, m], -1).astype(np.float32)
    key = np.array([f"{u}|{l}" for u, l in zip(uid, lab)])
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(key)]
    X, Y, S, DIS, excluded, dropped_nan = [], [], [], [], 0, 0
    for a, b in zip(starts[:-1], starts[1:]):
        l = lab[a]; n_win = max(0, (b - a - WIN) // STEP + 1)
        if l in EXCLUDED or l not in LABEL_MAP:
            excluded += n_win; continue
        for k in range(n_win):
            w = F[a + k * STEP: a + k * STEP + WIN].copy()
            if w[:, 0].mean() < 0:
                w[:, 0] = -w[:, 0]                             # body axis pointing up: +1 g at rest, as UCI HAR x
            if not np.isfinite(w).all():
                dropped_nan += 1; continue
            X.append(w); Y.append(LABEL_MAP[l]); S.append(int(uid[a])); DIS.append(int(dis[a]))
    return np.stack(X), np.array(Y), np.array(S), np.array(DIS), excluded, dropped_nan


def by_group(y, p, dis):
    return {"disabled": scores(y[dis == 1], p[dis == 1]), "non_disabled": scores(y[dis == 0], p[dis == 0]),
            "all": scores(y, p)}


def main():
    t0 = time.perf_counter()
    Xa, ya, sa = load_uci("train"); Xb, yb, sb = load_uci("test")
    Xi, yi, si, di, excl, nan = load_inclusive()
    mu = Xa.reshape(-1, 3).mean(0); sd = Xa.reshape(-1, 3).std(0) + 1e-8      # UCI training statistics only
    nz = lambda X: (X - mu) / sd
    Xa, Xi = nz(Xa), nz(Xi)
    subj = np.unique(si); dsub = np.unique(si[di == 1]); nsub = np.unique(si[di == 0])
    info = {"windows": int(len(yi)), "participants": int(len(subj)), "with_disabilities": int(len(dsub)),
            "without_disabilities": int(len(nsub)), "excluded_jogging_windows": int(excl), "dropped_nan_windows": int(nan),
            "windows_per_class_disabled": {CLASSES[c]: int(((yi == c) & (di == 1)).sum()) for c in range(6)},
            "windows_per_class_non_disabled": {CLASSES[c]: int(((yi == c) & (di == 0)).sum()) for c in range(6)},
            "label_map": {k: CLASSES[v] for k, v in LABEL_MAP.items()}}
    print(json.dumps(info, indent=1), flush=True)
    folds = [np.r_[dsub[i::5], nsub[i::5]] for i in range(5)]               # 2 + 2 participants per fold
    res = {"A": [], "B": [], "C": []}
    preds = {"A": [], "B": [], "C": []}
    tr_nd = di == 0; te_d = di == 1
    for seed in E1.TRAIN_SEEDS:
        (pA,) = fit_predict(Xa, ya, [Xi], seed)
        pB = np.full(len(yi), -1)
        for fold in folds:
            te = np.isin(si, fold); tr = ~te
            (pB[te],) = fit_predict(Xi[tr], yi[tr], [Xi[te]], seed)
        pC = np.full(len(yi), -1)
        (pC[te_d],) = fit_predict(Xi[tr_nd], yi[tr_nd], [Xi[te_d]], seed)
        res["A"].append(by_group(yi, pA, di)); res["B"].append(by_group(yi, pB, di))
        res["C"].append({"disabled": scores(yi[te_d], pC[te_d])})
        preds["A"].append(pA); preds["B"].append(pB); preds["C"].append(pC)
        print("seed", seed, "UCI->disabled %.4f  CV disabled %.4f  CV non-disabled %.4f  non-disabled->disabled %.4f (%.0fs)" % (
            res["A"][-1]["disabled"]["accuracy"], res["B"][-1]["disabled"]["accuracy"],
            res["B"][-1]["non_disabled"]["accuracy"], res["C"][-1]["disabled"]["accuracy"],
            time.perf_counter() - t0), flush=True)
    out = {"info": info,
           "A_uci21": {g: summarise([r[g] for r in res["A"]]) for g in ("disabled", "non_disabled", "all")},
           "B_leave_subjects_out": {g: summarise([r[g] for r in res["B"]]) for g in ("disabled", "non_disabled", "all")},
           "C_non_disabled_to_disabled": {"disabled": summarise([r["disabled"] for r in res["C"]])},
           "_budget": {"training_seeds": E1.TRAIN_SEEDS, "epochs": 12, "window": WIN, "step": STEP,
                       "input": "vertical (device gravity), horizontal magnitude, total magnitude of acceleration (g)",
                       "dataset": "InclusiveHAR v4, DOI 10.17632/r78dn3f6nc.4"}}
    json.dump(out, open(os.path.join(OUT, "e5_inclusivehar.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "e5_predictions.npz"), y=yi, s=si, disabled=di,
                        **{k: np.stack(v) for k, v in preds.items()})
    print("done %.0fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
