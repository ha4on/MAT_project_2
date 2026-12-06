"""
Extra task: automated feature selection for the Naive Bayes outlier detector.

Candidates: 7 raw columns + 2 derived features (tRange, THI) = 9 features.
Two automatic methods, both scored ONLY on training.csv with repeated
stratified 5-fold cross-validation (F1, because abnormal days are rare):

  1. Exhaustive search : try all 2^9 - 1 = 511 subsets, keep the best
                         (ties -> fewer features)
  2. Forward selection : start empty, greedily add the feature that raises
                         CV F1 most, stop when nothing improves

testing.csv is used once at the end to report the selected subsets.

Usage:
    python feature_selection.py
Outputs:
    feature_selection.png  (best CV F1 per subset size + forward-selection path)
"""
from itertools import combinations

import feature_engineering as fe


def exhaustive(instances, labels, splits):
    results = []
    for k in range(1, len(fe.ALL_FEATURES) + 1):
        for subset in combinations(fe.ALL_FEATURES, k):
            results.append((fe.cv_f1(instances, labels, list(subset), splits), list(subset)))
    # best CV F1 first; for equal scores prefer fewer features
    results.sort(key=lambda r: (-round(r[0], 6), len(r[1])))
    return results


def forward_selection(instances, labels, splits):
    selected, best, path = [], 0.0, []
    remaining = list(fe.ALL_FEATURES)
    while remaining:
        cand = [(fe.cv_f1(instances, labels, selected + [f], splits), f) for f in remaining]
        score, f = max(cand)
        if score <= best:
            break
        selected.append(f)
        remaining.remove(f)
        best = score
        path.append((list(selected), score))
    return selected, path


def plot(results, path, fname="feature_selection.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(fe.ALL_FEATURES)
    best_by_size = [max(s for s, f in results if len(f) == k) for k in range(1, n + 1)]

    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    for s, f in results:
        ax.scatter(len(f), s, color="#BBBBBB", s=10, zorder=1)
    ax.plot(range(1, n + 1), best_by_size, marker="o", color="#0072B2", linewidth=2.2,
            label="Exhaustive: best subset of each size", zorder=3)
    ax.plot([len(f) for f, s in path], [s for f, s in path], marker="s", color="#D55E00",
            linewidth=2.2, linestyle="--", label="Forward selection path", zorder=4)
    for feats, s in path:
        ax.annotate("+" + feats[-1], (len(feats), s), xytext=(6, -12), textcoords="offset points",
                    fontsize=9, color="#D55E00")
    ax.scatter([], [], color="#BBBBBB", s=10, label="All 511 subsets")
    ax.set_xticks(range(1, n + 1))
    ax.set_xlabel("Number of features")
    ax.set_ylabel("CV F1 (training, 5-fold x 3)")
    ax.set_title("Automated feature selection", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fname, dpi=200, facecolor="white")
    plt.close(fig)
    print("\nSaved: {}".format(fname))


def show(name, train, test, feats, splits):
    cv = fe.cv_f1(train[0], train[1], feats, splits)
    ts = fe.test_scores(train, test, feats)
    print("{:20s} CV F1 {:.3f} | test acc {:.2f} prec {:.2f} rec {:.2f} F1 {:.2f}  {}".format(
        name, cv, ts["accuracy"], ts["precision"], ts["recall"], ts["f1"], feats))


def main():
    train = fe.load("training.csv")
    test = fe.load("testing.csv")
    splits = fe.make_splits(train[1])

    results = exhaustive(train[0], train[1], splits)
    print("Exhaustive search: top 10 of {} subsets (CV F1 on training)".format(len(results)))
    for s, f in results[:10]:
        print("  {:.3f}  {}".format(s, f))

    selected, path = forward_selection(train[0], train[1], splits)
    print("\nForward selection path")
    for f, s in path:
        print("  {:.3f}  {}".format(s, f))

    print("\nFinal check on testing.csv (used once, not for choosing)")
    show("All raw (baseline)", train, test, fe.BASE, splits)
    show("Exhaustive best", train, test, results[0][1], splits)
    show("Forward selection", train, test, selected, splits)

    plot(results, path)


if __name__ == "__main__":
    main()
