"""
Feature engineering for the Naive Bayes outlier detector.

We compare several hand-designed feature sets, each with a domain reason,
using the training()/predict() from bayes_v2.py (same as bayes.py + SEED and --features).

Every set is scored two ways:
  - CV F1 : stratified 5-fold cross-validation on training.csv (repeated 3x)
            -> used for choosing (the test set is never used to choose)
  - test  : train on all of training.csv, evaluate once on testing.csv

Usage:
    python feature_engineering.py
Outputs:
    feature_sets.png  (CV F1 / test F1 per feature set)
"""
import random
from math import sqrt

import bayes_v2 as bayes

BASE = bayes.FEATURE_NAMES            # avgT, maxT, minT, avgH, maxH, minH, power
DERIVED = ["tRange", "THI"]
ALL_FEATURES = BASE + DERIVED


## derived features ##
def add_derived(instances):
    """Append domain features computed from the raw columns.

    tRange : daily temperature range (maxT - minT)
    THI    : temperature-humidity (discomfort) index,
             0.81*T + 0.01*RH*(0.99*T - 14.3) + 46.3   (T = avgT, RH = avgH)
             -> people turn on air conditioning when it is hot AND humid
    """
    out = []
    for x in instances:
        avgT, maxT, minT, avgH = x[0], x[1], x[2], x[3]
        tRange = maxT - minT
        thi = 0.81 * avgT + 0.01 * avgH * (0.99 * avgT - 14.3) + 46.3
        out.append(list(x) + [tRange, thi])
    return out


def load(fname):
    instances, labels = bayes.load_raw_data(fname)
    return add_derived(instances), labels


def pick(instances, features):
    idx = [ALL_FEATURES.index(f) for f in features]
    return [[x[i] for i in idx] for x in instances]


## metrics ##
def scores(predictions, answers):
    tp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 1)
    fp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 0)
    fn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 1)
    acc = sum(1 for p, a in zip(predictions, answers) if p == a) / len(answers)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def fit_predict(train_x, train_y, test_x):
    parameters = bayes.training(train_x, train_y)
    return [bayes.predict(x, parameters) for x in test_x]


## stratified k-fold (keeps the ~1:8 abnormal ratio in every fold) ##
def stratified_folds(labels, k, seed):
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for c in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def make_splits(labels, k=5, repeats=3, seed=bayes.SEED):
    splits = []
    for r in range(repeats):
        folds = stratified_folds(labels, k, seed + r)
        for f in range(k):
            test_idx = set(folds[f])
            train_idx = [i for i in range(len(labels)) if i not in test_idx]
            splits.append((train_idx, sorted(test_idx)))
    return splits


def cv_f1(instances, labels, features, splits):
    x = pick(instances, features)
    f1s = []
    for train_idx, test_idx in splits:
        pred = fit_predict([x[i] for i in train_idx], [labels[i] for i in train_idx],
                           [x[i] for i in test_idx])
        f1s.append(scores(pred, [labels[i] for i in test_idx])["f1"])
    return sum(f1s) / len(f1s)


def test_scores(train, test, features):
    pred = fit_predict(pick(train[0], features), train[1], pick(test[0], features))
    return scores(pred, test[1])


## hand-designed feature sets (name, features, reason) ##
FEATURE_SETS = [
    ("A. All raw", BASE,
     "baseline: every measured column"),
    ("B. Temperature", ["avgT", "maxT", "minT"],
     "abnormal days are all in summer -> cooling load"),
    ("C. Temperature+power", ["avgT", "maxT", "minT", "power"],
     "B plus the actual energy usage"),
    ("D. Humidity+power", ["avgH", "maxH", "minH", "power"],
     "check whether humidity alone carries the signal"),
    ("E. One per group", ["maxT", "avgH", "power"],
     "remove redundant temperature/humidity columns (independence assumption)"),
    ("F. Derived", ["THI", "tRange", "power"],
     "domain features: discomfort index + daily range + power"),
]


def correlation(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def class_summary(instances, labels):
    print("Per-class mean +- stdev (training.csv)")
    for j, name in enumerate(ALL_FEATURES):
        rows = []
        for c in (0, 1):
            v = [x[j] for x, y in zip(instances, labels) if y == c]
            m = sum(v) / len(v)
            s = sqrt(sum((t - m) ** 2 for t in v) / len(v))
            rows.append("{:8.2f} +- {:6.2f}".format(m, s))
        print("  {:7s} normal {}   abnormal {}".format(name, rows[0], rows[1]))


def correlation_table(instances):
    groups = [["avgT", "maxT", "minT"], ["avgH", "maxH", "minH"]]
    print("\nCorrelation inside groups (high -> redundant for Naive Bayes)")
    for g in groups:
        cols = {f: [x[ALL_FEATURES.index(f)] for x in instances] for f in g}
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                print("  {} - {}: {:.2f}".format(g[i], g[j], correlation(cols[g[i]], cols[g[j]])))


def plot(results, fname="feature_sets.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r[0] for r in results]
    cv = [r[1] for r in results]
    te = [r[2]["f1"] for r in results]
    xs = range(len(names))
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    ax.bar([x - 0.2 for x in xs], cv, width=0.4, label="CV F1 (training)", color="#0072B2")
    ax.bar([x + 0.2 for x in xs], te, width=0.4, label="Test F1", color="#E69F00")
    for x, a, b in zip(xs, cv, te):
        ax.annotate("{:.2f}".format(a), (x - 0.2, a), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        ax.annotate("{:.2f}".format(b), (x + 0.2, b), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Feature sets for Naive Bayes outlier detection", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fname, dpi=200, facecolor="white")
    plt.close(fig)
    print("\nSaved: {}".format(fname))


def main():
    train = load("training.csv")
    test = load("testing.csv")

    class_summary(*train)
    correlation_table(train[0])

    splits = make_splits(train[1])
    results = []
    print("\n{:22s} {:>6s} | {:>5s} {:>5s} {:>5s} {:>5s}  reason".format(
        "feature set", "CV F1", "acc", "prec", "rec", "F1"))
    for name, feats, reason in FEATURE_SETS:
        cv = cv_f1(train[0], train[1], feats, splits)
        ts = test_scores(train, test, feats)
        results.append((name, cv, ts))
        print("{:22s} {:6.3f} | {:5.2f} {:5.2f} {:5.2f} {:5.2f}  {}".format(
            name, cv, ts["accuracy"], ts["precision"], ts["recall"], ts["f1"], reason))
    plot(results)


if __name__ == "__main__":
    main()
