from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    # Results from the supplied screenshots, in the same order.
    proportions = ["1:1", "2:1", "4:1", "6:1", "Original"]
    accuracy = [92, 92, 93, 93, 94]
    precision = [63, 63, 68, 69, 70]
    recall = [98, 98, 94, 89, 89]

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.20, top=0.85)

    ax.plot(proportions, accuracy, label="Accuracy", color="#0072B2",
            marker="o", linewidth=2.3, markersize=7)
    ax.plot(proportions, precision, label="Precision", color="#D55E00",
            marker="s", linewidth=2.3, markersize=7)
    ax.plot(proportions, recall, label="Recall", color="#009E73",
            marker="^", linewidth=2.3, markersize=8)

    # Put nearby accuracy and recall labels on opposite sides.
    for i in range(len(proportions)):
        accuracy_offset = -18 if recall[i] > accuracy[i] else 10
        recall_offset = 10 if recall[i] > accuracy[i] else -18
        for value, offset, color in [(accuracy[i], accuracy_offset, "#0072B2"),
                                     (precision[i], 10, "#D55E00"),
                                     (recall[i], recall_offset, "#009E73")]:
            ax.annotate("{}%".format(value), (i, value),
                        xytext=(0, offset), textcoords="offset points",
                        ha="center", fontsize=11, color=color)

    ax.set_title("Effect of Class Ratio on Classification Performance",
                 fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Training class ratio (normal : abnormal)", fontsize=12, labelpad=12)
    ax.set_ylabel("Score (%)", fontsize=12, labelpad=10)
    ax.set_ylim(50, 104)
    ax.set_yticks(range(50, 101, 10))
    ax.set_xlim(-0.3, 4.3)
    ax.tick_params(axis="both", labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=11, frameon=False)

    fig.text(0.10, 0.045,
             "Values transcribed from the supplied screenshots (rounded percentages).",
             fontsize=9, color="#666666")

    output = Path(__file__).with_name("proportion_performance.png")
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved: {}".format(output))


if __name__ == "__main__":
    main()