import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


METRICS = ("accuracy", "precision", "recall", "f1")
SUMMARY_FIELDS = (
    "name", "split_by", "device", *METRICS, "fit", "selection", "predict_ms", "best_epoch", "epochs", "size",
)


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _percent(row, field):
    value = row.get(field)
    return f"{value:.2%}" if value is not None else "—"


def export_validation(result_dir, ranked):
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(result_dir / "validation.csv", SUMMARY_FIELDS, ranked)
    fig, ax = plt.subplots(figsize=(13, 1.6 + 0.53 * len(ranked)), layout="constrained")
    ax.set_axis_off()
    ax.set_title("So sánh mô hình trên tập validation", loc="left", pad=12, weight="bold")
    table = ax.table(
        colLabels=["Mô hình", "Thiết bị", "Accuracy", "Precision", "Recall", "F1", "Fit (s)", "Val (ms/clip)"],
        cellText=[
            [row["name"], row["device"], *(_percent(row, field) for field in METRICS),
             f"{row['fit']:.2f}", f"{row['predict_ms']:.3f}"]
            for row in ranked
        ],
        colWidths=[0.19, 0.20, 0.10, 0.10, 0.10, 0.09, 0.09, 0.13],
        cellLoc="center",
        bbox=[0, 0.13, 1, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d9e1e8")
        if row == 0:
            cell.set_facecolor("#17486a")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#edf4f9" if row % 2 else "#fafcfe")
            if col == 0:
                cell.set_text_props(ha="left", weight="bold")
    split_by = "clip" if ranked[0].get("split_by") == "clip" else "file ghi âm"
    caption = f"Chia theo {split_by}. Precision, Recall và F1 lấy trung bình macro theo loài."
    ax.text(0, 0.01, caption, transform=ax.transAxes, fontsize=9)
    fig.savefig(result_dir / "validation.png", dpi=160)
    return fig


def export_convergence(result_dir, ranked):
    series = [row for row in ranked if row.get("history")]
    if not series:
        return None
    baselines = [row for row in ranked if row["model_id"] in {"knn", "random_forest"}]
    rows = [
        {"name": row["name"], "kind": "epoch", "checkpoint": point["epoch"] == row["best_epoch"], **point}
        for row in series for point in row["history"]
    ]
    rows.extend(
        {"name": row["name"], "kind": "baseline", "accuracy": row["accuracy"], "f1": row["f1"]}
        for row in baselines
    )
    _write_csv(result_dir / "convergence.csv", ("name", "kind", "epoch", "accuracy", "f1", "checkpoint"), rows)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for row in series:
        points = row["history"]
        line, = ax.plot(
            [point["epoch"] for point in points],
            [point["accuracy"] for point in points],
            marker=".", label=row["name"],
        )
        selected = next(point for point in points if point["epoch"] == row["best_epoch"])
        ax.scatter(selected["epoch"], selected["accuracy"], color=line.get_color(),
                   marker="D", edgecolors="white", zorder=3)
    for row in baselines:
        ax.axhline(row["accuracy"], linestyle="--", label=f"{row['name']} (tham chiếu)")
    ax.set(title="Accuracy trên tập validation theo epoch", xlabel="Epoch", ylabel="Accuracy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Hình thoi: checkpoint theo Macro F1")
    fig.savefig(result_dir / "convergence.png", dpi=160)
    return fig
