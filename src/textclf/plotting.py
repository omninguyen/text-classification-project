"""Biểu đồ tĩnh (matplotlib) dùng chung cho các notebook và báo cáo.

Màu theo bảng màu tham chiếu đã kiểm tra an toàn cho người mù màu:
- 4 nhóm phương pháp dùng 4 slot màu phân loại đầu tiên, theo thứ tự cố định;
- độ lớn (confusion matrix, heatmap) dùng 1 tông xanh, nhạt -> đậm.
Giá trị luôn được ghi trực tiếp trên biểu đồ (và có bảng số đi kèm trong notebook).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from .config import LABELS
from .evaluation import FAMILIES

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
FAMILY_COLORS = dict(zip(FAMILIES, CATEGORICAL))
BLUE_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "grid.linestyle": "-",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "font.size": 10,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def _cell_gaps(ax: plt.Axes, n_rows: int, n_cols: int) -> None:
    """Khe trắng 2px giữa các ô của heatmap (thay cho viền)."""
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)


def save(fig: plt.Figure, path: Path | None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)


def plot_label_distribution(splits, path: Path | None = None) -> plt.Figure:
    """Tỉ lệ (%) mỗi nhãn ở tập train và test: 2 chuỗi -> có legend."""
    set_style()
    train = splits.train["label"].value_counts(normalize=True).reindex(LABELS) * 100
    test = splits.test["label"].value_counts(normalize=True).reindex(LABELS) * 100
    x = np.arange(len(LABELS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for offset, values, name, color in [
        (-width / 2 - 0.01, train, f"train ({len(splits.train)} câu)", CATEGORICAL[0]),
        (width / 2 + 0.01, test, f"test ({len(splits.test)} câu)", CATEGORICAL[1]),
    ]:
        bars = ax.bar(x + offset, values, width, color=color, label=name, zorder=2)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("% số câu")
    ax.yaxis.grid(True, zorder=0)
    ax.set_title("Phân bố nhãn TREC (coarse)")
    ax.legend(loc="upper left")
    save(fig, path)
    return fig


def plot_confusion_matrix(
    y_true: list[str], y_pred: list[str], title: str, ax: plt.Axes | None = None
) -> plt.Axes:
    """Confusion matrix (hàng = nhãn đúng, cột = dự đoán), tô màu theo tỉ lệ trong hàng."""
    set_style()
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    rates = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(rates, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j]:
                color = SURFACE if rates[i, j] > 0.55 else TEXT_PRIMARY
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn đúng")
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _cell_gaps(ax, len(LABELS), len(LABELS))
    return ax


def plot_method_comparison(table: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """2 dot plot cạnh nhau, chung danh sách phương pháp: accuracy | thời gian suy luận.

    Dùng chấm (không dùng thanh) vì trục accuracy không bắt đầu từ 0 và trục thời gian là
    thang log — độ dài thanh khi đó không mang ý nghĩa. ``table`` là kết quả của
    :func:`textclf.evaluation.results_table`.
    """
    set_style()
    df = table.sort_values("accuracy").reset_index(drop=True)
    y = np.arange(len(df))
    colors = df["Nhóm"].map(FAMILY_COLORS).tolist()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 0.36 * len(df) + 1.4), sharey=True,
        gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.06},
    )
    dot = {"s": 64, "edgecolors": SURFACE, "linewidths": 1.5, "zorder": 3}

    acc = df["accuracy"] * 100
    ax1.scatter(acc, y, c=colors, **dot)
    for yi, value in zip(y, acc):
        ax1.annotate(f"{value:.1f}", (value, yi), xytext=(7, 0), textcoords="offset points",
                     va="center", fontsize=8.5)
    ax1.set_xlim(np.floor(acc.min() / 5) * 5 - 2, 101.5)
    ax1.set_yticks(y, df["Phương pháp"])
    ax1.set_ylim(-0.7, len(df) - 0.3)
    ax1.set_xlabel("Accuracy trên 500 câu test (%)")
    ax1.set_title("Độ chính xác")

    times = df["infer_ms_per_q"]
    has_time = times.notna().to_numpy()
    ax2.scatter(times[has_time], y[has_time], c=[c for c, h in zip(colors, has_time) if h], **dot)
    for yi, t in zip(y[has_time], times[has_time]):
        ax2.annotate(_format_ms(t), (t, yi), xytext=(7, 0), textcoords="offset points",
                     va="center", fontsize=8.5)
    ax2.set_xscale("log")
    if has_time.any():
        low, high = times[has_time].min(), times[has_time].max()
        ax2.set_xlim(low / 2.5, 10 ** np.ceil(np.log10(high) + 0.6))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel("ms / câu (thang log; CPU 4 nhân, API tính độ trễ qua mạng)")
    ax2.set_title("Thời gian suy luận")

    for ax in (ax1, ax2):
        ax.tick_params(axis="y", length=0)
        ax.yaxis.grid(True, zorder=0)
        ax.xaxis.grid(True, zorder=0)
        ax.spines["left"].set_visible(False)

    present = [f for f in FAMILIES if f in set(df["Nhóm"])]
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                          markerfacecolor=FAMILY_COLORS[f], markeredgecolor=SURFACE) for f in present]
    fig.legend(handles, present, loc="upper center", ncol=len(present),
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
    save(fig, path)
    return fig


def _format_ms(ms: float) -> str:
    if ms < 1:
        return f"{ms:.2f} ms"
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.1f} s"


def plot_per_class_f1(f1_table: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """Heatmap F1 theo nhãn (hàng = phương pháp, cột = nhãn)."""
    set_style()
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(f1_table) + 1.4))
    values = f1_table[LABELS].to_numpy()
    vmin = max(0.0, np.floor(values.min() * 10) / 10)
    ax.imshow(values, cmap=SEQUENTIAL, vmin=vmin, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            share = (values[i, j] - vmin) / (1 - vmin) if vmin < 1 else 1
            color = SURFACE if share > 0.6 else TEXT_PRIMARY
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color=color)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(f1_table)), f1_table.index)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _cell_gaps(ax, *values.shape)
    ax.set_title("F1 theo từng nhãn trên tập test", pad=24)
    save(fig, path)
    return fig
