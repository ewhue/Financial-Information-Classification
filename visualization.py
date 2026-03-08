"""
可视化模块 - 分类分布、混淆矩阵、时间线、关键句高亮。
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 统一配色
COLORS = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948"]

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# 分类分布柱状图
# ══════════════════════════════════════════════════════════════

def plot_label_distribution(
    data: List[Dict],
    title: str = "分类分布",
    save_name: str = "label_distribution.png",
):
    """绘制各类别样本数量的柱状图。"""
    labels = [item["label"] for item in data]
    counter = Counter(labels)

    sorted_items = counter.most_common()
    categories = [x[0] for x in sorted_items]
    counts = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(categories, counts, color=COLORS[: len(categories)], edgecolor="white")

    # 在柱状图上方显示数值
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(count),
            ha="center", va="bottom", fontsize=12, fontweight="bold",
        )

    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("类别", fontsize=12)
    ax.set_ylabel("数量", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / save_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 分布图已保存: {path}")
    return str(path)


# ══════════════════════════════════════════════════════════════
# 混淆矩阵热力图
# ══════════════════════════════════════════════════════════════

def plot_confusion_heatmap(
    confusion_data: Dict[str, Any],
    title: str = "混淆矩阵",
    save_name: str = "confusion_matrix.png",
):
    """绘制混淆矩阵热力图。"""
    labels = confusion_data["labels"]
    matrix = np.array(confusion_data["matrix"])

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
    )

    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("预测标签", fontsize=12)
    ax.set_ylabel("真实标签", fontsize=12)

    plt.tight_layout()
    path = OUTPUT_DIR / save_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 混淆矩阵已保存: {path}")
    return str(path)


# ══════════════════════════════════════════════════════════════
# 时间序列分析图
# ══════════════════════════════════════════════════════════════

def plot_event_timeline(
    data: List[Dict],
    title: str = "事件时间线",
    save_name: str = "event_timeline.png",
):
    """绘制事件按日期和类别的分布图。"""
    from collections import defaultdict
    from datetime import datetime

    # 按日期和类别聚合
    date_label_count = defaultdict(lambda: Counter())
    for item in data:
        date_str = item.get("date", "")
        if date_str:
            date_label_count[date_str][item["label"]] += 1

    if not date_label_count:
        print("⚠️ 数据中无日期字段，跳过时间线图")
        return None

    # 排序日期
    sorted_dates = sorted(date_label_count.keys())
    all_labels = sorted(set(l for c in date_label_count.values() for l in c))

    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(sorted_dates))
    bottom = np.zeros(len(sorted_dates))

    for i, label in enumerate(all_labels):
        values = [date_label_count[d].get(label, 0) for d in sorted_dates]
        ax.bar(
            x, values, bottom=bottom,
            label=label, color=COLORS[i % len(COLORS)],
            edgecolor="white", width=0.6,
        )
        bottom += np.array(values)

    ax.set_xticks(list(x))
    ax.set_xticklabels(sorted_dates, rotation=45, ha="right", fontsize=9)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("事件数量", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / save_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 时间线图已保存: {path}")
    return str(path)


# ══════════════════════════════════════════════════════════════
# 实验对比图
# ══════════════════════════════════════════════════════════════

def plot_experiment_comparison(
    results: List[Dict[str, Any]],
    save_name: str = "experiment_comparison.png",
):
    """绘制多分类器的指标对比柱状图。"""
    names = [r["classifier"] for r in results]
    metrics_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1"]

    x = np.arange(len(names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (key, ml) in enumerate(zip(metrics_keys, metric_labels)):
        values = [r["metrics"][key] for r in results]
        bars = ax.bar(x + i * width, values, width, label=ml, color=COLORS[i])
        # 在每个柱子上方标注数值
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("分类器性能对比", fontsize=16, fontweight="bold", pad=15)
    ax.set_ylabel("得分", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / save_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 对比图已保存: {path}")
    return str(path)


# ══════════════════════════════════════════════════════════════
# 关键句高亮（终端输出）
# ══════════════════════════════════════════════════════════════

def highlight_key_sentences(text: str, reason: str, label: str):
    """在终端用 rich 高亮展示分类结果与关键句。"""
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()

    # 从 reason 中提取关键词并在文本中高亮
    highlighted = Text(text)

    # 尝试提取关键词（从 reason 中查找中文词）
    import re
    keywords = re.findall(r"[\u4e00-\u9fff]{2,}", reason)
    for kw in keywords:
        start = 0
        while True:
            idx = text.find(kw, start)
            if idx == -1:
                break
            highlighted.stylize("bold yellow", idx, idx + len(kw))
            start = idx + len(kw)

    # 根据标签选择颜色
    label_colors = {"利好": "green", "利空": "red", "中性": "yellow"}
    border_color = label_colors.get(label, "blue")

    panel = Panel(
        highlighted,
        title=f"[bold]分类结果: {label}[/bold]",
        subtitle=f"[dim]{reason}[/dim]",
        border_style=border_color,
        padding=(1, 2),
    )
    console.print(panel)
