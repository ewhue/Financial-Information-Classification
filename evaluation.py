"""
评估模块 - 指标计算、实验对比、可解释性分析。
"""

import time
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report as sk_report,
    confusion_matrix,
)

from classifier import BaseClassifier, ClassificationResult


# ══════════════════════════════════════════════════════════════
# 评估指标
# ══════════════════════════════════════════════════════════════

def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    """计算分类评估指标。"""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def detailed_report(y_true: List[str], y_pred: List[str]) -> str:
    """生成每类详细的分类报告（文本格式）。"""
    return sk_report(y_true, y_pred, zero_division=0)


def get_confusion_matrix(
    y_true: List[str], y_pred: List[str], labels: List[str] = None
) -> Dict[str, Any]:
    """返回混淆矩阵数据。"""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": cm.tolist()}


# ══════════════════════════════════════════════════════════════
# 实验 Runner
# ══════════════════════════════════════════════════════════════

@dataclass
class ExperimentResult:
    """单次实验的结果。"""
    classifier_name: str
    task_type: str
    metrics: Dict[str, float]
    predictions: List[Dict[str, Any]]
    elapsed_seconds: float
    confusion: Optional[Dict[str, Any]] = None


class ExperimentRunner:
    """多模型对比实验管理器。"""

    def __init__(self):
        self.classifiers: Dict[str, BaseClassifier] = {}
        self.results: List[ExperimentResult] = []

    def register(self, name: str, classifier: BaseClassifier):
        """注册分类器。"""
        self.classifiers[name] = classifier

    def run(
        self,
        test_data: List[Dict[str, Any]],
        task_type: str,
        text_field: str = "content",
    ) -> List[ExperimentResult]:
        """在测试集上运行所有已注册的分类器。"""
        results = []
        texts = [item.get(text_field, item.get("title", "")) for item in test_data]
        y_true = [item["label"] for item in test_data]

        for name, clf in self.classifiers.items():
            print(f"\n⏳ 运行分类器: {name} ...")
            t0 = time.time()

            preds: List[ClassificationResult] = clf.batch_classify(texts, task_type)
            y_pred = [p.label for p in preds]

            elapsed = time.time() - t0
            metrics = compute_metrics(y_true, y_pred)
            cm = get_confusion_matrix(y_true, y_pred)

            result = ExperimentResult(
                classifier_name=name,
                task_type=task_type,
                metrics=metrics,
                predictions=[p.to_dict() for p in preds],
                elapsed_seconds=round(elapsed, 3),
                confusion=cm,
            )
            results.append(result)
            self.results.append(result)

            print(f"  ✅ {name} 完成 | Accuracy: {metrics['accuracy']} | F1: {metrics['f1_macro']}")

        return results

    def summary_table(self) -> str:
        """生成实验结果对比表格（文本格式)。"""
        if not self.results:
            return "暂无实验结果。"

        header = f"{'分类器':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1(macro)':>10} {'耗时(s)':>10}"
        sep = "-" * len(header)
        lines = [header, sep]

        for r in self.results:
            m = r.metrics
            lines.append(
                f"{r.classifier_name:<20} {m['accuracy']:>10.4f} "
                f"{m['precision_macro']:>10.4f} {m['recall_macro']:>10.4f} "
                f"{m['f1_macro']:>10.4f} {r.elapsed_seconds:>10.3f}"
            )

        return "\n".join(lines)

    def save_results(self, output_path: str):
        """将实验结果保存为 JSON 文件。"""
        data = []
        for r in self.results:
            data.append({
                "classifier": r.classifier_name,
                "task_type": r.task_type,
                "metrics": r.metrics,
                "elapsed_seconds": r.elapsed_seconds,
                "confusion": r.confusion,
            })

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"📄 实验结果已保存到: {path}")


# ══════════════════════════════════════════════════════════════
# 可解释性分析
# ══════════════════════════════════════════════════════════════

def analyze_explainability(
    results: List[ClassificationResult],
    texts: List[str],
    y_true: List[str],
) -> str:
    """
    生成可解释性分析报告。
    展示每条预测的理由，以及正确/错误预测的统计。
    """
    lines = ["=" * 60, "可解释性分析报告", "=" * 60, ""]

    correct, wrong = 0, 0
    wrong_cases = []

    for i, (res, text, true_label) in enumerate(zip(results, texts, y_true)):
        is_correct = res.label == true_label
        if is_correct:
            correct += 1
        else:
            wrong += 1
            wrong_cases.append((i, text, true_label, res))

    total = correct + wrong
    lines.append(f"总计: {total} 条 | 正确: {correct} | 错误: {wrong}")
    lines.append(f"准确率: {correct / total:.2%}" if total > 0 else "准确率: N/A")
    lines.append("")

    if wrong_cases:
        lines.append("─" * 60)
        lines.append("错误预测详情：")
        lines.append("─" * 60)
        for idx, text, true_label, res in wrong_cases[:10]:  # 最多展示10条
            lines.append(f"\n[#{idx + 1}]")
            lines.append(f"  文本: {text[:80]}...")
            lines.append(f"  真实: {true_label} → 预测: {res.label}")
            lines.append(f"  理由: {res.reason}")
            lines.append(f"  置信度: {res.confidence}")

    return "\n".join(lines)
