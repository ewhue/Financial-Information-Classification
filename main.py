"""
金融信息分类系统 - CLI 主入口

用法:
    python main.py classify  --text "..." --task announcement --method rule
    python main.py batch     --task news --method rule
    python main.py experiment --task announcement
    python main.py visualize --task announcement
"""

import argparse
import sys
import json
from pathlib import Path

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent))

from data.labels import get_labels, get_label_descriptions, TASK_NAMES
from data.preprocessing import load_dataset, split_dataset, get_few_shot_examples
from classifier import RuleBasedClassifier, MLClassifier, LLMClassifier
from evaluation import (
    compute_metrics,
    detailed_report,
    ExperimentRunner,
    analyze_explainability,
)
from visualization import (
    plot_label_distribution,
    plot_confusion_heatmap,
    plot_event_timeline,
    plot_experiment_comparison,
    highlight_key_sentences,
)


def cmd_classify(args):
    """对单条文本进行分类。"""
    print(f"\n🔍 任务: {TASK_NAMES.get(args.task, args.task)}")
    print(f"📝 文本: {args.text[:100]}...")
    print(f"🔧 方法: {args.method}\n")

    clf = _build_classifier(args.method, args.task)
    result = clf.classify(args.text, args.task)

    print(f"  📌 分类: {result.label}")
    print(f"  📊 置信度: {result.confidence}")
    print(f"  💬 理由: {result.reason}")
    print(f"  ⏱️ 耗时: {result.elapsed_ms:.1f}ms")

    # 终端高亮展示
    try:
        highlight_key_sentences(args.text, result.reason, result.label)
    except Exception:
        pass


def cmd_batch(args):
    """批量分类测试集。"""
    print(f"\n📦 批量分类 | 任务: {TASK_NAMES.get(args.task, args.task)} | 方法: {args.method}")

    data = load_dataset(args.task)
    clf = _build_classifier(args.method, args.task)

    texts = [item.get("content", item.get("title", "")) for item in data]
    y_true = [item["label"] for item in data]

    results = clf.batch_classify(texts, args.task)
    y_pred = [r.label for r in results]

    # 输出指标
    metrics = compute_metrics(y_true, y_pred)
    print("\n📊 评估指标:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\n📋 详细报告:")
    print(detailed_report(y_true, y_pred))

    # 可解释性
    report = analyze_explainability(results, texts, y_true)
    print(report)


def cmd_experiment(args):
    """运行多模型对比实验。"""
    print(f"\n🧪 对比实验 | 任务: {TASK_NAMES.get(args.task, args.task)}")

    data = load_dataset(args.task)
    train_data, _, test_data = split_dataset(data, train_ratio=0.7, val_ratio=0.0, test_ratio=0.3)

    runner = ExperimentRunner()

    # 1. 注册规则分类器
    runner.register("rule_based", RuleBasedClassifier())

    # 2. 注册 ML 分类器（需要先训练）
    for model_type in ["svm", "random_forest"]:
        try:
            ml_clf = MLClassifier(model_type=model_type)
            train_texts = [
                item.get("content", item.get("title", "")) for item in train_data
            ]
            train_labels = [item["label"] for item in train_data]
            ml_clf.train(train_texts, train_labels)
            runner.register(f"ml_{model_type}", ml_clf)
        except Exception as e:
            print(f"  ⚠️ {model_type} 训练失败: {e}")

    # 3. 注册 LLM 分类器（如果有 API Key）
    from config.settings import settings
    if settings.has_api_key:
        few_shot_examples = get_few_shot_examples(train_data, n_per_class=2)
        for strategy in ["few_shot", "zero_shot"]:
            try:
                llm_clf = LLMClassifier(
                    strategy=strategy,
                    few_shot_examples=few_shot_examples if strategy == "few_shot" else None,
                )
                runner.register(f"llm_{strategy}", llm_clf)
            except Exception as e:
                print(f"  ⚠️ LLM {strategy} 初始化失败: {e}")
    else:
        print("  ℹ️ 未配置 OPENAI_API_KEY，跳过 LLM 分类器")

    # 运行实验
    exp_results = runner.run(test_data, args.task)

    # 打印对比表
    print("\n" + runner.summary_table())

    # 保存结果
    output_path = Path("output") / f"experiment_{args.task}.json"
    runner.save_results(str(output_path))

    # 生成对比图
    try:
        results_for_plot = []
        for r in exp_results:
            results_for_plot.append({
                "classifier": r.classifier_name,
                "metrics": r.metrics,
            })
        plot_experiment_comparison(results_for_plot, f"experiment_{args.task}.png")
    except Exception as e:
        print(f"  ⚠️ 生成对比图失败: {e}")


def cmd_visualize(args):
    """生成可视化图表。"""
    print(f"\n📊 可视化 | 任务: {TASK_NAMES.get(args.task, args.task)}")

    data = load_dataset(args.task)
    task_name = TASK_NAMES.get(args.task, args.task)

    # 分布图
    plot_label_distribution(data, title=f"{task_name} - 分布", save_name=f"dist_{args.task}.png")

    # 时间线图
    plot_event_timeline(data, title=f"{task_name} - 时间线", save_name=f"timeline_{args.task}.png")

    print("\n✅ 可视化完成！输出目录: output/")


# ══════════════════════════════════════════════════════════════
# 辅助函数
# ══════════════════════════════════════════════════════════════

def _build_classifier(method: str, task_type: str):
    """根据方法名构建分类器。"""
    if method == "rule":
        return RuleBasedClassifier()
    elif method.startswith("ml"):
        model_type = method.replace("ml_", "") if "_" in method else "svm"
        clf = MLClassifier(model_type=model_type)
        # ML 需要先训练
        data = load_dataset(task_type)
        train_data, _, _ = split_dataset(data)
        texts = [item.get("content", item.get("title", "")) for item in train_data]
        labels = [item["label"] for item in train_data]
        clf.train(texts, labels)
        return clf
    elif method.startswith("llm"):
        strategy = method.replace("llm_", "") if "_" in method else "few_shot"
        data = load_dataset(task_type)
        examples = get_few_shot_examples(data, n_per_class=2)
        return LLMClassifier(strategy=strategy, few_shot_examples=examples)
    else:
        raise ValueError(f"不支持的方法: {method}，可选: rule, ml_svm, ml_random_forest, llm_few_shot, llm_zero_shot")


def main():
    parser = argparse.ArgumentParser(
        description="金融信息分类系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # ── classify ──
    p_cls = subparsers.add_parser("classify", help="对单条文本分类")
    p_cls.add_argument("--text", required=True, help="待分类文本")
    p_cls.add_argument("--task", default="announcement", choices=["announcement", "news", "sentiment"])
    p_cls.add_argument("--method", default="rule", help="分类方法: rule, ml_svm, llm_few_shot 等")

    # ── batch ──
    p_bat = subparsers.add_parser("batch", help="批量分类")
    p_bat.add_argument("--task", default="announcement", choices=["announcement", "news", "sentiment"])
    p_bat.add_argument("--method", default="rule", help="分类方法")

    # ── experiment ──
    p_exp = subparsers.add_parser("experiment", help="多模型对比实验")
    p_exp.add_argument("--task", default="announcement", choices=["announcement", "news", "sentiment"])

    # ── visualize ──
    p_vis = subparsers.add_parser("visualize", help="生成可视化图表")
    p_vis.add_argument("--task", default="announcement", choices=["announcement", "news", "sentiment"])

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "classify": cmd_classify,
        "batch": cmd_batch,
        "experiment": cmd_experiment,
        "visualize": cmd_visualize,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
