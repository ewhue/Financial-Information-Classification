# Financial Information Classification System (Few-Shot Prompt)

> 基于 **大语言模型 Few-Shot Prompt** 的金融信息自动分类系统，同时提供规则方法与传统 ML 方法作为 Baseline 进行对比实验。
>
> An automatic financial information classification system based on **LLM Few-Shot Prompting**, with rule-based and traditional ML methods as baselines for comparative experiments.

## ✨ 功能特性

- 🏷️ **三大分类维度**：公告类型（6类）、新闻类型（6类）、情绪分析（3类）
- 🤖 **多种分类方法**：
  - 规则 + 关键词匹配（Baseline）
  - 传统 ML（SVM / Random Forest / XGBoost）
  - LLM Few-Shot / Zero-Shot / Chain-of-Thought
- 📊 **可视化分析**：分类分布图、混淆矩阵热力图、事件时间线
- 🧪 **自动化对比实验**：一键运行多模型对比，输出性能指标表
- 💡 **可解释性**：展示分类理由、关键句高亮

## 📁 项目结构

```
├── config/
│   └── settings.py          # 全局配置（API Key、模型参数）
├── data/
│   ├── labels.py            # 标签体系定义
│   ├── preprocessing.py     # 数据预处理 & 加载
│   └── sample_data.json     # 示例数据集
├── prompts/
│   ├── templates.yaml       # Prompt 模板（Few-Shot/Zero-Shot/CoT）
│   └── manager.py           # Prompt 管理器
├── classifier.py            # 分类器（规则/ML/LLM）
├── evaluation.py            # 评估指标 & 实验 Runner
├── visualization.py         # 可视化图表
├── main.py                  # CLI 主入口
├── requirements.txt         # 依赖列表
└── README.md
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量（可选，用于 LLM 分类）

```bash
cp .env.example .env
# 编辑 .env 填入你的 OpenAI API Key
```

### 3. 使用

```bash
# 单条文本分类（规则方法）
python main.py classify --text "某公司发布2024年年度报告，营收同比增长15%" --task announcement --method rule

# 批量分类并查看评估指标
python main.py batch --task news --method rule

# 运行多模型对比实验
python main.py experiment --task announcement

# 生成可视化图表
python main.py visualize --task announcement
```

## 📊 分类方法

| 方法 | 参数值 | 说明 |
|------|--------|------|
| 规则匹配 | `rule` | 基于关键词匹配，无需训练 |
| SVM | `ml_svm` | TF-IDF + 支持向量机 |
| 随机森林 | `ml_random_forest` | TF-IDF + 随机森林 |
| LLM Few-Shot | `llm_few_shot` | 大模型 + 少量示例引导 |
| LLM Zero-Shot | `llm_zero_shot` | 大模型 + 零样本分类 |

## 📈 评估指标

- **Accuracy** — 整体准确率
- **Precision / Recall / F1** — 分类精度指标（macro / weighted）
- **混淆矩阵** — 类别间的预测错误分布
- **可解释性报告** — 错误预测案例的详细分析

## 🛠️ 技术栈

- **NLP**: jieba 分词 / OpenAI API
- **ML**: scikit-learn / XGBoost
- **可视化**: matplotlib / seaborn / rich
- **配置**: python-dotenv / PyYAML
