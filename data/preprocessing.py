"""数据预处理模块 - 文本清洗、分词、标准化。"""

import re
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict
import random

import jieba


# ══════════════════════════════════════════════════════════════
# 文本清洗
# ══════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """去除 HTML 标签、特殊字符、多余空白。"""
    # 去除 HTML 标签
    text = re.sub(r"<[^>]+>", "", text)
    # 去除 URL
    text = re.sub(r"https?://\S+", "", text)
    # 去除多余空白（保留单个空格）
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ══════════════════════════════════════════════════════════════
# 分词
# ══════════════════════════════════════════════════════════════

# 添加金融领域自定义词汇
_FINANCE_WORDS = [
    "净利润", "营业收入", "毛利率", "存款准备金率",
    "股东大会", "董事会", "监事会", "控股股东",
    "大宗交易", "股权转让", "增减持", "资产收购",
    "分红配股", "现金红利", "转增股",
    "利好", "利空", "涨停", "跌停",
    "北向资金", "融资融券", "沪深300", "创业板指",
    "全固态电池", "新能源汽车", "数字人民币",
]

for word in _FINANCE_WORDS:
    jieba.add_word(word)


def tokenize(text: str) -> List[str]:
    """使用 jieba 对中文文本分词。"""
    return list(jieba.cut(text))


def tokenize_for_ml(text: str) -> str:
    """分词后用空格连接，适用于 TF-IDF 等特征提取。"""
    words = jieba.cut(text)
    return " ".join(words)


# ══════════════════════════════════════════════════════════════
# 文本标准化
# ══════════════════════════════════════════════════════════════

def normalize_text(text: str) -> str:
    """标准化处理：统一日期格式、数字归一化等。"""
    # 统一中文标点
    text = text.replace("，", "，").replace("。", "。")
    # 将全角数字转为半角
    result = []
    for ch in text:
        code = ord(ch)
        if 0xFF10 <= code <= 0xFF19:  # ０-９
            result.append(chr(code - 0xFEE0))
        else:
            result.append(ch)
    return "".join(result)


# ══════════════════════════════════════════════════════════════
# 预处理管线
# ══════════════════════════════════════════════════════════════

def preprocess_pipeline(text: str) -> str:
    """完整的预处理管线：清洗 → 标准化。"""
    text = clean_text(text)
    text = normalize_text(text)
    return text


# ══════════════════════════════════════════════════════════════
# 数据加载与划分
# ══════════════════════════════════════════════════════════════

def load_dataset(task_type: str, data_path: str = None) -> List[Dict[str, Any]]:
    """
    加载指定任务类型的数据集。

    Args:
        task_type: 任务类型 (announcement / news / sentiment)
        data_path: 数据文件路径，默认使用 data/sample_data.json
    """
    if data_path is None:
        data_path = Path(__file__).parent / "sample_data.json"
    else:
        data_path = Path(data_path)

    with open(data_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    if task_type not in all_data:
        raise ValueError(f"未知任务类型: {task_type}，可选: {list(all_data.keys())}")

    # 预处理每条文本
    samples = all_data[task_type]
    for sample in samples:
        text_field = "content" if "content" in sample else "title"
        sample["processed_text"] = preprocess_pipeline(sample[text_field])

    return samples


def split_dataset(
    data: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    按比例分层采样划分数据集。

    返回 (train, val, test) 三元组。
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    random.seed(seed)

    # 按标签分组
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for item in data:
        groups[item["label"]].append(item)

    train, val, test = [], [], []

    for label, items in groups.items():
        random.shuffle(items)
        n = len(items)
        n_train = max(1, int(n * train_ratio))
        n_val = max(0, int(n * val_ratio))

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    return train, val, test


def get_few_shot_examples(
    data: List[Dict], n_per_class: int = 2
) -> List[Dict]:
    """从数据中按每类取 n 条作为 few-shot 示例。"""
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for item in data:
        groups[item["label"]].append(item)

    examples = []
    for label, items in groups.items():
        examples.extend(items[:n_per_class])

    return examples
