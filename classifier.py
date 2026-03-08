"""
分类器模块 - 规则Baseline / 传统ML / LLM 三种分类方法。

提供统一接口：
    classify(text, task_type) -> dict
    batch_classify(texts, task_type) -> list[dict]
"""

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from data.labels import get_labels, get_label_descriptions


# ══════════════════════════════════════════════════════════════
# 分类结果数据类
# ══════════════════════════════════════════════════════════════

@dataclass
class ClassificationResult:
    """单条文本的分类结果。"""
    label: str
    confidence: float = 0.0
    reason: str = ""
    method: str = ""
    elapsed_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════════════════════
# 抽象基类
# ══════════════════════════════════════════════════════════════

class BaseClassifier(ABC):
    """分类器统一接口。"""

    name: str = "base"

    @abstractmethod
    def classify(self, text: str, task_type: str) -> ClassificationResult:
        ...

    def batch_classify(
        self, texts: List[str], task_type: str
    ) -> List[ClassificationResult]:
        """默认逐条分类，子类可覆写以优化批量性能。"""
        return [self.classify(t, task_type) for t in texts]


# ══════════════════════════════════════════════════════════════
# 1️⃣ 规则 + 关键词分类器 (Baseline)
# ══════════════════════════════════════════════════════════════

# 每个类别对应的关键词集合及权重
_KEYWORD_RULES: Dict[str, Dict[str, List[str]]] = {
    "announcement": {
        "财报": ["年报", "半年报", "季报", "营业收入", "净利润", "毛利率", "营收", "财务"],
        "股东大会": ["股东大会", "审议", "议案", "投票", "决议", "表决"],
        "交易行为": ["增持", "减持", "收购", "转让", "大宗交易", "股权", "交易对价"],
        "分红配股": ["分红", "派发", "现金红利", "转增", "配股", "送股", "除权除息"],
        "人事变动": ["辞职", "任免", "聘任", "董事", "总经理", "高管", "换届"],
        "其他公告": ["停牌", "复牌", "风险提示", "更正", "监管", "警示函"],
    },
    "news": {
        "政策法规": ["央行", "证监会", "监管", "政策", "法规", "准备金率", "管理办法"],
        "市场动态": ["指数", "上涨", "下跌", "成交额", "涨跌", "大盘", "A股", "港股", "北向资金"],
        "公司新闻": ["发布", "合作", "战略", "IPO", "量产", "路线图", "签署"],
        "宏观经济": ["GDP", "CPI", "PPI", "PMI", "货币政策", "财政政策", "政府工作报告"],
        "行业分析": ["行业", "报告", "分析", "渗透率", "趋势", "产业链", "深度"],
        "其他新闻": ["美联储", "利率", "数字人民币", "试点", "国际"],
    },
    "sentiment": {
        "利好": ["增长", "强势", "突破", "利好", "加仓", "看好", "yyds", "格局"],
        "利空": ["下滑", "差", "利空", "踩雷", "割", "减持", "问题", "不善"],
        "中性": ["观望", "观察", "符合预期", "走一步", "不好说", "影响不大"],
    },
}


class RuleBasedClassifier(BaseClassifier):
    """基于关键词匹配的分类器。"""

    name = "rule_based"

    def classify(self, text: str, task_type: str) -> ClassificationResult:
        t0 = time.time()
        rules = _KEYWORD_RULES.get(task_type, {})
        labels = get_labels(task_type)

        scores: Dict[str, int] = {label: 0 for label in labels}
        for label, keywords in rules.items():
            for kw in keywords:
                if kw in text:
                    scores[label] += 1

        total = sum(scores.values())
        best_label = max(scores, key=scores.get)
        confidence = scores[best_label] / total if total > 0 else 0.0

        # 未命中任何关键词时，返回最后一个标签（"其他"类）
        if total == 0:
            best_label = labels[-1]
            confidence = 0.1

        matched_kw = [
            kw for kw in rules.get(best_label, []) if kw in text
        ]

        elapsed = (time.time() - t0) * 1000
        return ClassificationResult(
            label=best_label,
            confidence=round(confidence, 3),
            reason=f"匹配关键词: {', '.join(matched_kw)}" if matched_kw else "未匹配到明确关键词",
            method=self.name,
            elapsed_ms=round(elapsed, 2),
        )


# ══════════════════════════════════════════════════════════════
# 2️⃣ 传统 ML 分类器 (SVM / RandomForest / XGBoost)
# ══════════════════════════════════════════════════════════════

class MLClassifier(BaseClassifier):
    """基于 TF-IDF + 传统 ML 模型的分类器。"""

    name = "ml"

    def __init__(self, model_type: str = "svm"):
        """
        Args:
            model_type: svm / random_forest / xgboost
        """
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self.label_list: List[str] = []
        self._is_trained = False

    def train(self, texts: List[str], labels: List[str]):
        """使用训练数据拟合模型。"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from data.preprocessing import tokenize_for_ml

        # 分词
        tokenized = [tokenize_for_ml(t) for t in texts]

        # TF-IDF 特征
        self.vectorizer = TfidfVectorizer(max_features=5000)
        X = self.vectorizer.fit_transform(tokenized)

        # 标签编码
        self.label_list = sorted(set(labels))
        label_map = {l: i for i, l in enumerate(self.label_list)}
        y = [label_map[l] for l in labels]

        # 选择模型
        if self.model_type == "svm":
            from sklearn.svm import SVC
            self.model = SVC(kernel="linear", probability=True, random_state=42)
        elif self.model_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.model_type == "xgboost":
            from xgboost import XGBClassifier
            self.model = XGBClassifier(
                n_estimators=100, max_depth=6, random_state=42,
                eval_metric="mlogloss", use_label_encoder=False,
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        self.model.fit(X, y)
        self._is_trained = True

    def classify(self, text: str, task_type: str = "") -> ClassificationResult:
        if not self._is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train() 方法")

        from data.preprocessing import tokenize_for_ml

        t0 = time.time()
        tokenized = tokenize_for_ml(text)
        X = self.vectorizer.transform([tokenized])

        pred_idx = self.model.predict(X)[0]
        label = self.label_list[pred_idx]

        # 置信度
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
            confidence = float(max(proba))
        else:
            confidence = 0.5

        elapsed = (time.time() - t0) * 1000
        return ClassificationResult(
            label=label,
            confidence=round(confidence, 3),
            reason=f"基于 TF-IDF + {self.model_type} 模型预测",
            method=f"ml_{self.model_type}",
            elapsed_ms=round(elapsed, 2),
        )


# ══════════════════════════════════════════════════════════════
# 3️⃣ LLM 分类器 (Few-Shot / Zero-Shot / CoT)
# ══════════════════════════════════════════════════════════════

class LLMClassifier(BaseClassifier):
    """基于大语言模型的分类器。"""

    name = "llm"

    def __init__(
        self,
        strategy: str = "few_shot",
        few_shot_examples: Optional[List[Dict]] = None,
    ):
        """
        Args:
            strategy: few_shot / zero_shot / chain_of_thought
            few_shot_examples: few-shot 策略所需的示例数据
        """
        from config.settings import settings
        from prompts.manager import PromptManager

        self.strategy = strategy
        self.few_shot_examples = few_shot_examples or []
        self.settings = settings
        self.prompt_manager = PromptManager()

    def classify(self, text: str, task_type: str) -> ClassificationResult:
        t0 = time.time()

        labels = get_labels(task_type)
        label_desc = get_label_descriptions(task_type)

        # 构建消息
        msg_kwargs = {"strategy": self.strategy, "text": text}

        if self.strategy == "few_shot":
            msg_kwargs["categories"] = labels
            msg_kwargs["examples"] = self.few_shot_examples
        elif self.strategy == "zero_shot":
            msg_kwargs["categories_with_desc"] = label_desc
        elif self.strategy == "chain_of_thought":
            msg_kwargs["categories"] = labels

        messages = self.prompt_manager.build_messages(**msg_kwargs)

        # 调用 LLM
        result = self._call_llm(messages)
        elapsed = (time.time() - t0) * 1000

        result.method = f"llm_{self.strategy}"
        result.elapsed_ms = round(elapsed, 2)

        # 验证标签是否有效
        if result.label not in labels:
            result.metadata["original_label"] = result.label
            result.label = labels[-1]  # fallback 到"其他"
            result.confidence *= 0.5

        return result

    def _call_llm(self, messages: List[Dict[str, str]]) -> ClassificationResult:
        """调用 OpenAI 兼容 API。"""
        from openai import OpenAI

        client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
        )

        try:
            response = client.chat.completions.create(
                model=self.settings.default_model,
                messages=messages,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
            )
            content = response.choices[0].message.content.strip()
            return self._parse_response(content)
        except Exception as e:
            return ClassificationResult(
                label="未知",
                confidence=0.0,
                reason=f"API 调用失败: {str(e)}",
                metadata={"error": str(e)},
            )

    @staticmethod
    def _parse_response(content: str) -> ClassificationResult:
        """解析 LLM 返回的 JSON 结果。"""
        # 尝试从 markdown 代码块中提取 JSON
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接解析整段文本中的 JSON
            json_match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
            json_str = json_match.group(0) if json_match else None

        if json_str:
            try:
                data = json.loads(json_str)
                return ClassificationResult(
                    label=data.get("label", "未知"),
                    confidence=float(data.get("confidence", 0.0)),
                    reason=data.get("reason", ""),
                )
            except json.JSONDecodeError:
                pass

        # 解析失败时的兜底
        return ClassificationResult(
            label="未知",
            confidence=0.0,
            reason="无法解析模型返回结果",
            metadata={"raw_response": content},
        )
