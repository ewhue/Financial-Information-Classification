"""Prompt 管理器 - 加载模板、填充变量、构建消息。"""

from pathlib import Path
from typing import List, Dict, Any, Optional

import yaml


class PromptManager:
    """管理 Prompt 模板的加载与渲染。"""

    def __init__(self, template_path: str = None):
        if template_path is None:
            template_path = Path(__file__).parent / "templates.yaml"
        else:
            template_path = Path(template_path)

        with open(template_path, "r", encoding="utf-8") as f:
            self.templates = yaml.safe_load(f)

    @property
    def available_strategies(self) -> List[str]:
        """可用的 Prompt 策略列表。"""
        return list(self.templates.keys())

    # ────────────────────────────────────────────────────────
    # 示例格式化
    # ────────────────────────────────────────────────────────

    @staticmethod
    def format_examples(examples: List[Dict[str, Any]]) -> str:
        """将 few-shot 示例列表格式化为可读文本。"""
        lines = []
        for i, ex in enumerate(examples, 1):
            text = ex.get("content", ex.get("title", ""))
            label = ex["label"]
            lines.append(f"示例 {i}：")
            lines.append(f"  文本：{text}")
            lines.append(f"  分类：{label}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def format_categories(labels: List[str]) -> str:
        """将标签列表格式化为编号列表。"""
        return "\n".join(f"- {label}" for label in labels)

    @staticmethod
    def format_categories_with_desc(label_desc: Dict[str, str]) -> str:
        """将标签-描述映射格式化为详细列表。"""
        lines = []
        for label, desc in label_desc.items():
            lines.append(f"- **{label}**：{desc}")
        return "\n".join(lines)

    # ────────────────────────────────────────────────────────
    # 消息构建
    # ────────────────────────────────────────────────────────

    def build_messages(
        self,
        strategy: str,
        text: str,
        categories: Optional[List[str]] = None,
        categories_with_desc: Optional[Dict[str, str]] = None,
        examples: Optional[List[Dict]] = None,
    ) -> List[Dict[str, str]]:
        """
        根据策略构建 OpenAI messages 格式。

        Args:
            strategy: 策略名称 (few_shot / zero_shot / chain_of_thought)
            text: 待分类文本
            categories: 标签列表
            categories_with_desc: 标签-描述映射（zero_shot 使用）
            examples: few-shot 示例列表

        Returns:
            [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        """
        if strategy not in self.templates:
            raise ValueError(
                f"未知策略: {strategy}，可选: {self.available_strategies}"
            )

        tmpl = self.templates[strategy]
        system_msg = tmpl["system_message"].strip()
        user_tmpl = tmpl["user_template"]

        # 填充变量
        fmt_kwargs = {"text": text}

        if categories is not None:
            fmt_kwargs["categories"] = self.format_categories(categories)

        if categories_with_desc is not None:
            fmt_kwargs["categories_with_desc"] = self.format_categories_with_desc(
                categories_with_desc
            )

        if examples is not None:
            fmt_kwargs["examples"] = self.format_examples(examples)

        user_msg = user_tmpl.format(**fmt_kwargs).strip()

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
