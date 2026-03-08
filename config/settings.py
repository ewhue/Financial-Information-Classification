"""全局配置模块 - 管理 API 密钥、模型参数与项目路径。"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    """全局配置数据类。"""

    # ── OpenAI API ──────────────────────────────────────────
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "gpt-4")
    )

    # ── 模型参数 ────────────────────────────────────────────
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.1"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS", "512"))
    )

    # ── 路径 ────────────────────────────────────────────────
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    prompts_dir: Path = PROJECT_ROOT / "prompts" / "templates"
    output_dir: Path = PROJECT_ROOT / "output"

    # ── 实验参数 ────────────────────────────────────────────
    few_shot_n: int = 3  # 默认每类 few-shot 示例数
    random_seed: int = 42
    test_ratio: float = 0.2
    val_ratio: float = 0.1

    def __post_init__(self):
        """确保输出目录存在。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_api_key(self) -> bool:
        """检查是否配置了有效的 API Key。"""
        return bool(self.openai_api_key) and self.openai_api_key != "sk-your-api-key-here"


# 单例
settings = Settings()
