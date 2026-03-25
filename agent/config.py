# agent/config.py
"""
配置模块 - 简化版

使用项目中已有的 AIResponse 来获取 LLM
"""

import os
from typing import Optional, Any
from dataclasses import dataclass

# 尝试加载环境变量
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class LLMConfig:
    """LLM 配置"""
    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    base_url: str = os.getenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")
    model_name: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    temperature: float = 0.7


# LLM 实例缓存
_llm_instance: Any = None


def get_llm():
    """获取 LLM 实例"""
    global _llm_instance
    if _llm_instance is None:
        from ai_response import AIResponse
        _llm_instance = AIResponse().llm
    return _llm_instance


def get_embeddings():
    """获取 Embeddings（暂未使用）"""
    return None


def reset_instances():
    """重置实例"""
    global _llm_instance
    _llm_instance = None
