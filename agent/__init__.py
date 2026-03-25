# agent/__init__.py
"""
LangChain Agent 模块

架构组成：
- config: 模型和配置
- prompts: 提示词模板
- tools: 工具定义
- memory: 对话记忆
- chains: 处理链
- retrievers: 检索器（RAG）
- agent: Agent 主逻辑
"""

from agent.config import LLMConfig, get_llm, get_embeddings
from agent.prompts import (
    SYSTEM_PROMPT,
    EMAIL_COMPOSE_PROMPT,
    EMAIL_MODIFY_PROMPT,
)
from agent.tools import TOOL_SCHEMAS, create_email_tools, ToolResult
from agent.memory import AgentMemory, ConversationMemory
from agent.chains import EmailChain, IntentChain
from agent.agent import EmailAgent, AgentService

__all__ = [
    # Config
    'LLMConfig',
    'get_llm',
    'get_embeddings',
    # Prompts
    'SYSTEM_PROMPT',
    'EMAIL_COMPOSE_PROMPT',
    'EMAIL_MODIFY_PROMPT',
    # Tools
    'TOOL_SCHEMAS',
    'ToolResult',
    'create_email_tools',
    # Memory
    'AgentMemory',
    'ConversationMemory',
    # Chains
    'EmailChain',
    'IntentChain',
    # Agent
    'EmailAgent',
    'AgentService',
]
