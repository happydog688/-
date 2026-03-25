# email_agent.py
"""
邮件 Agent 模块入口

兼容层：导出 agent 包中的主要类和函数
"""

# 从新的 agent 包导入
from agent import (
    # Agent
    EmailAgent,
    AgentService,
    # Memory
    AgentMemory,
    ConversationMemory,
    # Config
    LLMConfig,
    get_llm,
    get_embeddings,
    # Prompts
    SYSTEM_PROMPT,
    # Tools
    TOOL_SCHEMAS,
    create_email_tools,
    # Chains
    EmailChain,
)

# 导出结果类
from agent.agent import AgentResult

# 向后兼容
__all__ = [
    'EmailAgent',
    'AgentService',
    'AgentResult',
    'AgentMemory',
    'ConversationMemory',
    'LLMConfig',
    'get_llm',
    'get_embeddings',
    'SYSTEM_PROMPT',
    'TOOL_SCHEMAS',
    'create_email_tools',
    'EmailChain',
]
