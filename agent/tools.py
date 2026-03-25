# agent/tools.py
"""
工具模块
"""

from typing import Any, Dict, List
from dataclasses import dataclass


# ==================== 工具结果 ====================

@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    message: str
    data: Any = None
    
    def __str__(self) -> str:
        if self.data:
            return f"{self.message}\n{self.data}"
        return self.message


# ==================== 工具 Schema ====================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_emails",
            "description": "搜索邮件。根据关键词搜索邮件标题或内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "发送邮件给指定收件人。",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient_email": {"type": "string", "description": "收件人邮箱地址"},
                    "subject": {"type": "string", "description": "邮件主题（可选）"},
                    "body": {"type": "string", "description": "邮件正文（可选）"}
                },
                "required": ["recipient_email"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compose_email",
            "description": "撰写邮件。根据用户意图生成邮件内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "description": "写信目的/内容描述"},
                    "recipient": {"type": "string", "description": "收件人姓名或邮箱"},
                    "recipient_type": {"type": "string", "description": "收件人类型（老板/同事/客户/朋友等）"},
                    "tone": {"type": "string", "description": "语气风格（正式/随意/亲切等）"}
                },
                "required": ["intent", "recipient"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_statistics",
            "description": "获取邮件统计信息。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "delete_email",
            "description": "删除邮件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词或邮件ID"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "modify_email",
            "description": "修改待发送的邮件草稿。",
            "parameters": {
                "type": "object",
                "properties": {
                    "modification": {"type": "string", "description": "修改意见"}
                },
                "required": ["modification"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "view_email",
            "description": "查看指定邮件ID的详细内容（主题、正文、发件人/收件人、时间）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {"type": "integer", "description": "邮件ID"}
                },
                "required": ["email_id"]
            }
        }
    },
]


# ==================== 创建工具列表 ====================

def create_email_tools(user_id: int, username: str = "用户", pending_email: Dict = None) -> List[Dict]:
    """创建工具配置"""
    return TOOL_SCHEMAS
