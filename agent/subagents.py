"""
agent/subagents.py

实现两个子 Agent：ComposeSubAgent（负责撰写/修改/发送）
和 MailOpsSubAgent（负责检索/查看/删除/统计）。
"""
from typing import Dict, Any, List, Optional
import re

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.chains import ChainResult

class BaseSubAgent:
    def __init__(self, user_id: int, memory, chain, tools_executor):
        self.user_id = user_id
        self.memory = memory
        self.chain = chain
        # tools_executor 是一个调用外部工具的函数：execute_tool(name, user_id, **kwargs)
        self.tools_executor = tools_executor

    def handles(self, tool_name: str) -> bool:
        return False

    def execute(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError()


class ComposeSubAgent(BaseSubAgent):
    """负责撰写、修改和发送邮件相关操作"""
    def handles(self, tool_name: str) -> bool:
        return tool_name in ("compose_email", "modify_email", "send_email")

    def execute(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "compose_email":
            intent = args.get("intent", "")
            recipient = args.get("recipient", "")
            recipient_type = args.get("recipient_type", "同事")
            tone = args.get("tone", "正式")
            result: ChainResult = self.chain.compose_chain.invoke(intent, recipient, recipient_type, tone)
            if result.success:
                self.memory.set_pending_email(draft=result.data.get("draft", ""),
                                              subject=self._extract_subject(result.data.get("draft", "")))
            return {"success": result.success, "draft": getattr(result, 'output', '')}

        if tool_name == "modify_email":
            modification = args.get("modification", "")
            pending = self.memory.get_pending_email() or {}
            original_draft = pending.get("draft", "")
            if not original_draft:
                return {"success": False, "message": "没有可修改的邮件草稿，请先生成一封邮件。"}
            if not modification:
                return {"success": False, "message": "需要修改意见。"}

            result: ChainResult = self.chain.modify_chain.invoke(original_draft, modification)
            if result.success:
                new_draft = result.data.get("draft", "") if result.data else getattr(result, 'output', '')
                self.memory.set_pending_email(draft=new_draft, subject=self._extract_subject(new_draft))
            return {"success": result.success, "draft": getattr(result, 'output', '')}

        if tool_name == "send_email":
            recipient_email = args.get("recipient_email", "")
            pending = self.memory.get_pending_email()
            subject = args.get("subject") or (pending.get("subject", "") if pending else "")
            body = args.get("body") or (pending.get("draft", "") if pending else "")
            if not recipient_email:
                return {"success": False, "message": "需要收件人邮箱"}
            result = self.tools_executor("send_email", self.user_id, recipient_email=recipient_email, subject=subject, body=body)
            if result.get("success"):
                self.memory.clear_pending_email()
                return {"success": True, "recipient": recipient_email}
            return {"success": False, "message": result.get("error", "发送失败")}

        return {"success": False, "message": f"ComposeSubAgent 不支持工具：{tool_name}"}

    def _extract_subject(self, draft: str) -> str:
        match = re.search(r'【主题】(.+?)(?:\n|$)', draft)
        return match.group(1).strip() if match else "无主题"


class MailOpsSubAgent(BaseSubAgent):
    """负责检索、查看、删除和统计"""
    def handles(self, tool_name: str) -> bool:
        return tool_name in ("search_emails", "view_email", "delete_email", "get_statistics")

    def execute(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "search_emails":
            result = self.tools_executor("search_emails", self.user_id, query=args.get("query", ""))
            if result.get("success") and result.get("data"):
                emails = result.get("data", [])
                return {"success": True, "count": len(emails), "emails": [{"id": e["eid"], "title": e["title"]} for e in emails[:5]]}
            return {"success": True, "count": 0}

        if tool_name == "view_email":
            email_id = args.get("email_id") or args.get("eid")
            if not email_id:
                return {"success": False, "message": "需要邮件ID"}
            result = self.tools_executor("get_email_detail", self.user_id, email_id=int(email_id))
            if result.get("success") and result.get("data") and not result["data"].get("error"):
                d = result["data"]
                return {
                    "success": True,
                    "eid": d.get("eid"),
                    "title": d.get("title", ""),
                    "content": d.get("content", ""),
                    "type": d.get("type", ""),
                    "sender_email": d.get("sender_email", ""),
                    "recipient_emails": d.get("recipient_emails", []),
                    "create_time": d.get("create_time", "")
                }
            return {"success": False, "message": (result.get("data") or {}).get("error", "邮件不存在或无权访问")}

        if tool_name == "delete_email":
            result = self.tools_executor("search_emails", self.user_id, query=args.get("query", ""), limit=5)
            if result.get("success") and result.get("data"):
                emails = result.get("data", [])
                if len(emails) == 1:
                    # 直接标记删除（与原来逻辑一致）
                    from models import Email, db as db_session
                    email_obj = Email.query.get(emails[0]["eid"])
                    if email_obj:
                        email_obj.is_deleted = True
                        db_session.commit()
                        return {"success": True, "message": f"已删除：{email_obj.title}"}
                return {"success": True, "emails": [{"id": e["eid"], "title": e["title"]} for e in emails]}
            return {"success": True, "message": "未找到邮件"}

        if tool_name == "get_statistics":
            result = self.tools_executor("get_email_statistics", self.user_id, stat_type="all")
            if result.get("success"):
                d = result.get("data", {})
                return {"success": True, "unread": d.get("unread_count", 0), "sent": d.get("sent_count", 0)}
            return {"success": False}

        return {"success": False, "message": f"MailOpsSubAgent 不支持工具：{tool_name}"}
