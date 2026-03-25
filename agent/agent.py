# agent/agent.py
"""
LangChain Agent 模块

负责：
- Agent 主逻辑
- 消息处理
- 工具协调
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import re
import uuid

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from agent.config import get_llm
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOL_SCHEMAS, create_email_tools
from agent.memory import AgentMemory, ConversationMemory
from agent.chains import EmailChain, ChainResult
from agent.retrievers import get_rag_service


@dataclass
class AgentResult:
    """Agent 执行结果"""
    success: bool
    message: str
    data: Any = None
    need_clarification: bool = False
    clarification_question: str = ""
    tool_used: str = ""


class EmailAgent:
    """邮件 Agent - 使用 LangChain 实现"""
    
    def __init__(self, user_id: int):
        self.user_id = user_id
        self.llm = get_llm()
        self.username = self._get_username()
        
        # 记忆
        self.memory = AgentMemory(user_id=user_id)
        
        # 链
        self.chain = EmailChain(user_id=user_id, username=self.username, llm=self.llm)
        
        # RAG 服务
        self.rag_service = get_rag_service(user_id)
        
        # 绑定工具
        self.tools = create_email_tools(user_id, self.username)
        self.tool_schemas = TOOL_SCHEMAS
        self.llm_with_tools = self.llm.bind_tools(self.tool_schemas)
        
        # 系统提示词
        self.system_prompt = SYSTEM_PROMPT.format(username=self.username)
    
    def _get_username(self) -> str:
        """获取用户名"""
        import sys
        sys.path.insert(0, '.')
        from models import Contact
        
        contact = Contact.query.filter_by(uid=self.user_id).first()
        return contact.username if contact else "用户"
    
    def process_message(self, user_message: str) -> AgentResult:
        """处理用户消息"""
        # 添加用户消息到记忆
        self.memory.conversation.add_user_message(user_message)
        
        # 构建消息
        messages = self._build_messages(user_message)
        
        try:
            # 调用 LLM
            response = self.llm_with_tools.invoke(messages)

            # 检查工具调用
            if hasattr(response, 'tool_calls') and response.tool_calls:
                return self._handle_tool_calls(response, messages)

            # DeepSeek 某些场景会把工具调用以 DSML 文本返回，做兜底解析并执行
            if self._contains_dsml_tool_call(response.content or ""):
                dsml_call = self._parse_dsml_tool_call(response.content or "")
                if dsml_call:
                    synthetic_response = AIMessage(
                        content="",
                        tool_calls=[{
                            "name": dsml_call["name"],
                            "args": dsml_call["args"],
                            "id": f"dsml_{uuid.uuid4().hex[:8]}",
                        }]
                    )
                    return self._handle_tool_calls(synthetic_response, messages)
            
            # 普通响应写入记忆
            self.memory.conversation.add_ai_message(response.content or "")
            return AgentResult(success=True, message=response.content or "")
            
        except Exception as e:
            return AgentResult(success=False, message=f"处理出错：{str(e)}")
    
    def _build_messages(self, user_message: str) -> List:
        """构建消息列表"""
        messages = [SystemMessage(content=self.system_prompt)]
        messages.extend(self.memory.conversation.get_messages(include_system=False)[:-1])
        messages.append(HumanMessage(content=user_message))
        return messages
    
    def _handle_tool_calls(self, response: AIMessage, messages: List) -> AgentResult:
        """处理工具调用"""
        # 关键：必须先把带 tool_calls 的 assistant 消息加入上下文，
        # 后续 ToolMessage 才符合 OpenAI/DeepSeek 协议要求。
        tool_calls = response.tool_calls or []
        messages.append(response)

        tool_names = []
        tool_results = []
        response_data: Dict[str, Any] = {}
        
        for tool_call in tool_calls:
            tool_name = tool_call['name']
            tool_args = tool_call['args']
            tool_id = tool_call.get('id', '')
            
            tool_names.append(tool_name)
            self.memory.conversation.add_tool_call(tool_name, tool_args, tool_id)
            
            result = self._execute_tool(tool_name, tool_args)
            tool_results.append(result)
            self.memory.conversation.add_tool_result(tool_name, result)
            messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))

            # 透传关键数据给前端（例如写信草稿）
            if tool_name == "compose_email" and result.get("success"):
                response_data["draft"] = result.get("draft", "")
            elif tool_name == "modify_email" and result.get("success"):
                response_data["draft"] = result.get("draft", "")
            elif tool_name == "search_emails" and result.get("success"):
                response_data["emails"] = result.get("emails", [])
            elif tool_name == "view_email" and result.get("success"):
                response_data["email_detail"] = result
        
        final_response = self.llm.invoke(messages)
        self.memory.conversation.add_ai_message(final_response.content or "")
        
        content = final_response.content or ""
        content = self._clean_model_text(content)
        if not content.strip() or self._contains_dsml_tool_call(content):
            content = self._format_tool_result_message(tool_names, tool_results)
        # 使用工具真实执行结果判断成功，避免靠文案关键词误判
        success = all(r.get("success", True) for r in tool_results) if tool_results else True
        
        return AgentResult(
            success=success,
            message=content,
            data=response_data or None,
            tool_used=", ".join(tool_names)
        )
    
    def _execute_tool(self, tool_name: str, args: Dict) -> Dict:
        """执行工具"""
        from agent_tools import execute_tool
        from models import Email, db as db_session
        
        if tool_name == "search_emails":
            result = execute_tool("search_emails", self.user_id, query=args.get("query", ""))
            if result.get("success") and result.get("data"):
                emails = result.get("data", [])
                return {"success": True, "count": len(emails), "emails": [{"id": e["eid"], "title": e["title"]} for e in emails[:5]]}
            return {"success": True, "count": 0}
        
        elif tool_name == "send_email":
            recipient_email = args.get("recipient_email", "")
            pending = self.memory.get_pending_email()
            subject = args.get("subject") or (pending.get("subject", "") if pending else "")
            body = args.get("body") or (pending.get("draft", "") if pending else "")
            
            if not recipient_email:
                return {"success": False, "message": "需要收件人邮箱"}
            
            result = execute_tool("send_email", self.user_id, recipient_email=recipient_email, subject=subject, body=body)
            if result.get("success"):
                self.memory.clear_pending_email()
                return {"success": True, "recipient": recipient_email}
            return {"success": False, "message": result.get("error", "发送失败")}
        
        elif tool_name == "compose_email":
            result = self.chain.compose_chain.invoke(
                args.get("intent", ""), args.get("recipient", ""),
                args.get("recipient_type", "同事"), args.get("tone", "正式")
            )
            if result.success:
                self.memory.set_pending_email(
                    draft=result.data.get("draft", ""),
                    subject=self._extract_subject(result.data.get("draft", ""))
                )
            return {"success": result.success, "draft": result.output}

        elif tool_name == "modify_email":
            # 修改待发送邮件草稿
            modification = args.get("modification", "")
            pending = self.memory.get_pending_email() or {}
            original_draft = pending.get("draft", "")
            if not original_draft:
                return {"success": False, "message": "没有可修改的邮件草稿，请先生成一封邮件。"}
            if not modification:
                return {"success": False, "message": "需要修改意见。"}

            result = self.chain.modify_chain.invoke(original_draft, modification)
            if result.success:
                new_draft = result.data.get("draft", "") if result.data else result.output
                self.memory.set_pending_email(
                    draft=new_draft,
                    subject=self._extract_subject(new_draft)
                )
            return {"success": result.success, "draft": result.output}
        
        elif tool_name == "get_statistics":
            result = execute_tool("get_email_statistics", self.user_id, stat_type="all")
            if result.get("success"):
                d = result.get("data", {})
                return {"success": True, "unread": d.get("unread_count", 0), "sent": d.get("sent_count", 0)}
            return {"success": False}
        
        elif tool_name == "delete_email":
            result = execute_tool("search_emails", self.user_id, query=args.get("query", ""), limit=5)
            if result.get("success") and result.get("data"):
                emails = result.get("data", [])
                if len(emails) == 1:
                    email_obj = Email.query.get(emails[0]["eid"])
                    if email_obj:
                        email_obj.is_deleted = True
                        db_session.commit()
                        return {"success": True, "message": f"已删除：{email_obj.title}"}
                return {"success": True, "emails": [{"id": e["eid"], "title": e["title"]} for e in emails]}
            return {"success": True, "message": "未找到邮件"}

        elif tool_name == "view_email":
            email_id = args.get("email_id") or args.get("eid")
            if not email_id:
                return {"success": False, "message": "需要邮件ID"}
            result = execute_tool("get_email_detail", self.user_id, email_id=int(email_id))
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
        
        return {"success": False, "message": f"未知工具：{tool_name}"}
    
    def _extract_subject(self, draft: str) -> str:
        match = re.search(r'【主题】(.+?)(?:\n|$)', draft)
        return match.group(1).strip() if match else "无主题"
    
    def clear_history(self):
        self.memory.clear_all()
        self.chain.clear_pending()

    def _contains_dsml_tool_call(self, text: str) -> bool:
        return "<｜DSML｜invoke" in text or "<|DSML|>invoke" in text

    def _parse_dsml_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        """解析 DSML 风格的工具调用文本"""
        invoke_match = re.search(r'invoke name="([^"]+)"', text)
        if not invoke_match:
            return None
        tool_name = invoke_match.group(1)

        args: Dict[str, Any] = {}
        for name, value in re.findall(r'parameter name="([^"]+)"[^>]*>([^<\n]+)', text):
            val = value.strip()
            if re.fullmatch(r"\d+", val):
                args[name] = int(val)
            else:
                args[name] = val
        return {"name": tool_name, "args": args}

    def _format_tool_result_message(self, tool_names: List[str], tool_results: List[Dict[str, Any]]) -> str:
        """当模型未返回可读文本时，根据工具结果兜底生成回复"""
        if not tool_results:
            return "我已经处理完成。"

        last_tool = tool_names[-1] if tool_names else ""
        last_result = tool_results[-1]

        if last_tool == "view_email" and last_result.get("success"):
            lines = [
                f"已为你打开邮件（ID: {last_result.get('eid', '')}）",
                f"主题：{last_result.get('title', '无主题')}",
            ]
            if last_result.get("type") == "received":
                lines.append(f"发件人：{last_result.get('sender_email', '未知')}")
            elif last_result.get("type") == "sent":
                rec = ", ".join(last_result.get("recipient_emails", []) or [])
                lines.append(f"收件人：{rec or '未知'}")
            lines.append(f"时间：{last_result.get('create_time', '未知')}")
            lines.append("")
            lines.append(last_result.get("content", "（无正文）"))
            return "\n".join(lines)

        if last_tool == "search_emails" and last_result.get("success"):
            emails = last_result.get("emails", [])
            if not emails:
                return "未找到匹配邮件。"
            lines = [f"找到 {last_result.get('count', len(emails))} 封相关邮件："]
            for e in emails[:5]:
                lines.append(f"- {e.get('title', '无主题')} (邮件ID: {e.get('id', '')})")
            return "\n".join(lines)

        return last_result.get("message", "已处理完成。")

    def _clean_model_text(self, text: str) -> str:
        """清理模型偶发的调试/协议残片，避免前端显示成‘代码’。"""
        if not text:
            return text
        # 常见残片：例如 "root ---" 之类的分隔符/调试输出
        text = re.sub(r'\broot\s*---\s*', '', text, flags=re.IGNORECASE)
        # 去掉多余的 DSML 标记（兜底清理）
        text = text.replace("<｜DSML｜invoke", "").replace("<|DSML|>invoke", "")
        return text.strip()


class AgentService:
    """Agent 服务管理"""
    _instances: Dict[int, EmailAgent] = {}
    
    @classmethod
    def get_agent(cls, user_id: int) -> EmailAgent:
        if user_id not in cls._instances:
            cls._instances[user_id] = EmailAgent(user_id)
        return cls._instances[user_id]
    
    @classmethod
    def remove_agent(cls, user_id: int):
        if user_id in cls._instances:
            del cls._instances[user_id]
    
    @classmethod
    def process_user_message(cls, user_id: int, message: str) -> AgentResult:
        return cls.get_agent(user_id).process_message(message)
