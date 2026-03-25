# agent/chains.py
"""
LangChain 链模块

负责：
- 定义处理链
- 组合 LLM、Prompt、Memory
- 执行工作流
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import json
import re

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from agent.config import get_llm
from agent.prompts import (
    SYSTEM_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    EMAIL_COMPOSE_PROMPT,
    EMAIL_MODIFY_PROMPT,
)
from agent.tools import TOOL_SCHEMAS


@dataclass
class ChainResult:
    """链执行结果"""
    success: bool
    output: str
    data: Dict = None
    tool_calls: List = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = {}
        if self.tool_calls is None:
            self.tool_calls = []


class IntentChain:
    """
    意图识别链
    
    分析用户消息，识别意图和提取参数
    """
    
    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.parser = JsonOutputParser()
        
        # 创建提示词模板
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个意图识别专家。分析用户消息，识别用户意图。只输出 JSON，不要其他内容。"),
            ("human", INTENT_CLASSIFICATION_PROMPT),
        ])
        
        # 构建链
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def invoke(self, user_message: str, conversation_history: str = "") -> Dict:
        """
        执行意图识别
        
        Args:
            user_message: 用户消息
            conversation_history: 对话历史
        
        Returns:
            意图识别结果
        """
        from agent.prompts import INTENT_TYPES
        
        try:
            result = self.chain.invoke({
                "user_message": user_message,
                "conversation_history": conversation_history or "（无历史记录）",
                "intent_types": INTENT_TYPES,
            })
            
            # 解析 JSON
            json_match = re.search(r'\{[\s\S]*\}', result)
            if json_match:
                return json.loads(json_match.group())
            
        except Exception as e:
            print(f"Intent recognition error: {e}")
        
        # 返回默认结果
        return {
            "intent": "chat",
            "confidence": 0.5,
            "parameters": {},
            "need_clarification": False,
        }


class EmailComposeChain:
    """
    邮件撰写链
    
    根据用户需求生成邮件内容
    """
    
    def __init__(self, llm=None, username: str = "用户"):
        self.llm = llm or get_llm()
        self.username = username
        self.prompt = ChatPromptTemplate.from_template(EMAIL_COMPOSE_PROMPT)
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def invoke(
        self,
        intent: str,
        recipient: str,
        recipient_type: str = "同事",
        tone: str = "正式"
    ) -> ChainResult:
        """
        生成邮件
        
        Args:
            intent: 写信目的
            recipient: 收件人
            recipient_type: 收件人类型
            tone: 语气风格
        
        Returns:
            生成结果
        """
        try:
            result = self.chain.invoke({
                "recipient": recipient,
                "recipient_type": recipient_type,
                "intent": intent,
                "tone": tone,
                "sender_name": self.username,
            })
            
            # 替换占位符
            result = self._replace_placeholders(result)
            
            return ChainResult(
                success=True,
                output=result,
                data={"draft": result}
            )
        except Exception as e:
            return ChainResult(
                success=False,
                output=f"生成失败：{str(e)}"
            )
    
    def _replace_placeholders(self, text: str) -> str:
        """替换占位符"""
        patterns = [
            r'\[你的名字\]', r'\[您的名字\]', r'\[姓名\]', r'\[名字\]',
            r'【你的名字】', r'【您的名字】', r'【姓名】', r'【名字】',
        ]
        for p in patterns:
            text = re.sub(p, self.username, text)
        return text


class EmailModifyChain:
    """
    邮件修改链
    
    根据修改意见修改邮件
    """
    
    def __init__(self, llm=None, username: str = "用户"):
        self.llm = llm or get_llm()
        self.username = username
        self.prompt = ChatPromptTemplate.from_template(EMAIL_MODIFY_PROMPT)
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def invoke(self, original_email: str, modification: str) -> ChainResult:
        """
        修改邮件
        
        Args:
            original_email: 原邮件内容
            modification: 修改意见
        
        Returns:
            修改结果
        """
        try:
            result = self.chain.invoke({
                "original_email": original_email,
                "modification": modification,
                "sender_name": self.username,
            })
            
            result = self._replace_placeholders(result)
            
            return ChainResult(
                success=True,
                output=result,
                data={"draft": result}
            )
        except Exception as e:
            return ChainResult(
                success=False,
                output=f"修改失败：{str(e)}"
            )
    
    def _replace_placeholders(self, text: str) -> str:
        """替换占位符"""
        patterns = [
            r'\[你的名字\]', r'\[您的名字\]', r'\[姓名\]', r'\[名字\]',
            r'【你的名字】', r'【您的名字】', r'【姓名】', r'【名字】',
        ]
        for p in patterns:
            text = re.sub(p, self.username, text)
        return text


class EmailChain:
    """
    邮件处理主链
    
    组合多个子链，处理完整的邮件工作流
    """
    
    def __init__(self, user_id: int, username: str = "用户", llm=None):
        self.user_id = user_id
        self.username = username
        self.llm = llm or get_llm()
        
        # 子链
        self.intent_chain = IntentChain(self.llm)
        self.compose_chain = EmailComposeChain(self.llm, username)
        self.modify_chain = EmailModifyChain(self.llm, username)
        
        # 工具
        self.tools = TOOL_SCHEMAS
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        
        # 待发送邮件
        self.pending_email = None
    
    def process(self, user_message: str, history: str = "") -> ChainResult:
        """
        处理用户消息
        
        Args:
            user_message: 用户消息
            history: 对话历史
        
        Returns:
            处理结果
        """
        # 1. 识别意图
        intent_result = self.intent_chain.invoke(user_message, history)
        intent = intent_result.get("intent", "chat")
        params = intent_result.get("parameters", {})
        
        # 2. 根据意图执行对应操作
        if intent == "write_email":
            return self._handle_write_email(params)
        
        elif intent == "send_email":
            return self._handle_send_email(params, user_message)
        
        elif intent == "search_email":
            return self._handle_search_email(params)
        
        elif intent == "delete_email":
            return self._handle_delete_email(params)
        
        elif intent == "statistics":
            return self._handle_statistics()
        
        elif intent == "modify_email":
            return self._handle_modify_email(params, intent_result.get("response", ""))
        
        else:
            # 普通对话
            return self._handle_chat(user_message)
    
    def _handle_write_email(self, params: Dict) -> ChainResult:
        """处理写邮件"""
        intent = params.get("intent", "")
        recipient = params.get("recipient", "")
        tone = params.get("tone", "正式")
        recipient_type = params.get("recipient_type", "同事")
        
        if not intent or not recipient:
            return ChainResult(
                success=True,
                output="请问您想写什么内容的邮件？发给谁？",
                data={"need_info": True}
            )
        
        result = self.compose_chain.invoke(intent, recipient, recipient_type, tone)
        
        if result.success:
            self.pending_email = {
                "draft": result.data.get("draft", ""),
                "recipient": recipient,
            }
            result.output += "\n\n如需发送，请回复「发送到 邮箱地址」"
        
        return result
    
    def _handle_send_email(self, params: Dict, user_message: str) -> ChainResult:
        """处理发送邮件"""
        import re
        from agent_tools import execute_tool
        
        recipient_email = params.get("recipient_email", "")
        
        # 从消息中提取邮箱
        if not recipient_email:
            match = re.search(r'[a-zA-Z0-9._-]+@[a-zA-Z0-9._-]+\.[a-zA-Z]+', user_message)
            if match:
                recipient_email = match.group()
        
        if not recipient_email:
            return ChainResult(
                success=True,
                output="请问要发送到哪个邮箱地址？"
            )
        
        if not self.pending_email:
            return ChainResult(
                success=True,
                output="没有待发送的邮件草稿，请先告诉我您想写什么邮件。"
            )
        
        # 提取主题和正文
        draft = self.pending_email.get("draft", "")
        subject = self._extract_subject(draft)
        body = self._extract_body(draft)
        
        # 发送
        result = execute_tool(
            "send_email", self.user_id,
            recipient_email=recipient_email,
            subject=subject,
            body=body
        )
        
        self.pending_email = None
        
        if result.get("success"):
            return ChainResult(
                success=True,
                output=f"✅ 邮件发送成功！\n\n收件人：{recipient_email}\n主题：{subject}"
            )
        
        return ChainResult(
            success=False,
            output=f"❌ 发送失败：{result.get('error', '未知错误')}"
        )
    
    def _handle_search_email(self, params: Dict) -> ChainResult:
        """处理搜索邮件"""
        from agent_tools import execute_tool
        
        query = params.get("query", "")
        if not query:
            return ChainResult(success=True, output="请问您想搜索什么内容？")
        
        result = execute_tool("search_emails", self.user_id, query=query)
        
        if result.get("success") and result.get("data"):
            emails = result.get("data", [])
            lines = [f"🔍 找到 {len(emails)} 封相关邮件：\n"]
            for i, e in enumerate(emails[:5], 1):
                title = e.get('title', '无主题')
                if e.get('is_deleted'):
                    title += " (已删除)"
                lines.append(f"{i}. {title}")
            
            return ChainResult(success=True, output="\n".join(lines))
        
        return ChainResult(success=True, output="未找到匹配邮件。")
    
    def _handle_delete_email(self, params: Dict) -> ChainResult:
        """处理删除邮件"""
        from agent_tools import execute_tool
        from models import Email, db as db_session
        
        query = params.get("query", "")
        if not query:
            return ChainResult(success=True, output="请问您想删除哪封邮件？")
        
        result = execute_tool("search_emails", self.user_id, query=query, limit=5)
        
        if result.get("success") and result.get("data"):
            emails = result.get("data", [])
            
            if len(emails) == 1:
                email = emails[0]
                email_obj = Email.query.get(email["eid"])
                if email_obj:
                    email_obj.is_deleted = True
                    db_session.commit()
                    return ChainResult(success=True, output=f"✅ 已删除邮件：{email_obj.title}")
            
            lines = ["找到以下邮件，请告诉我删除哪一封：\n"]
            for i, e in enumerate(emails, 1):
                lines.append(f"{i}. {e['title']} (ID: {e['eid']})")
            
            return ChainResult(success=True, output="\n".join(lines))
        
        return ChainResult(success=True, output="未找到匹配邮件。")
    
    def _handle_statistics(self) -> ChainResult:
        """处理统计"""
        from agent_tools import execute_tool
        
        result = execute_tool("get_email_statistics", self.user_id, stat_type="all")
        
        if result.get("success"):
            d = result.get("data", {})
            output = f"📊 邮件统计：\n\n📭 未读：{d.get('unread_count', 0)} 封\n📤 已发送：{d.get('sent_count', 0)} 封\n📥 已接收：{d.get('received_count', 0)} 封"
            return ChainResult(success=True, output=output)
        
        return ChainResult(success=False, output="获取统计失败。")
    
    def _handle_modify_email(self, params: Dict, response_text: str) -> ChainResult:
        """处理修改邮件"""
        if not self.pending_email:
            return ChainResult(success=True, output="没有待修改的邮件草稿。")
        
        modification = params.get("modification", response_text)
        if not modification:
            return ChainResult(success=True, output="请问您想如何修改？")
        
        result = self.modify_chain.invoke(
            self.pending_email.get("draft", ""),
            modification
        )
        
        if result.success:
            self.pending_email["draft"] = result.data.get("draft", "")
            result.output += "\n\n如需发送，请回复「发送到 邮箱地址」"
        
        return result
    
    def _handle_chat(self, user_message: str) -> ChainResult:
        """处理普通对话"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"你是智能邮件助手，用户名是「{self.username}」。简洁友好地回复。"),
            ("human", "{input}"),
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"input": user_message})
        
        return ChainResult(success=True, output=result)
    
    def _extract_subject(self, draft: str) -> str:
        """提取主题"""
        match = re.search(r'【主题】(.+?)(?:\n|$)', draft)
        if match:
            return match.group(1).strip()
        return "无主题"
    
    def _extract_body(self, draft: str) -> str:
        """提取正文"""
        body = re.sub(r'【主题】.+\n?', '', draft)
        body = re.sub(r'---+\n?', '', body)
        return body.strip()
    
    def clear_pending(self):
        """清除待发送邮件"""
        self.pending_email = None
