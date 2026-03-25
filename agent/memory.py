# agent/memory.py
"""
记忆模块 - 使用 LangChain 内置类
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory


@dataclass
class ConversationTurn:
    """单轮对话"""
    timestamp: datetime = field(default_factory=datetime.now)
    user_message: str = ""
    assistant_message: str = ""
    tool_calls: List[Dict] = field(default_factory=list)
    tool_results: List[Dict] = field(default_factory=list)


class ConversationMemory:
    """
    对话记忆类 - 基于 LangChain ChatMessageHistory
    """
    
    def __init__(
        self,
        max_history: int = 20,
        include_system: bool = True,
        system_message: str = ""
    ):
        self.max_history = max_history
        self.include_system = include_system
        self.system_message = system_message
        
        # 使用 LangChain 的 ChatMessageHistory
        self.history = ChatMessageHistory()
        self._turns: List[ConversationTurn] = []
        self._current_turn: Optional[ConversationTurn] = None
        
        if self.include_system and self.system_message:
            self.history.add_message(SystemMessage(content=self.system_message))
    
    def add_user_message(self, message: str) -> None:
        """添加用户消息"""
        self._current_turn = ConversationTurn(user_message=message)
        self.history.add_user_message(message)
    
    def add_ai_message(self, message: str) -> None:
        """添加 AI 消息"""
        self.history.add_ai_message(message)
        
        if self._current_turn:
            self._current_turn.assistant_message = message
            self._turns.append(self._current_turn)
            self._current_turn = None
    
    def add_tool_call(self, tool_name: str, tool_args: Dict, tool_id: str = "") -> None:
        """记录工具调用"""
        if self._current_turn:
            self._current_turn.tool_calls.append({
                "name": tool_name,
                "args": tool_args,
                "id": tool_id
            })
    
    def add_tool_result(self, tool_name: str, result: Any) -> None:
        """记录工具结果"""
        if self._current_turn:
            self._current_turn.tool_results.append({
                "name": tool_name,
                "result": str(result)
            })
    
    def get_messages(self, include_system: bool = None) -> List:
        """获取消息列表"""
        messages = self.history.messages
        if include_system is False and messages and isinstance(messages[0], SystemMessage):
            return messages[1:]
        return messages
    
    def get_history_text(self, last_n: int = None) -> str:
        """获取历史文本"""
        turns = self._turns[-last_n:] if last_n else self._turns
        
        lines = []
        for turn in turns:
            lines.append(f"用户: {turn.user_message}")
            if turn.assistant_message:
                lines.append(f"助手: {turn.assistant_message}")
        
        return "\n".join(lines)
    
    def clear(self) -> None:
        """清空记忆"""
        self.history = ChatMessageHistory()
        self._turns = []
        self._current_turn = None
        
        if self.include_system and self.system_message:
            self.history.add_message(SystemMessage(content=self.system_message))
    
    def to_dict(self) -> Dict:
        """序列化"""
        return {
            "max_history": self.max_history,
            "system_message": self.system_message,
            "turns": [
                {
                    "user_message": t.user_message,
                    "assistant_message": t.assistant_message
                }
                for t in self._turns
            ]
        }


class AgentMemory:
    """
    Agent 记忆管理类
    """
    
    def __init__(self, user_id: int, max_history: int = 20):
        self.user_id = user_id
        self.conversation = ConversationMemory(max_history=max_history)
        
        self.current_task: Optional[str] = None
        self.task_data: Dict = {}
        self.context: Dict = {}
        self.pending_email: Optional[Dict] = None
    
    def start_task(self, task: str, **kwargs) -> None:
        """开始新任务"""
        self.current_task = task
        self.task_data = kwargs
    
    def update_task(self, **kwargs) -> None:
        """更新任务数据"""
        self.task_data.update(kwargs)
    
    def end_task(self) -> None:
        """结束当前任务"""
        self.current_task = None
        self.task_data = {}
    
    def set_context(self, key: str, value: Any) -> None:
        """设置上下文"""
        self.context[key] = value
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """获取上下文"""
        return self.context.get(key, default)
    
    def set_pending_email(self, draft: str, subject: str = "", recipient: str = "") -> None:
        """设置待发送邮件"""
        self.pending_email = {
            "draft": draft,
            "subject": subject,
            "recipient": recipient,
            "body": draft,
        }
    
    def get_pending_email(self) -> Optional[Dict]:
        """获取待发送邮件"""
        return self.pending_email
    
    def clear_pending_email(self) -> None:
        """清除待发送邮件"""
        self.pending_email = None
    
    def clear_all(self) -> None:
        """清除所有状态"""
        self.conversation.clear()
        self.current_task = None
        self.task_data = {}
        self.context = {}
        self.pending_email = None
    
    def to_dict(self) -> Dict:
        """序列化"""
        return {
            "user_id": self.user_id,
            "conversation": self.conversation.to_dict(),
            "current_task": self.current_task,
            "task_data": self.task_data,
            "context": self.context,
            "pending_email": self.pending_email,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "AgentMemory":
        """反序列化"""
        memory = cls(user_id=data["user_id"])
        memory.conversation = ConversationMemory.from_dict(data.get("conversation", {}))
        memory.current_task = data.get("current_task")
        memory.task_data = data.get("task_data", {})
        memory.context = data.get("context", {})
        memory.pending_email = data.get("pending_email")
        return memory
