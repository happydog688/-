# ai_response.py
"""
AI 响应服务模块
集成 DeepSeek 大模型（通过 LangChain 框架），支持智能回复、辅助写信等功能
"""
import os
import json
import re
from typing import List, Dict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 加载环境变量
load_dotenv()

# DeepSeek 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


class AIResponse:
    """
    AI 响应服务类
    使用 LangChain + DeepSeek 实现智能对话功能
    """
    
    def __init__(self, model_name: str = None, temperature: float = 0.7):
        """
        初始化 DeepSeek 模型
        
        Args:
            model_name: 模型名称，默认使用 deepseek-chat
            temperature: 温度参数，控制回复的随机性
        """
        self.model_name = model_name or DEEPSEEK_MODEL
        self.temperature = temperature
        self.conversation_history: List = []
        
        # 初始化 LangChain ChatOpenAI（兼容 DeepSeek API）
        self.llm = ChatOpenAI(
            model=self.model_name,
            api_key=DEEPSEEK_API_KEY,
            base_url=OPENAI_API_BASE,
            temperature=self.temperature,
        )
    
    def get_response(self, message: str) -> str:
        """
        获取单次响应
        
        Args:
            message: 用户消息
            
        Returns:
            AI 响应文本
        """
        messages = [HumanMessage(content=message)]
        response = self.llm.invoke(messages)
        return response.content
    
    def chat(self, messages: List[Dict], system_prompt: str = None) -> str:
        """
        多轮对话接口
        
        Args:
            messages: 消息列表，格式 [{"role": "user/assistant", "content": "..."}]
            system_prompt: 系统提示词（可选）
            
        Returns:
            AI 响应文本
        """
        chat_messages = []
        
        # 添加系统提示词
        if system_prompt:
            chat_messages.append(SystemMessage(content=system_prompt))
        
        # 添加对话消息
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                chat_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                chat_messages.append(AIMessage(content=content))
        
        response = self.llm.invoke(chat_messages)
        return response.content
    
    def chat_with_history(
        self, 
        user_message: str, 
        system_prompt: str = None,
        max_history: int = 10
    ) -> str:
        """
        带历史记录的对话
        
        Args:
            user_message: 用户消息
            system_prompt: 系统提示词
            max_history: 最大历史记录数
            
        Returns:
            AI 响应文本
        """
        # 添加用户消息到历史
        self.conversation_history.append(HumanMessage(content=user_message))
        
        # 限制历史长度
        if len(self.conversation_history) > max_history:
            self.conversation_history = self.conversation_history[-max_history:]
        
        # 构建消息列表
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.extend(self.conversation_history)
        
        response = self.llm.invoke(messages)
        assistant_message = response.content
        
        # 添加助手响应到历史
        self.conversation_history.append(AIMessage(content=assistant_message))
        
        return assistant_message
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []
    
    def assist_write(self, message: str) -> str:
        """
        AI 辅助写信
        
        Args:
            message: 写信需求描述
            
        Returns:
            生成的邮件内容
        """
        prompt = f"请根据以下内容生成一封邮件：{message}"
        return self.get_response(prompt)
    
    def generate_structured_output(
        self, 
        message: str, 
        output_schema: Dict = None
    ) -> Dict:
        """
        生成结构化输出
        尝试解析 JSON 格式的响应
        
        Args:
            message: 用户消息
            output_schema: 输出 Schema（可选）
            
        Returns:
            解析后的字典或原始响应
        """
        schema_hint = ""
        if output_schema:
            schema_hint = f"\n请按以下 JSON 格式输出：\n{json.dumps(output_schema, ensure_ascii=False, indent=2)}"
        
        prompt = message + schema_hint
        response = self.get_response(prompt)
        
        # 尝试解析 JSON
        try:
            # 查找 JSON 块
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
        
        # 返回原始文本
        return {"raw_response": response}
    
    def generate_with_cot(
        self, 
        message: str, 
        cot_prompt: str = None
    ) -> Dict[str, str]:
        """
        使用 Chain-of-Thought 生成
        返回思考过程和最终结果
        
        Args:
            message: 用户消息
            cot_prompt: CoT 提示词
            
        Returns:
            包含 thinking 和 conclusion 的字典
        """
        if not cot_prompt:
            cot_prompt = "请一步步思考并回答以下问题。首先分析问题，然后给出解决步骤，最后给出结论。"
        
        full_prompt = f"{cot_prompt}\n\n问题：{message}\n\n请先展示思考过程，然后给出最终答案。"
        
        response = self.get_response(full_prompt)
        
        # 尝试分离思考过程和结论
        result = {
            "thinking": "",
            "conclusion": response
        }
        
        # 查找常见的分隔标记
        separators = ["最终答案：", "结论：", "答案：", "因此，", "综上所述"]
        for sep in separators:
            if sep in response:
                parts = response.split(sep, 1)
                result["thinking"] = parts[0].strip()
                result["conclusion"] = parts[1].strip()
                break
        
        return result
    
    def generate_reply_with_context(
        self,
        original_email: Dict,
        context: str = "",
        style: str = "formal",
        additional_instructions: str = ""
    ) -> str:
        """
        基于上下文生成回复
        
        Args:
            original_email: 原始邮件信息
            context: RAG 检索的上下文
            style: 回复风格
            additional_instructions: 额外指示
            
        Returns:
            生成的回复内容
        """
        style_guides = {
            "formal": "使用正式、专业的语气，适合商务沟通。",
            "casual": "使用轻松、友好的语气，适合同事朋友间沟通。",
            "urgent": "使用简洁、紧迫的语气，突出时间敏感性。"
        }
        
        prompt = f"""请根据以下信息生成一封邮件回复：

原始邮件：
- 发件人：{original_email.get('sender_name', '')} <{original_email.get('sender_email', '')}>
- 主题：{original_email.get('title', '')}
- 内容：{original_email.get('content', '')}

{f'相关背景信息：\n{context}\n' if context else ''}

回复风格：{style_guides.get(style, style_guides['formal'])}
{f'额外要求：{additional_instructions}' if additional_instructions else ''}

请生成回复内容："""
        
        return self.get_response(prompt)
    
    def bind_tools(self, tools: List):
        """
        绑定工具（LangChain 工具调用）
        
        Args:
            tools: LangChain 工具列表
            
        Returns:
            绑定工具后的 LLM
        """
        return self.llm.bind_tools(tools)
    
    def with_structured_output(self, schema):
        """
        结构化输出（使用 LangChain 的结构化输出功能）
        
        Args:
            schema: Pydantic 模型或 JSON Schema
            
        Returns:
            支持结构化输出的链
        """
        return self.llm.with_structured_output(schema)


class ToolCallingAI:
    """
    支持工具调用的 AI 服务
    """
    
    def __init__(self):
        self.ai_response = AIResponse()
    
    def decide_tool(
        self, 
        user_message: str, 
        available_tools: List[Dict]
    ) -> Dict:
        """
        决定使用哪个工具
        
        Args:
            user_message: 用户消息
            available_tools: 可用工具列表
            
        Returns:
            工具选择结果
        """
        tools_desc = []
        for tool in available_tools:
            tools_desc.append(f"- {tool['name']}: {tool['description']}")
        
        prompt = f"""用户请求：{user_message}

可用工具：
{chr(10).join(tools_desc)}

请分析用户意图，选择最合适的工具，并以 JSON 格式输出：
{{
    "tool_name": "工具名称",
    "reason": "选择理由",
    "parameters": {{}},
    "confidence": 0.95
}}"""
        
        result = self.ai_response.generate_structured_output(prompt)
        return result
    
    def generate_tool_response(
        self,
        tool_name: str,
        tool_result: Dict,
        user_message: str
    ) -> str:
        """
        根据工具执行结果生成自然语言响应
        
        Args:
            tool_name: 工具名称
            tool_result: 工具执行结果
            user_message: 原始用户消息
            
        Returns:
            格式化后的响应
        """
        prompt = f"""用户请求：{user_message}

使用的工具：{tool_name}
工具执行结果：
{json.dumps(tool_result, ensure_ascii=False, indent=2)}

请将以上结果以友好、自然的方式呈现给用户："""
        
        return self.ai_response.get_response(prompt)


# 创建 LangChain 链的示例
def create_email_chain():
    """
    创建邮件处理链的示例
    展示如何使用 LangChain 的 LCEL（LangChain Expression Language）
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的邮件助手，帮助用户处理各种邮件相关的任务。"),
        ("user", "{input}")
    ])
    
    llm = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=OPENAI_API_BASE,
        temperature=0.7,
    )
    
    output_parser = StrOutputParser()
    
    chain = prompt | llm | output_parser
    return chain
