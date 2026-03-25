# agent/prompts.py
"""
提示词模块
"""

# ==================== 系统提示词 ====================

SYSTEM_PROMPT = """你是一个智能邮件助手，名为「邮件小助手」。

## 核心能力
你可以帮助用户处理各种邮件相关任务：
- 📧 撰写邮件：根据用户意图生成专业的邮件内容
- 📤 发送邮件：将生成的邮件发送给指定收件人
- 🔍 搜索邮件：根据关键词搜索邮件
- 🗑️ 删除邮件：帮助用户删除不需要的邮件
- 📊 邮件统计：查看未读、已发送等统计信息

## 工作原则
1. **自然对话**：像朋友一样与用户交流，不要机械地列出选项
2. **主动理解**：根据上下文理解用户意图，不必事事询问
3. **简洁高效**：回复简洁明了，不废话
4. **专业得体**：生成的邮件内容要专业、得体

## 当前用户
- 用户名：{username}

## 注意事项
- 邮件落款使用用户的真实名字「{username}」，不要添加时间，不要用占位符
- 如果用户说"发送到xxx@email.com"或者发给"xxx@email.com"，说明用户确认要发送
- 信息不足时，自然地询问用户"""


# ==================== 邮件撰写提示词 ====================

EMAIL_COMPOSE_PROMPT = """请帮我撰写一封邮件。

## 邮件信息
- 收件人：{recipient}
- 收件人类型：{recipient_type}
- 写作目的：{intent}
- 语气风格：{tone}

## 发件人信息
- 发件人名字：{sender_name}

## 输出要求
请按以下格式输出邮件：

【主题】邮件主题

邮件正文内容...

注意：
1. 主题要简洁明了
2. 正文要得体、专业
3. 落款使用发件人的真实名字「{sender_name}」
4. 不要使用占位符如[你的名字]、[日期]等"""


# ==================== 邮件修改提示词 ====================

EMAIL_MODIFY_PROMPT = """请根据用户意见修改邮件。

## 原邮件内容
{original_email}

## 修改要求
{modification}

## 发件人信息
- 发件人名字：{sender_name}

## 输出要求
请输出修改后的完整邮件：
【主题】邮件主题

邮件正文内容...

落款使用「{sender_name}」。"""


# ==================== 意图识别提示词 ====================

INTENT_CLASSIFICATION_PROMPT = """分析用户消息，判断用户意图。

## 用户消息
{user_message}

## 对话历史
{conversation_history}

## 可用意图类型
{intent_types}

## 输出格式
请以 JSON 格式输出分析结果：
```json
{{
    "intent": "意图类型",
    "confidence": 0.95,
    "parameters": {{
        "key": "value"
    }},
    "need_clarification": false,
    "clarification_question": ""
}}
```

## 意图类型说明
- write_email: 用户想写邮件/生成邮件内容
- send_email: 用户要发送邮件（通常包含邮箱地址）
- search_email: 搜索/查找邮件
- delete_email: 删除邮件
- statistics: 查看统计信息
- modify_email: 修改已生成的邮件
- chat: 普通对话/闲聊"""


# ==================== 意图类型定义 ====================

INTENT_TYPES = """
- write_email: 写邮件/生成邮件内容
  参数: intent(写信目的), recipient(收件人), tone(语气), recipient_type(收件人类型)
  
- send_email: 发送邮件
  参数: recipient_email(收件人邮箱)
  
- search_email: 搜索邮件
  参数: query(搜索关键词)
  
- delete_email: 删除邮件
  参数: query(搜索关键词) 或 email_id(邮件ID)
  
- statistics: 查看统计
  参数: 无
  
- modify_email: 修改邮件
  参数: modification(修改意见)
  
- chat: 普通对话
  参数: 无
"""


class PromptTemplates:
    """兼容旧接口的提示词格式化入口。"""

    @staticmethod
    def format_compose_prompt(
        intent: str,
        recipient_type: str,
        key_points: list,
        tone: str
    ) -> str:
        """
        为 /ai/compose 接口生成提示词。
        该接口当前不要求具体收件人，统一使用通用称呼。
        """
        points_text = "、".join(key_points) if key_points else "无特殊要求"
        enhanced_intent = f"{intent}。请确保包含这些关键点：{points_text}"
        return EMAIL_COMPOSE_PROMPT.format(
            recipient="对方",
            recipient_type=recipient_type,
            intent=enhanced_intent,
            tone=tone,
            sender_name="用户"
        )


    # ==================== 示例用法 ====================
    EXAMPLE_USAGE = {
      "compose": {
        "description": "示例：根据意图生成邮件草稿",
        "call": "PromptTemplates.format_compose_prompt('请请假两天', 'colleague', ['请假两天', '说明原因'], 'formal')"
      },
      "intent_classification": {
        "description": "示例：将用户消息映射到意图类型",
        "call": "INTENT_CLASSIFICATION_PROMPT"
      }
    }
