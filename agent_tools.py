# agent_tools.py
"""
Agent 工具模块：封装可被大模型调用的工具函数
每个工具都有明确的参数定义、返回值格式和描述
"""
from typing import List, Dict, Any, Optional
from models import db, Email, Contact, MailRecipient
from sqlalchemy import extract, func, or_


class ToolRegistry:
    """工具注册中心，管理所有可用工具"""
    
    def __init__(self):
        self._tools = {}
        self._tool_schemas = []
    
    def register(self, name: str, description: str, parameters: Dict):
        """注册工具的装饰器"""
        def decorator(func):
            self._tools[name] = func
            self._tool_schemas.append({
                "name": name,
                "description": description,
                "parameters": parameters
            })
            return func
        return decorator
    
    def get_tool(self, name: str):
        """获取工具函数"""
        return self._tools.get(name)
    
    def get_all_schemas(self) -> List[Dict]:
        """获取所有工具的 schema 定义"""
        return self._tool_schemas
    
    def execute(self, name: str, **kwargs) -> Dict[str, Any]:
        """执行工具并返回结果"""
        tool = self.get_tool(name)
        if not tool:
            return {"success": False, "error": f"工具 '{name}' 不存在"}
        try:
            result = tool(**kwargs)
            return {"success": True, "data": result}
        except Exception as e:
            return {"success": False, "error": str(e)}


# 全局工具注册中心
tool_registry = ToolRegistry()


# ==================== 邮件搜索工具 ====================

@tool_registry.register(
    name="search_emails",
    description="搜索邮件，支持按关键词、时间范围、发件人等条件搜索",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，用于匹配邮件标题或内容"
            },
            "sender_email": {
                "type": "string",
                "description": "发件人邮箱地址（可选）"
            },
            "year": {
                "type": "integer",
                "description": "年份（可选）"
            },
            "month": {
                "type": "integer",
                "description": "月份（可选）"
            },
            "email_type": {
                "type": "string",
                "enum": ["inbox", "sent", "all"],
                "description": "邮件类型：inbox=收件箱，sent=发件箱，all=全部"
            },
            "limit": {
                "type": "integer",
                "description": "返回结果数量限制，默认10"
            }
        },
        "required": ["query"]
    }
)
def search_emails(
    user_id: int,
    query: str,
    sender_email: Optional[str] = None,
    year: Optional[int] = None,
    month: Optional[int] = None,
    email_type: str = "all",
    limit: int = 10
) -> List[Dict]:
    """
    搜索邮件工具
    """
    results = []
    
    # 构建基础查询条件
    search_filter = or_(
        Email.title.ilike(f'%{query}%'),
        Email.textbody.ilike(f'%{query}%')
    )
    
    if email_type == "inbox":
        # 搜索收件箱（包括已删除的邮件）
        base_query = db.session.query(
            Email, Contact.email.label('sender_email'), MailRecipient.is_deleted.label('recipient_deleted')
        ).join(
            Contact, Contact.uid == Email.uid
        ).join(
            MailRecipient, MailRecipient.eid == Email.eid
        ).filter(
            MailRecipient.uid == user_id,
            search_filter
        )
        
        if sender_email:
            base_query = base_query.filter(Contact.email == sender_email)
        
        if year:
            base_query = base_query.filter(extract('year', Email.create_time) == year)
        if month:
            base_query = base_query.filter(extract('month', Email.create_time) == month)
        
        query_results = base_query.order_by(Email.create_time.desc()).limit(limit).all()
        
        for email, sender, recipient_deleted in query_results:
            is_deleted = email.is_deleted or recipient_deleted
            results.append({
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody[:200] + "..." if len(email.textbody) > 200 else email.textbody,
                "sender_email": sender,
                "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
                "type": "received",
                "is_deleted": is_deleted
            })
    
    elif email_type == "sent":
        # 搜索发件箱（包括已删除的邮件）
        base_query = db.session.query(
            Email, func.group_concat(Contact.email).label('recipient_emails')
        ).join(
            MailRecipient, Email.eid == MailRecipient.eid
        ).join(
            Contact, MailRecipient.uid == Contact.uid
        ).filter(
            Email.uid == user_id,
            search_filter
        ).group_by(Email.eid)
        
        if year:
            base_query = base_query.filter(extract('year', Email.create_time) == year)
        if month:
            base_query = base_query.filter(extract('month', Email.create_time) == month)
        
        query_results = base_query.order_by(Email.create_time.desc()).limit(limit).all()
        
        for email, recipients in query_results:
            results.append({
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody[:200] + "..." if len(email.textbody) > 200 else email.textbody,
                "recipient_emails": recipients.split(',') if recipients else [],
                "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
                "type": "sent",
                "is_deleted": email.is_deleted
            })
    
    else:  # all
        # 同时搜索收件箱和发件箱（包括已删除的邮件）
        # 收件箱
        inbox_query = db.session.query(
            Email, Contact.email.label('email'), 
            db.literal("received").label('mail_type'),
            MailRecipient.is_deleted.label('recipient_deleted')
        ).join(
            Contact, Contact.uid == Email.uid
        ).join(
            MailRecipient, MailRecipient.eid == Email.eid
        ).filter(
            MailRecipient.uid == user_id,
            search_filter
        )
        
        # 发件箱
        sent_query = db.session.query(
            Email, Contact.email.label('email'),
            db.literal("sent").label('mail_type'),
            db.literal(False).label('recipient_deleted')
        ).join(
            MailRecipient, Email.eid == MailRecipient.eid
        ).join(
            Contact, MailRecipient.uid == Contact.uid
        ).filter(
            Email.uid == user_id,
            search_filter
        )
        
        # 合并结果
        inbox_results = inbox_query.order_by(Email.create_time.desc()).limit(limit).all()
        sent_results = sent_query.order_by(Email.create_time.desc()).limit(limit).all()
        
        for email, email_addr, mail_type, recipient_deleted in inbox_results:
            is_deleted = email.is_deleted or recipient_deleted
            results.append({
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody[:200] + "..." if len(email.textbody) > 200 else email.textbody,
                "sender_email": email_addr,
                "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
                "type": "received",
                "is_deleted": is_deleted
            })
        
        for email, email_addr, mail_type, recipient_deleted in sent_results:
            results.append({
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody[:200] + "..." if len(email.textbody) > 200 else email.textbody,
                "recipient_email": email_addr,
                "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
                "type": "sent",
                "is_deleted": email.is_deleted
            })
    
    # 按时间排序
    results.sort(key=lambda x: x['create_time'], reverse=True)
    return results[:limit]


# ==================== 邮件发送工具 ====================

@tool_registry.register(
    name="send_email",
    description="发送邮件给指定收件人",
    parameters={
        "type": "object",
        "properties": {
            "recipient_email": {
                "type": "string",
                "description": "收件人邮箱地址"
            },
            "subject": {
                "type": "string",
                "description": "邮件主题"
            },
            "body": {
                "type": "string",
                "description": "邮件正文内容"
            }
        },
        "required": ["recipient_email", "subject", "body"]
    }
)
def send_email(
    user_id: int,
    recipient_email: str,
    subject: str,
    body: str
) -> Dict:
    """
    发送邮件工具
    """
    # 检查收件人是否存在
    receiver_contact = Contact.query.filter_by(email=recipient_email).first()
    if not receiver_contact:
        # 如果收件人不存在，创建一个临时联系人
        # 使用时间戳确保 username 唯一
        import time
        unique_username = f"temp_{int(time.time())}"
        receiver_contact = Contact(
            username=unique_username,
            email=recipient_email,
            password='N/A',
            cellphone=0,  # 整数类型，使用0表示未知
            address=''
        )
        db.session.add(receiver_contact)
        db.session.flush()
    
    # 创建新邮件
    new_email = Email(
        title=subject,
        uid=user_id,
        textbody=body
    )
    db.session.add(new_email)
    db.session.flush()
    
    # 创建收件人记录
    new_recipient = MailRecipient(
        eid=new_email.eid,
        uid=receiver_contact.uid
    )
    db.session.add(new_recipient)
    db.session.commit()
    
    return {
        "eid": new_email.eid,
        "message": f"邮件已成功发送至 {recipient_email}",
        "subject": subject
    }


# ==================== AI 智能回复工具 ====================

@tool_registry.register(
    name="generate_ai_reply",
    description="根据邮件内容生成智能回复建议",
    parameters={
        "type": "object",
        "properties": {
            "email_id": {
                "type": "integer",
                "description": "要回复的邮件ID"
            },
            "reply_style": {
                "type": "string",
                "enum": ["formal", "casual", "urgent"],
                "description": "回复风格：formal=正式，casual=随意，urgent=紧急"
            },
            "additional_instructions": {
                "type": "string",
                "description": "额外的回复指示（可选）"
            }
        },
        "required": ["email_id"]
    }
)
def generate_ai_reply(
    user_id: int,
    email_id: int,
    reply_style: str = "formal",
    additional_instructions: str = ""
) -> Dict:
    """
    生成 AI 回复工具
    返回邮件信息和生成的回复建议
    """
    # 获取原始邮件
    email_data = db.session.query(
        Email, Contact.email.label('sender_email'), Contact.username.label('sender_name')
    ).join(
        Contact, Contact.uid == Email.uid
    ).filter(
        Email.eid == email_id
    ).first()
    
    if not email_data:
        return {"error": "邮件不存在"}
    
    original_email, sender_email, sender_name = email_data
    
    return {
        "original_email": {
            "eid": original_email.eid,
            "title": original_email.title,
            "content": original_email.textbody,
            "sender_email": sender_email,
            "sender_name": sender_name,
            "create_time": original_email.create_time.strftime("%Y-%m-%d %H:%M")
        },
        "reply_style": reply_style,
        "additional_instructions": additional_instructions,
        "need_ai_generation": True  # 标记需要 AI 生成回复
    }


# ==================== AI 辅助写信工具 ====================

@tool_registry.register(
    name="compose_email",
    description="AI辅助撰写邮件，根据用户意图生成邮件内容",
    parameters={
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "description": "写信目的/意图描述，如：请假、汇报工作、邀请等"
            },
            "recipient_type": {
                "type": "string",
                "enum": ["colleague", "boss", "client", "friend", "other"],
                "description": "收件人类型"
            },
            "key_points": {
                "type": "array",
                "items": {"type": "string"},
                "description": "需要包含的关键点列表"
            },
            "tone": {
                "type": "string",
                "enum": ["formal", "semi-formal", "casual"],
                "description": "语气风格"
            }
        },
        "required": ["intent"]
    }
)
def compose_email(
    user_id: int,
    intent: str,
    recipient_type: str = "colleague",
    key_points: List[str] = None,
    tone: str = "formal"
) -> Dict:
    """
    AI 辅助写信工具
    返回生成参数，实际内容由 AI 生成
    """
    return {
        "intent": intent,
        "recipient_type": recipient_type,
        "key_points": key_points or [],
        "tone": tone,
        "need_ai_generation": True
    }


# ==================== 获取邮件详情工具 ====================

@tool_registry.register(
    name="get_email_detail",
    description="获取邮件的完整详情",
    parameters={
        "type": "object",
        "properties": {
            "email_id": {
                "type": "integer",
                "description": "邮件ID"
            }
        },
        "required": ["email_id"]
    }
)
def get_email_detail(user_id: int, email_id: int) -> Dict:
    """
    获取邮件详情工具
    """
    # 尝试作为收到的邮件查询
    email_data = db.session.query(
        Email, Contact.email.label('sender_email'), Contact.username.label('sender_name'),
        MailRecipient.is_read
    ).join(
        Contact, Contact.uid == Email.uid
    ).join(
        MailRecipient, MailRecipient.eid == Email.eid
    ).filter(
        Email.eid == email_id,
        MailRecipient.uid == user_id
    ).first()
    
    if email_data:
        email, sender_email, sender_name, is_read = email_data
        return {
            "eid": email.eid,
            "title": email.title,
            "content": email.textbody,
            "sender_email": sender_email,
            "sender_name": sender_name,
            "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
            "is_read": is_read,
            "type": "received"
        }
    
    # 尝试作为发送的邮件查询
    email_data = db.session.query(
        Email, func.group_concat(Contact.email).label('recipient_emails')
    ).join(
        MailRecipient, Email.eid == MailRecipient.eid
    ).join(
        Contact, MailRecipient.uid == Contact.uid
    ).filter(
        Email.eid == email_id,
        Email.uid == user_id
    ).group_by(Email.eid).first()
    
    if email_data:
        email, recipients = email_data
        return {
            "eid": email.eid,
            "title": email.title,
            "content": email.textbody,
            "recipient_emails": recipients.split(',') if recipients else [],
            "create_time": email.create_time.strftime("%Y-%m-%d %H:%M"),
            "type": "sent"
        }
    
    return {"error": "邮件不存在或无权访问"}


# ==================== 获取联系人信息工具 ====================

@tool_registry.register(
    name="get_contacts",
    description="获取用户的联系人列表或搜索联系人",
    parameters={
        "type": "object",
        "properties": {
            "search_query": {
                "type": "string",
                "description": "搜索关键词（可选）"
            },
            "limit": {
                "type": "integer",
                "description": "返回数量限制，默认20"
            }
        },
        "required": []
    }
)
def get_contacts(
    user_id: int,
    search_query: str = None,
    limit: int = 20
) -> List[Dict]:
    """
    获取联系人工具
    """
    # 获取用户有邮件往来的联系人
    query = db.session.query(Contact).join(
        Email, or_(Email.uid == Contact.uid, Email.uid == user_id)
    ).filter(Contact.uid != user_id)
    
    if search_query:
        query = query.filter(
            or_(
                Contact.username.ilike(f'%{search_query}%'),
                Contact.email.ilike(f'%{search_query}%')
            )
        )
    
    contacts = query.distinct().limit(limit).all()
    
    return [
        {
            "uid": contact.uid,
            "username": contact.username,
            "email": contact.email
        }
        for contact in contacts
    ]


# ==================== 邮件统计工具 ====================

@tool_registry.register(
    name="get_email_statistics",
    description="获取邮件统计数据，如未读数量、发送数量等",
    parameters={
        "type": "object",
        "properties": {
            "stat_type": {
                "type": "string",
                "enum": ["unread", "sent_count", "received_count", "all"],
                "description": "统计类型"
            }
        },
        "required": ["stat_type"]
    }
)
def get_email_statistics(user_id: int, stat_type: str = "all") -> Dict:
    """
    获取邮件统计工具
    """
    result = {}
    
    if stat_type in ["unread", "all"]:
        unread_count = MailRecipient.query.filter_by(
            uid=user_id,
            is_read=False,
            is_deleted=False
        ).count()
        result["unread_count"] = unread_count
    
    if stat_type in ["sent_count", "all"]:
        sent_count = Email.query.filter_by(
            uid=user_id,
            is_deleted=False
        ).count()
        result["sent_count"] = sent_count
    
    if stat_type in ["received_count", "all"]:
        received_count = MailRecipient.query.filter_by(
            uid=user_id,
            is_deleted=False
        ).count()
        result["received_count"] = received_count
    
    return result


# ==================== 导出工具 Schema ====================

def get_tool_definitions() -> List[Dict]:
    """
    获取所有工具的定义，用于提供给大模型
    """
    return tool_registry.get_all_schemas()


def execute_tool(name: str, user_id: int, **kwargs) -> Dict[str, Any]:
    """
    执行工具的统一入口
    """
    # 将 user_id 注入到 kwargs 中
    return tool_registry.execute(name, user_id=user_id, **kwargs)
