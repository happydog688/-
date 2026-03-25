# agent/retrievers.py
"""
LangChain 检索器模块

负责：
- 向量存储管理
- RAG 检索
- 文档嵌入
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

# 尝试导入向量存储
try:
    from langchain_community.vectorstores import FAISS
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from agent.config import get_embeddings, get_llm


@dataclass
class EmailDocument:
    """邮件文档"""
    email_id: int
    title: str
    content: str
    sender: str
    recipient: str
    create_time: str
    metadata: Dict
    
    def to_document(self) -> Document:
        """转换为 LangChain Document"""
        return Document(
            page_content=f"主题：{self.title}\n内容：{self.content}",
            metadata={
                "email_id": self.email_id,
                "sender": self.sender,
                "recipient": self.recipient,
                "create_time": self.create_time,
                **self.metadata
            }
        )


class EmailRetriever(BaseRetriever):
    """
    邮件检索器
    
    支持基于用户历史邮件的检索
    """
    
    user_id: int = 0
    k: int = 5
    min_similarity: float = 0.3
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """检索相关文档"""
        # 从数据库获取用户邮件
        documents = self._fetch_user_emails()
        
        if not documents:
            return []
        
        # 简单的关键词匹配（如果没有向量存储）
        if not FAISS_AVAILABLE:
            return self._keyword_search(query, documents)
        
        # 使用向量存储进行语义搜索
        return self._vector_search(query, documents)
    
    def _fetch_user_emails(self) -> List[Document]:
        """从数据库获取用户邮件"""
        import sys
        sys.path.insert(0, '.')
        from models import Email, Contact, MailRecipient
        from sqlalchemy import or_
        
        documents = []
        
        # 获取用户发送的邮件
        sent_emails = Email.query.filter_by(
            uid=self.user_id,
            is_deleted=False
        ).limit(100).all()
        
        for email in sent_emails:
            doc = EmailDocument(
                email_id=email.eid,
                title=email.title,
                content=email.textbody[:500],
                sender="我",
                recipient="",
                create_time=email.create_time.strftime("%Y-%m-%d"),
                metadata={"type": "sent"}
            )
            documents.append(doc.to_document())
        
        # 获取用户收到的邮件
        received = MailRecipient.query.filter_by(
            uid=self.user_id,
            is_deleted=False
        ).limit(100).all()
        
        for rec in received:
            email = Email.query.get(rec.eid)
            if email:
                sender = Contact.query.get(email.uid)
                doc = EmailDocument(
                    email_id=email.eid,
                    title=email.title,
                    content=email.textbody[:500],
                    sender=sender.email if sender else "未知",
                    recipient="我",
                    create_time=email.create_time.strftime("%Y-%m-%d"),
                    metadata={"type": "received"}
                )
                documents.append(doc.to_document())
        
        return documents
    
    def _keyword_search(self, query: str, documents: List[Document]) -> List[Document]:
        """关键词搜索"""
        query_lower = query.lower()
        results = []
        
        for doc in documents:
            if query_lower in doc.page_content.lower():
                results.append(doc)
                if len(results) >= self.k:
                    break
        
        return results
    
    def _vector_search(self, query: str, documents: List[Document]) -> List[Document]:
        """向量搜索"""
        if not documents:
            return []
        
        try:
            embeddings = get_embeddings()
            vectorstore = FAISS.from_documents(documents, embeddings)
            results = vectorstore.similarity_search(query, k=self.k)
            return results
        except Exception as e:
            print(f"Vector search error: {e}")
            return self._keyword_search(query, documents)


class RAGService:
    """
    RAG 服务类
    
    管理向量索引和检索
    """
    
    _instances: Dict[int, "RAGService"] = {}
    
    def __init__(self, user_id: int):
        self.user_id = user_id
        self.retriever = EmailRetriever(user_id=user_id)
        self._indexed = False
    
    @classmethod
    def get_instance(cls, user_id: int) -> "RAGService":
        """获取实例（单例）"""
        if user_id not in cls._instances:
            cls._instances[user_id] = RAGService(user_id)
        return cls._instances[user_id]
    
    def index_emails(self) -> int:
        """
        索引用户邮件
        
        Returns:
            索引的邮件数量
        """
        documents = self.retriever._fetch_user_emails()
        self._indexed = True
        return len(documents)
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        """
        搜索相关邮件
        
        Args:
            query: 搜索查询
            k: 返回结果数量
        
        Returns:
            相关文档列表
        """
        self.retriever.k = k
        return self.retriever.invoke(query)
    
    def get_context(self, query: str, max_length: int = 1000) -> str:
        """
        获取检索上下文
        
        Args:
            query: 查询
            max_length: 最大长度
        
        Returns:
            格式化的上下文字符串
        """
        docs = self.search(query)
        
        if not docs:
            return ""
        
        contexts = []
        total_length = 0
        
        for doc in docs:
            context = f"【邮件】{doc.page_content}"
            if total_length + len(context) > max_length:
                break
            contexts.append(context)
            total_length += len(context)
        
        return "\n\n".join(contexts)


def create_retriever(user_id: int, k: int = 5) -> EmailRetriever:
    """
    创建邮件检索器
    
    Args:
        user_id: 用户ID
        k: 返回结果数量
    
    Returns:
        配置好的检索器
    """
    return EmailRetriever(user_id=user_id, k=k)


def get_rag_service(user_id: int) -> RAGService:
    """
    获取 RAG 服务
    
    Args:
        user_id: 用户ID
    
    Returns:
        RAG 服务实例
    """
    return RAGService.get_instance(user_id)
