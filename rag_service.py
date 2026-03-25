# rag_service.py
"""
RAG (Retrieval-Augmented Generation) 服务模块
将历史邮件作为知识库，通过向量检索召回相关邮件内容
"""
import hashlib
import os
from typing import List, Dict, Tuple
import threading

from models import db, Email, Contact, MailRecipient
from sqlalchemy import or_, and_, func

# 设置 HuggingFace 镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 尝试导入向量数据库相关库
try:
    import faiss
    import numpy as np
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("FAISS not available, using fallback text matching")

# 尝试导入嵌入模型
EMBEDDING_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDING_AVAILABLE = True
except ImportError:
    print("SentenceTransformers not available, using fallback embedding")


class EmbeddingService:
    """
    文本嵌入服务
    将文本转换为向量表示
    支持多种嵌入方式：本地模型、DeepSeek API、哈希回退
    """
    
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", use_local_model: bool = True):
        """
        初始化嵌入模型
        使用多语言模型以支持中文
        
        Args:
            model_name: 模型名称
            use_local_model: 是否尝试加载本地模型，False 则直接使用哈希回退
        """
        self.model = None
        self.model_name = model_name
        self.dimension = 384  # MiniLM 模型的默认维度
        self.use_fallback = True  # 默认使用回退方案
        
        if not use_local_model:
            print("使用哈希回退方案（跳过模型加载）")
            return
            
        if EMBEDDING_AVAILABLE:
            try:
                print(f"正在加载嵌入模型: {model_name}")
                print(f"HuggingFace 镜像: {os.environ.get('HF_ENDPOINT', 'default')}")
                
                self.model = SentenceTransformer(model_name)
                self.dimension = self.model.get_sentence_embedding_dimension()
                self.use_fallback = False
                print(f"✓ 嵌入模型加载成功，维度: {self.dimension}")
            except Exception as e:
                print(f"✗ 嵌入模型加载失败: {e}")
                print("将使用哈希回退方案")
                self.model = None
        else:
            print("SentenceTransformers 未安装，使用哈希回退方案")
    
    def encode(self, texts: List[str]) -> List[List[float]]:
        """
        将文本列表编码为向量
        """
        if self.model:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
        else:
            # 回退：使用简单的哈希模拟向量
            return self._hash_embedding(texts)
    
    def encode_single(self, text: str) -> List[float]:
        """
        编码单个文本
        """
        return self.encode([text])[0]
    
    def _hash_embedding(self, texts: List[str]) -> List[List[float]]:
        """
        回退方案：使用哈希函数生成伪向量
        """
        embeddings = []
        for text in texts:
            # 使用 MD5 哈希生成固定长度的向量
            hash_obj = hashlib.md5(text.encode('utf-8'))
            hash_bytes = hash_obj.digest()
            # 扩展到目标维度
            extended = hash_bytes * (self.dimension // 16 + 1)
            embedding = [float(b) / 255.0 - 0.5 for b in extended[:self.dimension]]
            embeddings.append(embedding)
        return embeddings


class VectorStore:
    """
    向量存储服务
    使用 FAISS 进行高效的向量相似度搜索
    """
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = None
        self.id_map: Dict[int, int] = {}  # FAISS 索引 -> 邮件 ID
        self.reverse_id_map: Dict[int, int] = {}  # 邮件 ID -> FAISS 索引
        self.lock = threading.Lock()
        
        if FAISS_AVAILABLE:
            # 使用内积相似度（适合归一化的向量）
            self.index = faiss.IndexFlatIP(dimension)
    
    def add_vectors(self, vectors: List[List[float]], email_ids: List[int]):
        """
        添加向量到索引
        """
        with self.lock:
            if not FAISS_AVAILABLE or not vectors:
                return
            
            vectors_np = np.array(vectors, dtype=np.float32)
            # 归一化向量
            faiss.normalize_L2(vectors_np)
            
            start_idx = self.index.ntotal
            self.index.add(vectors_np)
            
            # 更新 ID 映射
            for i, email_id in enumerate(email_ids):
                idx = start_idx + i
                self.id_map[idx] = email_id
                self.reverse_id_map[email_id] = idx
    
    def search(self, query_vector: List[float], k: int = 5) -> List[Tuple[int, float]]:
        """
        搜索最相似的 k 个向量
        返回 [(email_id, similarity_score), ...]
        """
        if not FAISS_AVAILABLE or self.index.ntotal == 0:
            return []
        
        query_np = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(query_np)
        
        distances, indices = self.index.search(query_np, min(k, self.index.ntotal))
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0 and idx in self.id_map:
                email_id = self.id_map[idx]
                similarity = float(distances[0][i])
                results.append((email_id, similarity))
        
        return results
    
    def remove_vector(self, email_id: int):
        """
        从索引中移除向量（FAISS 不支持直接删除，标记为无效）
        """
        with self.lock:
            if email_id in self.reverse_id_map:
                idx = self.reverse_id_map[email_id]
                del self.id_map[idx]
                del self.reverse_id_map[email_id]
    
    def clear(self):
        """
        清空索引
        """
        with self.lock:
            if FAISS_AVAILABLE:
                self.index = faiss.IndexFlatIP(self.dimension)
            self.id_map.clear()
            self.reverse_id_map.clear()


class FallbackTextMatcher:
    """
    回退方案：基于文本匹配的相似度搜索
    当 FAISS 不可用时使用
    """
    
    def __init__(self):
        self.email_texts: Dict[int, str] = {}  # email_id -> text content
        self.lock = threading.Lock()
    
    def add_email(self, email_id: int, text: str):
        """添加邮件文本"""
        with self.lock:
            self.email_texts[email_id] = text.lower()
    
    def search(self, query: str, k: int = 5) -> List[Tuple[int, float]]:
        """
        基于关键词匹配的搜索
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        scores = []
        for email_id, text in self.email_texts.items():
            text_words = set(text.split())
            # Jaccard 相似度
            intersection = len(query_words & text_words)
            union = len(query_words | text_words)
            similarity = intersection / union if union > 0 else 0
            scores.append((email_id, similarity))
        
        # 按相似度排序
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
    
    def remove_email(self, email_id: int):
        """移除邮件"""
        with self.lock:
            self.email_texts.pop(email_id, None)
    
    def clear(self):
        """清空"""
        with self.lock:
            self.email_texts.clear()


class RAGService:
    """
    RAG 服务主类
    管理邮件索引、向量化和检索
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        """单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, storage_path: str = None, use_local_embedding: bool = True):
        """
        初始化 RAG 服务
        
        Args:
            storage_path: 存储路径
            use_local_embedding: 是否尝试加载本地嵌入模型
        """
        if hasattr(self, '_initialized'):
            return
        
        self.storage_path = storage_path or os.path.join(os.path.dirname(__file__), 'rag_storage')
        self.embedding_service = EmbeddingService(use_local_model=use_local_embedding)
        
        # 初始化向量存储或回退文本匹配器
        if FAISS_AVAILABLE:
            self.vector_store = VectorStore(self.embedding_service.dimension)
        else:
            self.vector_store = None
            self.text_matcher = FallbackTextMatcher()
        
        # 邮件缓存
        self.email_cache: Dict[int, Dict] = {}
        
        self._initialized = True
    
    def index_user_emails(self, user_id: int) -> int:
        """
        为用户建立邮件索引
        返回索引的邮件数量
        """
        # 获取用户的所有邮件
        # 收到的邮件
        received_emails = db.session.query(
            Email, Contact.email.label('sender_email'), Contact.username.label('sender_name')
        ).join(
            Contact, Contact.uid == Email.uid
        ).join(
            MailRecipient, MailRecipient.eid == Email.eid
        ).filter(
            MailRecipient.uid == user_id,
            MailRecipient.is_deleted == False
        ).all()
        
        # 发送的邮件
        sent_emails = db.session.query(
            Email, func.group_concat(Contact.email).label('recipient_emails')
        ).join(
            MailRecipient, Email.eid == MailRecipient.eid
        ).join(
            Contact, MailRecipient.uid == Contact.uid
        ).filter(
            Email.uid == user_id,
            Email.is_deleted == False
        ).group_by(Email.eid).all()
        
        emails_to_index = []
        email_ids = []
        
        for email, sender_email, sender_name in received_emails:
            text = f"{email.title} {email.textbody}"
            emails_to_index.append(text)
            email_ids.append(email.eid)
            
            self.email_cache[email.eid] = {
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody,
                "sender_email": sender_email,
                "sender_name": sender_name,
                "create_time": email.create_time,
                "type": "received"
            }
        
        for email, recipients in sent_emails:
            text = f"{email.title} {email.textbody}"
            emails_to_index.append(text)
            email_ids.append(email.eid)
            
            self.email_cache[email.eid] = {
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody,
                "recipient_emails": recipients.split(',') if recipients else [],
                "create_time": email.create_time,
                "type": "sent"
            }
        
        if emails_to_index:
            if self.vector_store:
                # 使用向量存储
                vectors = self.embedding_service.encode(emails_to_index)
                self.vector_store.add_vectors(vectors, email_ids)
            else:
                # 使用文本匹配器
                for email_id, text in zip(email_ids, emails_to_index):
                    self.text_matcher.add_email(email_id, text)
        
        return len(emails_to_index)
    
    def search_similar_emails(
        self,
        query: str,
        user_id: int,
        k: int = 5,
        min_similarity: float = 0.3
    ) -> List[Dict]:
        """
        搜索与查询相关的历史邮件
        """
        results = []
        
        if self.vector_store:
            # 向量搜索
            query_vector = self.embedding_service.encode_single(query)
            search_results = self.vector_store.search(query_vector, k)
            
            for email_id, similarity in search_results:
                if similarity >= min_similarity and email_id in self.email_cache:
                    email_data = self.email_cache[email_id].copy()
                    email_data["similarity"] = similarity
                    results.append(email_data)
        else:
            # 文本匹配搜索
            search_results = self.text_matcher.search(query, k)
            
            for email_id, similarity in search_results:
                if similarity >= min_similarity and email_id in self.email_cache:
                    email_data = self.email_cache[email_id].copy()
                    email_data["similarity"] = similarity
                    results.append(email_data)
        
        return results
    
    def get_context_for_reply(
        self,
        original_email_content: str,
        sender_email: str,
        user_id: int,
        k: int = 3
    ) -> str:
        """
        获取用于回复生成的上下文
        返回格式化的相关历史邮件文本
        """
        # 搜索与原邮件相关的历史邮件
        similar_emails = self.search_similar_emails(
            query=original_email_content,
            user_id=user_id,
            k=k
        )
        
        # 搜索与发件人的历史往来邮件
        sender_emails = self._get_emails_with_sender(sender_email, user_id, limit=2)
        
        # 合并去重
        all_emails = []
        seen_eids = set()
        
        for email in similar_emails:
            if email["eid"] not in seen_eids:
                seen_eids.add(email["eid"])
                all_emails.append(email)
        
        for email in sender_emails:
            if email["eid"] not in seen_eids:
                seen_eids.add(email["eid"])
                all_emails.append(email)
        
        if not all_emails:
            return ""
        
        # 格式化上下文
        context_parts = ["以下是相关的历史邮件，供参考：\n"]
        for i, email in enumerate(all_emails[:5], 1):
            email_type = "收到的邮件" if email.get("type") == "received" else "发送的邮件"
            context_parts.append(f"--- 相关邮件 {i} ({email_type}) ---")
            context_parts.append(f"主题：{email.get('title', '无主题')}")
            context_parts.append(f"时间：{email.get('create_time', '')}")
            
            if email.get("type") == "received":
                context_parts.append(f"发件人：{email.get('sender_name', '')} <{email.get('sender_email', '')}>")
            else:
                context_parts.append(f"收件人：{', '.join(email.get('recipient_emails', []))}")
            
            content = email.get("content", "")
            if len(content) > 200:
                content = content[:200] + "..."
            context_parts.append(f"内容：{content}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def _get_emails_with_sender(
        self,
        sender_email: str,
        user_id: int,
        limit: int = 5
    ) -> List[Dict]:
        """
        获取与特定发件人的往来邮件
        """
        # 获取该发件人发送给用户的邮件
        emails = db.session.query(
            Email, Contact.username.label('sender_name')
        ).join(
            Contact, Contact.uid == Email.uid
        ).join(
            MailRecipient, MailRecipient.eid == Email.eid
        ).filter(
            Contact.email == sender_email,
            MailRecipient.uid == user_id,
            MailRecipient.is_deleted == False
        ).order_by(Email.create_time.desc()).limit(limit).all()
        
        results = []
        for email, sender_name in emails:
            results.append({
                "eid": email.eid,
                "title": email.title,
                "content": email.textbody,
                "sender_email": sender_email,
                "sender_name": sender_name,
                "create_time": email.create_time,
                "type": "received"
            })
        
        # 获取用户发送给该发件人的邮件
        sender_contact = Contact.query.filter_by(email=sender_email).first()
        if sender_contact:
            sent_emails = db.session.query(Email).join(
                MailRecipient, Email.eid == MailRecipient.eid
            ).filter(
                Email.uid == user_id,
                MailRecipient.uid == sender_contact.uid,
                Email.is_deleted == False
            ).order_by(Email.create_time.desc()).limit(limit).all()
            
            for email in sent_emails:
                results.append({
                    "eid": email.eid,
                    "title": email.title,
                    "content": email.textbody,
                    "recipient_emails": [sender_email],
                    "create_time": email.create_time,
                    "type": "sent"
                })
        
        return results
    
    def add_email_to_index(
        self,
        email_id: int,
        title: str,
        content: str,
        email_type: str = "received",
        sender_email: str = None,
        sender_name: str = None,
        recipient_emails: List[str] = None
    ):
        """
        添加新邮件到索引
        """
        text = f"{title} {content}"
        
        if self.vector_store:
            vector = self.embedding_service.encode_single(text)
            self.vector_store.add_vectors([vector], [email_id])
        else:
            self.text_matcher.add_email(email_id, text)
        
        self.email_cache[email_id] = {
            "eid": email_id,
            "title": title,
            "content": content,
            "sender_email": sender_email,
            "sender_name": sender_name,
            "recipient_emails": recipient_emails or [],
            "type": email_type
        }
    
    def remove_email_from_index(self, email_id: int):
        """
        从索引中移除邮件
        """
        if self.vector_store:
            self.vector_store.remove_vector(email_id)
        else:
            self.text_matcher.remove_email(email_id)
        
        self.email_cache.pop(email_id, None)
    
    def clear_user_index(self, user_id: int = None):
        """
        清空索引
        """
        if self.vector_store:
            self.vector_store.clear()
        else:
            self.text_matcher.clear()
        
        self.email_cache.clear()
    
    def get_stats(self) -> Dict:
        """
        获取索引统计信息
        """
        stats = {
            "total_emails": len(self.email_cache),
            "faiss_available": FAISS_AVAILABLE,
            "embedding_available": EMBEDDING_AVAILABLE
        }
        
        if self.vector_store:
            stats["indexed_vectors"] = self.vector_store.index.ntotal if self.vector_store.index else 0
        
        return stats


# 便捷函数
def get_rag_service(use_local_embedding: bool = True) -> RAGService:
    """
    获取 RAG 服务实例
    
    Args:
        use_local_embedding: 是否尝试加载本地嵌入模型，False 则直接使用哈希回退
    """
    return RAGService(use_local_embedding=use_local_embedding)
