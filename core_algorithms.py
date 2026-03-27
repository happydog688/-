"""
科研选题副驾子系统 - 核心算法实现

本文件包含系统的核心算法伪代码实现，包括：
1. 意图解析算法
2. 文献检索与排序算法
3. 研究方向聚类算法
4. 选题推荐算法
5. 证据链验证算法

注：本文件为伪代码，用于展示算法逻辑，不可直接运行。
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
import numpy as np
from datetime import datetime

# ============== 数据结构定义 ==============

class InputType(Enum):
    INTEREST_KEYWORDS = "interest_keywords"
    PROBLEM_DOMAIN = "problem_domain"
    VAGUE_IDEA = "vague_idea"

@dataclass
class Paper:
    """论文数据结构"""
    id: str
    title: str
    authors: List[str]
    year: int
    venue: str
    abstract: str
    keywords: List[str]
    citation_count: int
    references: List[str]
    cited_by: List[str]
    embedding: Optional[np.ndarray] = None
    
    @property
    def recency_score(self) -> float:
        """时效性得分：越新的论文得分越高"""
        current_year = datetime.now().year
        years_ago = current_year - self.year
        return max(0, 1 - years_ago * 0.1)  # 每年衰减10%
    
    @property
    def influence_score(self) -> float:
        """影响力得分：基于引用数"""
        # 对数归一化
        return min(1.0, np.log1p(self.citation_count) / 10)

@dataclass
class ResearchDirection:
    """研究方向"""
    id: int
    topic: str
    papers: List[Paper]
    centroid: np.ndarray
    trend: str  # "rising" | "stable" | "declining"

@dataclass
class Topic:
    """选题建议"""
    title: str
    description: str
    research_questions: List[str]
    evidence_papers: List[Paper]
    feasibility_score: float
    innovation_score: float
    overall_score: float

# ============== 1. 意图解析算法 ==============

class IntentParser:
    """
    意图解析器：将用户模糊输入转化为结构化研究意图
    """
    
    def __init__(self, llm_client, discipline_taxonomy):
        self.llm = llm_client
        self.taxonomy = discipline_taxonomy
    
    def parse(self, user_input: str) -> Dict:
        """
        解析用户输入
        
        核心步骤：
        1. 输入类型分类
        2. 关键词提取
        3. 学科领域识别
        4. 检索查询生成
        """
        # Step 1: 调用 LLM 进行语义理解
        prompt = f"""
        分析以下用户研究意图，提取结构化信息：
        
        用户输入：{user_input}
        
        请输出JSON格式：
        {{
            "input_type": "interest_keywords|problem_domain|vague_idea",
            "keywords": ["关键词1", "关键词2"],
            "discipline": "学科领域",
            "sub_discipline": "子领域",
            "research_scenario": "具体应用场景",
            "clarification_questions": ["需要澄清的问题"]
        }}
        """
        
        llm_response = self.llm.complete(prompt)
        parsed = self._parse_llm_response(llm_response)
        
        # Step 2: 关键词扩展（同义词、相关词）
        expanded_keywords = self._expand_keywords(parsed["keywords"])
        
        # Step 3: 生成检索查询
        search_queries = self._generate_search_queries(
            expanded_keywords,
            parsed["discipline"]
        )
        
        return {
            "input_type": parsed["input_type"],
            "keywords": expanded_keywords,
            "discipline": parsed["discipline"],
            "search_queries": search_queries,
            "clarification_needed": parsed.get("clarification_questions", [])
        }
    
    def _expand_keywords(self, keywords: List[str]) -> List[str]:
        """
        关键词扩展：添加同义词、缩写、相关术语
        
        示例：
        输入：["深度学习", "医学影像"]
        输出：["深度学习", "deep learning", "医学影像", "medical imaging", 
               "CNN", "神经网络", "影像分割", "image segmentation"]
        """
        expanded = list(keywords)
        
        # 同义词词典（实际应从知识库获取）
        synonym_map = {
            "深度学习": ["deep learning", "神经网络", "neural network"],
            "医学影像": ["medical imaging", "medical image"],
            "分割": ["segmentation", "图像分割"],
            # ... 更多映射
        }
        
        for kw in keywords:
            if kw in synonym_map:
                expanded.extend(synonym_map[kw])
        
        return list(set(expanded))
    
    def _generate_search_queries(self, keywords: List[str], 
                                  discipline: str) -> List[str]:
        """
        生成检索查询组合
        
        策略：
        1. 核心关键词组合
        2. 添加综述限定词
        3. 添加方法限定词
        """
        queries = []
        
        # 核心组合（取前3个关键词）
        if len(keywords) >= 2:
            queries.append(" ".join(keywords[:3]))
        
        # 综述类查询
        for kw in keywords[:3]:
            queries.append(f"{kw} survey")
            queries.append(f"{kw} review")
        
        # 方法类查询
        method_keywords = ["method", "approach", "framework", "model"]
        for kw in keywords[:2]:
            for method in method_keywords:
                queries.append(f"{kw} {method}")
        
        return queries[:10]  # 限制查询数量

# ============== 2. 文献检索与排序算法 ==============

class LiteratureSearcher:
    """
    文献检索器：多源检索、去重、排序
    """
    
    def __init__(self, data_sources: List):
        self.sources = data_sources
    
    async def search(self, queries: List[str], 
                     max_papers: int = 100) -> List[Paper]:
        """
        执行检索并合并结果
        """
        all_papers = []
        
        # 并行检索各数据源
        for source in self.sources:
            for query in queries:
                papers = await source.search(query, limit=50)
                all_papers.extend(papers)
        
        # 去重（基于论文ID）
        unique_papers = self._deduplicate(all_papers)
        
        # 筛选和排序
        filtered = self._filter_papers(unique_papers)
        ranked = self._rank_papers(filtered)
        
        return ranked[:max_papers]
    
    def _filter_papers(self, papers: List[Paper]) -> List[Paper]:
        """
        文献筛选规则
        """
        current_year = datetime.now().year
        filtered = []
        
        for paper in papers:
            # 时间筛选：保留近5年
            if paper.year < current_year - 5:
                continue
            
            # 引用筛选：核心论文引用>10，新论文可放宽
            if paper.year >= current_year - 1:
                # 最新论文不设门槛
                pass
            elif paper.citation_count < 10:
                continue
            
            # 相关性筛选：标题或摘要包含关键词
            # （实际应使用语义相似度）
            
            filtered.append(paper)
        
        return filtered
    
    def _rank_papers(self, papers: List[Paper]) -> List[Paper]:
        """
        文献排序算法
        
        排序因子：
        1. 引用影响力（40%）
        2. 时效性（30%）
        3. 来源权威度（20%）
        4. 相关性（10%）
        """
        TOP_VENUES = {"Nature", "Science", "CVPR", "ICCV", "NeurIPS", "ICML"}
        
        scores = []
        for paper in papers:
            # 引用影响力
            influence = paper.influence_score
            
            # 时效性
            recency = paper.recency_score
            
            # 来源权威度
            authority = 1.0 if paper.venue in TOP_VENUES else 0.5
            
            # 综合得分
            total = 0.4 * influence + 0.3 * recency + 0.2 * authority + 0.1 * 0.5
            
            scores.append((paper, total))
        
        # 按得分降序排序
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return [p for p, s in scores]

# ============== 3. 研究方向聚类算法 ==============

class DirectionAnalyzer:
    """
    研究方向分析器：聚类分析、趋势识别
    """
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
    
    def analyze(self, papers: List[Paper]) -> List[ResearchDirection]:
        """
        分析研究方向
        
        核心步骤：
        1. 提取论文语义向量
        2. 聚类分析
        3. 提取每个聚类的主题
        4. 分析趋势
        """
        # Step 1: 提取语义向量
        embeddings = self._get_embeddings(papers)
        
        # Step 2: 聚类（谱聚类）
        n_clusters = min(5, len(papers) // 10)  # 动态确定聚类数
        labels = self._spectral_clustering(embeddings, n_clusters)
        
        # Step 3: 构建研究方向
        directions = []
        for cluster_id in range(n_clusters):
            cluster_papers = [p for p, l in zip(papers, labels) 
                             if l == cluster_id]
            
            if len(cluster_papers) < 3:
                continue
            
            # 提取主题
            topic = self._extract_topic(cluster_papers)
            
            # 计算聚类中心
            cluster_embeddings = embeddings[labels == cluster_id]
            centroid = np.mean(cluster_embeddings, axis=0)
            
            # 分析趋势
            trend = self._analyze_trend(cluster_papers)
            
            direction = ResearchDirection(
                id=cluster_id,
                topic=topic,
                papers=cluster_papers,
                centroid=centroid,
                trend=trend
            )
            directions.append(direction)
        
        return directions
    
    def _get_embeddings(self, papers: List[Paper]) -> np.ndarray:
        """
        获取论文语义向量（基于摘要）
        """
        texts = [f"{p.title} {p.abstract}" for p in papers]
        embeddings = self.embedding_model.encode(texts)
        return np.array(embeddings)
    
    def _spectral_clustering(self, embeddings: np.ndarray, 
                              n_clusters: int) -> np.ndarray:
        """
        谱聚类算法
        
        优势：对非凸形状聚类效果好
        """
        from sklearn.cluster import SpectralClustering
        
        # 计算相似度矩阵
        similarity = np.dot(embeddings, embeddings.T)
        
        # 谱聚类
        clustering = SpectralClustering(
            n_clusters=n_clusters,
            affinity='precomputed',
            random_state=42
        )
        labels = clustering.fit_predict(similarity)
        
        return labels
    
    def _extract_topic(self, papers: List[Paper]) -> str:
        """
        提取聚类主题
        
        方法：提取高频关键词 + LLM 总结
        """
        # 统计关键词频率
        keyword_freq = {}
        for paper in papers:
            for kw in paper.keywords:
                keyword_freq[kw] = keyword_freq.get(kw, 0) + 1
        
        # 取 Top 3 关键词
        top_keywords = sorted(keyword_freq.items(), 
                             key=lambda x: x[1], 
                             reverse=True)[:3]
        
        return " / ".join([kw for kw, _ in top_keywords])
    
    def _analyze_trend(self, papers: List[Paper]) -> str:
        """
        分析研究方向趋势
        
        方法：比较近2年论文占比
        """
        current_year = datetime.now().year
        
        recent_papers = [p for p in papers 
                        if p.year >= current_year - 2]
        recent_ratio = len(recent_papers) / len(papers)
        
        if recent_ratio > 0.4:
            return "rising"
        elif recent_ratio > 0.2:
            return "stable"
        else:
            return "declining"

# ============== 4. 选题推荐算法 ==============

class TopicRecommender:
    """
    选题推荐器：基于研究空白识别和可行性评估
    """
    
    def __init__(self, llm_client):
        self.llm = llm_client
    
    def recommend(self, direction: ResearchDirection, 
                  user_constraints: Dict) -> List[Topic]:
        """
        生成选题建议
        
        核心步骤：
        1. 识别研究空白
        2. 评估可行性
        3. 生成选题描述
        4. 计算推荐度
        """
        # Step 1: 识别研究空白
        gaps = self._identify_gaps(direction)
        
        # Step 2: 生成选题并评估
        topics = []
        for gap in gaps:
            # 可行性评估
            feasibility = self._assess_feasibility(gap, user_constraints)
            
            if feasibility < 0.5:
                continue  # 不可行的不推荐
            
            # 创新性评估
            innovation = self._assess_innovation(gap, direction)
            
            # 生成选题描述
            topic_description = self._generate_description(gap, direction)
            
            # 计算综合得分
            # 新手优先考虑可行性
            overall = 0.5 * feasibility + 0.3 * innovation + 0.2 * 0.5
            
            topic = Topic(
                title=self._generate_title(gap),
                description=topic_description,
                research_questions=self._generate_questions(gap),
                evidence_papers=gap.evidence_papers,
                feasibility_score=feasibility,
                innovation_score=innovation,
                overall_score=overall
            )
            topics.append(topic)
        
        # 按综合得分排序
        topics.sort(key=lambda t: t.overall_score, reverse=True)
        
        return topics[:3]  # 返回 Top 3
    
    def _identify_gaps(self, direction: ResearchDirection) -> List:
        """
        识别研究空白
        
        方法：
        1. 分析论文方法的局限性
        2. 找到未充分探索的组合
        3. 识别实际应用缺口
        """
        prompt = f"""
        分析以下研究方向的研究空白：
        
        研究方向：{direction.topic}
        相关论文：{len(direction.papers)} 篇
        
        论文标题列表：
        {[p.title for p in direction.papers[:10]]}
        
        请识别：
        1. 方法层面的空白（未被充分探索的方法组合）
        2. 应用层面的空白（未被充分研究的场景）
        3. 数据层面的空白（缺少特定数据集的验证）
        
        输出JSON格式：
        {{
            "gaps": [
                {{
                    "type": "method|application|data",
                    "description": "空白描述",
                    "evidence": "证据说明",
                    "potential_contribution": "潜在贡献"
                }}
            ]
        }}
        """
        
        response = self.llm.complete(prompt)
        gaps = self._parse_gaps(response)
        
        return gaps
    
    def _assess_feasibility(self, gap, constraints: Dict) -> float:
        """
        可行性评估
        
        评估维度：
        1. 数据可获取性（40%）
        2. 计算资源需求（30%）
        3. 技术成熟度（20%）
        4. 时间可行性（10%）
        """
        score = 0
        
        # 数据可获取性
        if gap.data_availability == "public":
            score += 0.4
        elif gap.data_availability == "request":
            score += 0.3
        else:
            score += 0.1
        
        # 计算资源需求
        if constraints.get("gpu") == "multi":
            score += 0.3
        elif constraints.get("gpu") == "single":
            if gap.compute_demand == "high":
                score += 0.1
            else:
                score += 0.25
        else:
            if gap.compute_demand == "low":
                score += 0.2
            else:
                score += 0.05
        
        # 技术成熟度
        if gap.method_maturity == "mature":
            score += 0.2
        elif gap.method_maturity == "developing":
            score += 0.1
        else:
            score += 0.05
        
        # 时间可行性
        if constraints.get("time") == "1year":
            score += 0.1
        elif constraints.get("time") == "6months":
            score += 0.07
        else:
            score += 0.04
        
        return score
    
    def _assess_innovation(self, gap, direction: ResearchDirection) -> float:
        """
        创新性评估
        
        方法：基于该方向论文数量和增长趋势
        """
        # 论文数量越少，创新空间越大
        paper_count = len(direction.papers)
        density_score = max(0, 1 - paper_count / 100)
        
        # 趋势上升的方向创新机会更多
        if direction.trend == "rising":
            trend_score = 0.8
        elif direction.trend == "stable":
            trend_score = 0.5
        else:
            trend_score = 0.3
        
        return 0.6 * density_score + 0.4 * trend_score

# ============== 5. 证据链验证算法 ==============

class EvidenceChainValidator:
    """
    证据链验证器：确保每个选题建议都有充分的文献支撑
    """
    
    def validate(self, topic: Topic) -> Dict:
        """
        验证选题的证据链
        
        验证项目：
        1. 方法基础是否存在
        2. 研究空白是否有证据
        3. 可行性是否有支撑
        4. 是否存在结论冲突
        """
        results = {
            "is_valid": True,
            "warnings": [],
            "errors": [],
            "confidence": 1.0
        }
        
        # 检查方法基础
        method_papers = [p for p in topic.evidence_papers 
                        if p.citation_count > 50]
        if len(method_papers) < 2:
            results["warnings"].append("方法基础论文不足（建议至少2篇高被引论文）")
            results["confidence"] *= 0.8
        
        # 检查时效性
        current_year = datetime.now().year
        recent_papers = [p for p in topic.evidence_papers 
                        if p.year >= current_year - 2]
        if len(recent_papers) < 3:
            results["warnings"].append("近期文献支撑不足")
            results["confidence"] *= 0.9
        
        # 检查冲突
        conflicts = self._detect_conflicts(topic.evidence_papers)
        if conflicts:
            results["warnings"].append(f"发现{len(conflicts)}处结论冲突")
            results["confidence"] *= 0.85
        
        # 检查完整性
        if len(topic.evidence_papers) < 5:
            results["warnings"].append("证据链不完整，建议补充更多文献")
            results["confidence"] *= 0.9
        
        # 最终判断
        if results["confidence"] < 0.6:
            results["is_valid"] = False
            results["errors"].append("证据链可信度过低，建议重新分析")
        
        return results
    
    def _detect_conflicts(self, papers: List[Paper]) -> List[Dict]:
        """
        检测论文之间的结论冲突
        
        方法：基于摘要的语义分析
        """
        conflicts = []
        
        # 使用 LLM 分析结论冲突
        # （简化实现：实际应更精细）
        
        return conflicts

# ============== 6. 主工作流编排 ==============

class TopicSelectionWorkflow:
    """
    选题工作流编排器
    """
    
    def __init__(self, config):
        self.intent_parser = IntentParser(config.llm, config.taxonomy)
        self.searcher = LiteratureSearcher(config.data_sources)
        self.analyzer = DirectionAnalyzer(config.embedding_model)
        self.recommender = TopicRecommender(config.llm)
        self.validator = EvidenceChainValidator()
    
    async def run(self, user_input: str, 
                  user_constraints: Dict) -> Dict:
        """
        执行完整工作流
        """
        # Step 1: 意图解析
        intent = self.intent_parser.parse(user_input)
        
        # Step 2: 文献检索
        papers = await self.searcher.search(intent["search_queries"])
        
        # Step 3: 方向分析
        directions = self.analyzer.analyze(papers)
        
        # Step 4: 选题推荐（针对每个方向）
        all_topics = []
        for direction in directions:
            topics = self.recommender.recommend(direction, user_constraints)
            all_topics.extend(topics)
        
        # Step 5: 验证证据链
        for topic in all_topics:
            validation = self.validator.validate(topic)
            topic.validation = validation
        
        # Step 6: 最终排序和返回
        all_topics.sort(key=lambda t: t.overall_score, reverse=True)
        
        return {
            "intent": intent,
            "papers_count": len(papers),
            "directions": directions,
            "recommended_topics": all_topics[:3]
        }

# ============== 完整数据结构定义 ==============

@dataclass
class UserInput:
    """用户输入"""
    input_type: InputType
    content: str
    discipline: Optional[str] = None
    time_constraint: Optional[str] = None

@dataclass
class ParsedIntent:
    """解析后的研究意图"""
    input_type: InputType
    keywords: List[str]
    discipline: str
    search_queries: List[str]
    clarification_needed: List[str]

@dataclass
class CitationNode:
    """引用关系节点"""
    paper_id: str          # 论文唯一标识
    title: str
    authors: List[str]
    year: int
    venue: str             # 发表会议/期刊
    citation_count: int
    references: List[str]  # 该论文引用的论文ID
    cited_by: List[str]    # 引用该论文的论文ID
    abstract: str
    keywords: List[str]
    tldr: str              # Semantic Scholar 自动生成的摘要
    influence_score: float # 影响力评分
    is_highly_cited: bool  # 是否高被引

@dataclass
class EvidenceChain:
    """证据链"""
    method_foundation: List[Paper]  # 方法基础
    gap_evidence: List[Paper]       # 研究空白证据
    feasibility_evidence: List[Paper]  # 可行性证据
    
    def validate(self) -> List[dict]:
        """验证证据链完整性"""
        results = []
        
        if len(self.method_foundation) < 2:
            results.append({
                "type": "warning",
                "message": "方法基础论文不足（建议至少2篇高被引论文）"
            })
        
        if len(self.gap_evidence) < 1:
            results.append({
                "type": "error",
                "message": "未找到明确的研究空白证据"
            })
        
        if len(self.feasibility_evidence) < 1:
            results.append({
                "type": "warning",
                "message": "可行性分析缺少数据/资源支撑"
            })
        
        return results

@dataclass
class TopicReport:
    """选题建议报告"""
    recommended_topics: List[Topic]
    direction_overview: List[ResearchDirection]
    literature_summary: dict
    decision_rationale: str
    confirmation_items: List[str]
    generated_at: str


# ============== RESTful API 接口定义 ==============

"""
API 接口规范

1. 创建选题会话
--------------------
POST /api/v1/sessions

Request Body:
{
    "input_type": "interest_keywords",
    "content": "深度学习在医学影像中的应用",
    "discipline": "计算机科学",
    "time_constraint": "6个月"
}

Response:
{
    "session_id": "sess_12345",
    "status": "intent_parsing",
    "clarification_questions": [
        "您更偏向诊断辅助还是影像分割？"
    ]
}


2. 确认意图
--------------------
POST /api/v1/sessions/{session_id}/confirm-intent

Request Body:
{
    "answers": ["影像分割"]
}

Response:
{
    "status": "literature_searching",
    "estimated_time": 30
}


3. 获取检索结果
--------------------
GET /api/v1/sessions/{session_id}/papers

Response:
{
    "papers": [
        {
            "id": "paper_001",
            "title": "TransUNet: Transformers Make Strong Encoders...",
            "authors": ["Chen et al."],
            "year": 2021,
            "venue": "arXiv",
            "citation_count": 2345,
            "abstract": "..."
        }
    ],
    "total": 127,
    "directions": [
        {
            "id": 1,
            "topic": "基于深度学习的医学影像分割",
            "paper_count": 45
        }
    ]
}


4. 选择研究方向
--------------------
POST /api/v1/sessions/{session_id}/select-directions

Request Body:
{
    "direction_ids": [1, 2]
}

Response:
{
    "status": "comparing",
    "comparison_matrix": {
        "direction_1": {
            "研究价值": 4.0,
            "可行性": 4.5,
            "竞争态势": 3.5,
            "新手友好度": 4.0
        },
        "direction_2": {
            "研究价值": 4.5,
            "可行性": 3.5,
            "竞争态势": 4.0,
            "新手友好度": 3.0
        }
    }
}


5. 获取选题建议
--------------------
GET /api/v1/sessions/{session_id}/topics

Response:
{
    "topics": [
        {
            "id": "topic_1",
            "title": "基于Vision Transformer的轻量级医学影像分割",
            "description": "研究如何将Vision Transformer轻量化应用于医学影像分割任务...",
            "research_questions": [
                "如何在保持分割精度的同时降低模型参数量？",
                "轻量化策略对Transformer特征提取能力的影响？"
            ],
            "feasibility_score": 0.85,
            "innovation_score": 0.75,
            "overall_score": 4.2,
            "evidence_chain": {
                "method_foundation": ["paper_001", "paper_002"],
                "gap_evidence": ["paper_003"],
                "feasibility_evidence": ["paper_004"]
            }
        }
    ]
}


6. 确认选题
--------------------
POST /api/v1/sessions/{session_id}/confirm-topic

Request Body:
{
    "topic_id": "topic_1",
    "modifications": "希望更偏向肺部CT影像"
}

Response:
{
    "status": "completed",
    "report_url": "/api/v1/sessions/sess_12345/report"
}


7. 导出报告
--------------------
GET /api/v1/sessions/{session_id}/report

Query Parameters:
- format: "markdown" | "pdf" | "word"

Response: 
- Markdown/PDF/Word 文件下载
"""


# ============== 使用示例 ==============

if __name__ == "__main__":
    # 伪代码示例：实际运行需要配置依赖
    
    # 用户输入
    user_input = "深度学习在医学影像中的应用"
    user_constraints = {
        "gpu": "single",
        "time": "6months",
        "preference": "application"
    }
    
    # 创建工作流（需要注入配置）
    # workflow = TopicSelectionWorkflow(config)
    
    # 执行
    # result = await workflow.run(user_input, user_constraints)
    
    # 输出
    # print(f"推荐选题：{result['recommended_topics'][0].title}")
    
    pass
