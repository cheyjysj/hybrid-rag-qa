# agent/tools.py
import sys
import os
from typing import Type, Dict, Any
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from knowledge_base.hybrid_retriever import HybridRetriever
from knowledge_base.wiki_hybrid_retriever import DomainAwareHybridRetriever


class KnowledgeBaseToolInput(BaseModel):
    query: str = Field(description="用户想查询的问题")


class KnowledgeBaseTool(BaseTool):
    name: str = "knowledge_base"
    description: str = "从本地知识库中检索相关信息（自动选择 domain 或 wiki 知识库）"
    args_schema: Type[BaseModel] = KnowledgeBaseToolInput

    def __init__(self, retrievers: Dict[str, Any]):
        super().__init__()
        self._retrievers = retrievers  # {"domain": HybridRetriever, "wiki": DomainAwareHybridRetriever}

    def _run(self, query: str, config: RunnableConfig = None) -> str:
        # 从 config 中获取路由决策（如果没有则默认 domain）
        router_decision = "domain"
        if config and "configurable" in config:
            router_decision = config["configurable"].get("router_decision", "domain")

        retriever = self._retrievers.get(router_decision, self._retrievers["domain"])

        try:
            results = retriever.hybrid_search(query, top_k=3)
            if not results:
                return "抱歉，没有找到相关的信息。"
            formatted = []
            for i, (doc_id, text, meta, score) in enumerate(results, 1):
                formatted.append(f"【片段{i}】\n{text}")
            return "\n\n".join(formatted)
        except Exception as e:
            return f"检索失败：{str(e)}"

    async def _arun(self, query: str, config: RunnableConfig = None) -> str:
        return self._run(query, config)