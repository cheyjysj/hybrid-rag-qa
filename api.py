# api.py
import os
import sys
import json
import asyncio
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

sys.path.append(os.path.dirname(__file__))

from agent.agent_core import (
    load_rag_components,
    AgentState,
    router_node,
    llm_router_fallback,
    rewrite_node,
    retrieve_node,
)

# ── 全局初始化（与现有同步端点共享组件） ──
components = load_rag_components()
classifier = components["classifier"]
model = components["model"]
retrievers = components["retrievers"]
GENERATE_SYSTEM_PROMPT = model  # 复用 model 配置中的 prompt

# 同步端点所用的编译后 agent（保持原有功能不变）
from agent.agent_core import create_agent_instance
agent = create_agent_instance()

# ── 对话记忆（流式端点专用） ──
# 支持 Redis / 内存 两种后端，通过环境变量 MEMORY_BACKEND 切换
from memory import create_conversation_memory

_conversation_memories = create_conversation_memory()

def _get_memory(session_id: str) -> list:
    return _conversation_memories.get_recent(session_id)

def _append_memory(session_id: str, role: str, content: str):
    _conversation_memories.append(session_id, role, content)

# ── 快应用 ──
app = FastAPI(
    title="多领域知识分类问答助手 API",
    description="混合架构：Python RAG Engine + Next.js 前端",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 数据模型 ──
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

class ChatResponse(BaseModel):
    reply: str

# ================================================================
#  端点 1: 原有同步端点（保持向后兼容）
# ================================================================
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        config = {"configurable": {"thread_id": req.session_id}}
        response = agent.invoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
        reply = response["messages"][-1].content
        return ChatResponse(reply=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ================================================================
#  端点 2: 流式端点（供 Next.js AI SDK 消费）
# ================================================================
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_generator():
        query = req.message
        session_id = req.session_id

        try:
            # ── 阶段 1: 路由 ──
            state = AgentState(messages=[HumanMessage(content=query)])
            if classifier is not None:
                state = router_node(state, classifier, model)
            else:
                state = llm_router_fallback(state, model)
            yield _sse_status("router", state["router_decision"])

            # ── 阶段 2: 查询重写 ──
            state = rewrite_node(state, model)
            yield _sse_status("rewrite", state["rewritten_queries"])

            # ── 阶段 3: 混合检索 ──
            state = retrieve_node(state, retrievers)
            retrieved_docs = state.get("retrieved_docs", "未找到相关信息。")
            yield _sse_context(retrieved_docs)

            # ── 阶段 4: 流式生成 ──
            # 拼接对话历史（最近 N 轮）
            memory = _get_memory(session_id)
            history_text = ""
            for msg in memory:
                role_label = "用户" if msg["role"] == "user" else "助手"
                history_text += f"{role_label}: {msg['content']}\n"

            prompt = f"""你是一个知识丰富的助手。根据以下检索到的文档内容回答用户的问题。
**严格规则**：
- 只基于文档内容回答，不要编造任何信息，也不要补充文档外的常识。
- 如果文档中没有明确给出答案，请明确说"文档中未提供"。

【检索到的文档】
{retrieved_docs}

【对话历史】
{history_text}

【用户问题】
{query}
"""
            # 记录用户消息到记忆
            _append_memory(session_id, "user", query)

            # 开始流式生成
            full_answer = ""
            async for chunk in model.astream([HumanMessage(content=prompt)]):
                if chunk.content:
                    full_answer += chunk.content
                    yield _sse_text(chunk.content)

            # 记录助手回复到记忆
            _append_memory(session_id, "assistant", full_answer)

            # 流结束信号
            yield _sse_done()

        except Exception as e:
            yield _sse_error(str(e))
            import traceback
            traceback.print_exc()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )


# ── SSE 辅助函数 ──
def _sse_text(text: str) -> str:
    """文本 token"""
    return f"data: {json.dumps({'type': 'text', 'content': text})}\n\n"

def _sse_status(phase: str, data) -> str:
    """阶段状态"""
    return f"data: {json.dumps({'type': 'status', 'phase': phase, 'data': data})}\n\n"

def _sse_context(docs: str) -> str:
    """检索到的文档（截断显示）"""
    preview = docs[:500] + ("..." if len(docs) > 500 else "")
    return f"data: {json.dumps({'type': 'context', 'documents': preview})}\n\n"

def _sse_done() -> str:
    """流结束"""
    return f"data: {json.dumps({'type': 'done'})}\n\n"

def _sse_error(msg: str) -> str:
    """错误"""
    return f"data: {json.dumps({'type': 'error', 'message': msg})}\n\n"


# ── 健康检查 ──
@app.get("/health")
async def health():
    return {"status": "ok", "components": list(components.keys())}
