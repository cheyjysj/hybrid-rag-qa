import { NextRequest } from "next/server";

/**
 * Next.js API 路由 —— 透明代理到 Python RAG 后端（SSE 流）
 *
 * 工作流程：
 * 1. `useChat` 发 POST 到此路由（含 messages 数组）
 * 2. 提取最后一条用户消息，转发给 Python `/chat/stream`
 * 3. 解析 Python 返回的 SSE 事件
 * 4. 仅将 `type: 'text'` 对应的文本内容流式返回给 `useChat`
 * 5. `type: 'done'` → 关闭流；`type: 'error'` → 抛出错误
 */
export async function POST(req: NextRequest) {
  const { messages } = await req.json();
  const lastMessage = messages[messages.length - 1]?.content || "";
  const sessionId = "default";

  const pythonUrl = process.env.PYTHON_API_URL || "http://localhost:8000";

  const response = await fetch(`${pythonUrl}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: lastMessage, session_id: sessionId }),
  });

  if (!response.ok) {
    return new Response(`Python backend error: ${response.statusText}`, {
      status: 502,
    });
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();

  const stream = new ReadableStream({
    async start(controller) {
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        // 保留不完整的行留在 buffer 中
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            const parsed = JSON.parse(line.slice(6));
            if (parsed.type === "text") {
              controller.enqueue(new TextEncoder().encode(parsed.content));
            } else if (parsed.type === "done") {
              controller.close();
              return;
            } else if (parsed.type === "error") {
              controller.error(new Error(parsed.message));
              return;
            }
            // status / context 事件跳过，不发给前端
          } catch {
            // 跳过格式异常的 JSON
          }
        }
      }
      controller.close();
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/plain",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    },
  });
}
