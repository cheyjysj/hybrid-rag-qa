"use client";

import { useChat } from "ai/react";
import { FormEvent, useRef, useEffect } from "react";

export default function Chat() {
  const { messages, input, handleInputChange, handleSubmit, isLoading, error, reload, stop } =
    useChat({
      api: "/api/chat",
      streamProtocol: "text",
    });

  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // 自动滚动到底部
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // 自动聚焦输入框
  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;
    handleSubmit(e);
  };

  return (
    <div className="flex flex-col h-screen bg-white dark:bg-zinc-900">
      {/* 头部 */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-900 shrink-0">
        <h1 className="text-lg font-semibold text-zinc-800 dark:text-zinc-100">
          📚 多领域知识问答助手
        </h1>
        {error && (
          <button
            onClick={() => reload()}
            className="text-sm text-red-500 hover:text-red-600 underline"
          >
            重试
          </button>
        )}
      </header>

      {/* 消息列表 */}
      <div className="flex-1 overflow-y-auto px-4 py-6 space-y-6">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-center text-zinc-400 dark:text-zinc-500">
            <div className="text-6xl mb-4">💬</div>
            <p className="text-lg font-medium">输入问题开始对话</p>
            <p className="text-sm mt-1">
              支持领域知识（人大数字经济）和通用百科知识
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-[80%] rounded-2xl px-4 py-3 whitespace-pre-wrap leading-relaxed ${
                msg.role === "user"
                  ? "bg-blue-600 text-white rounded-br-md"
                  : "bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-100 rounded-bl-md"
              }`}
            >
              {msg.content}
            </div>
          </div>
        ))}

        {isLoading && messages[messages.length - 1]?.role === "user" && (
          <div className="flex justify-start">
            <div className="max-w-[80%] rounded-2xl rounded-bl-md px-4 py-3 bg-zinc-100 dark:bg-zinc-800 text-zinc-400 dark:text-zinc-500">
              <span className="inline-flex gap-1">
                <span className="w-2 h-2 rounded-full bg-current animate-bounce" />
                <span
                  className="w-2 h-2 rounded-full bg-current animate-bounce"
                  style={{ animationDelay: "0.1s" }}
                />
                <span
                  className="w-2 h-2 rounded-full bg-current animate-bounce"
                  style={{ animationDelay: "0.2s" }}
                />
              </span>
            </div>
          </div>
        )}

        {error && (
          <div className="flex justify-center">
            <div className="bg-red-50 dark:bg-red-900/20 text-red-600 dark:text-red-400 rounded-lg px-4 py-3 text-sm border border-red-200 dark:border-red-800">
              {error.message || "请求失败，请检查后端是否运行"}
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* 输入区 */}
      <div className="border-t border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-900 px-4 py-4 shrink-0">
        <form onSubmit={onSubmit} className="flex gap-3 max-w-4xl mx-auto">
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={handleInputChange}
            placeholder="请输入你的问题..."
            disabled={isLoading}
            className="flex-1 rounded-xl border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-zinc-800 px-4 py-3 text-sm text-zinc-800 dark:text-zinc-100 placeholder-zinc-400 dark:placeholder-zinc-500 outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:opacity-50 transition-colors"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="rounded-xl bg-blue-600 hover:bg-blue-700 disabled:bg-zinc-300 dark:disabled:bg-zinc-700 text-white px-6 py-3 text-sm font-medium transition-colors disabled:cursor-not-allowed"
          >
            {isLoading ? "生成中..." : "发送"}
          </button>
          {isLoading && (
            <button
              type="button"
              onClick={() => stop()}
              className="rounded-xl bg-zinc-200 dark:bg-zinc-700 hover:bg-zinc-300 dark:hover:bg-zinc-600 text-zinc-600 dark:text-zinc-300 px-4 py-3 text-sm transition-colors"
            >
              停止
            </button>
          )}
        </form>
      </div>
    </div>
  );
}
