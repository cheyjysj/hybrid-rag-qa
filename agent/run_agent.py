import os
import sys
import time

# 将项目根目录添加到 sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

os.environ["TRANSFORMERS_OFFLINE"] = "1"
from dotenv import load_dotenv
load_dotenv()

from agent.agent_core import create_agent_instance
from langchain_core.messages import HumanMessage

# 混合测试问题（自动路由到不同知识库）
questions = [
    "林尚立讲了什么内容？",  # -> domain
    "Horse Mesa Dam 是什么类型的坝?",                           # -> wiki
    "数字经济专硕的人才培养有哪些要求？",                       # -> domain
    "La Mirada 的性别比例是男多还是女多?",                             # -> wiki
]

agent, conn = create_agent_instance()
session_id = f"test_session_{int(time.time())}"
config = {"configurable": {"thread_id": session_id}}

total_start = time.time()
for i, q in enumerate(questions, 1):
    print("\n" + "=" * 60)
    print(f"用户: {q}")
    start = time.time()
    response = agent.invoke({"messages": [HumanMessage(content=q)]}, config=config)
    elapsed = time.time() - start
    assistant_reply = response["messages"][-1].content
    print(f"助手: {assistant_reply}")
    print(f"⏱ 耗时: {elapsed:.2f} 秒")

total_end = time.time()
print("\n" + "=" * 60)
print(f"对话结束，总耗时: {total_end - total_start:.2f} 秒")
conn.close()