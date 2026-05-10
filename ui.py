# ui.py
import streamlit as st
import requests

# 后端 API 地址（本地测试用，部署时改为 Render 公网地址）
# API_URL = "http://localhost:8000/chat"
import os
API_URL = os.getenv("API_URL", "http://localhost:8000/chat")
# 修改页面配置
st.set_page_config(
    page_title="多领域知识分类问答助手",
    page_icon="📊",
    layout="centered"
)

st.title("📊 多领域知识分类问答助手")
st.markdown("知识库涵盖数字经济、专业学位研究生教育、历史，地理等内容。")

# 会话管理
if "session_id" not in st.session_state:
    st.session_state.session_id = "data_user_001"

if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题（例如：数字经济专硕教指委成立大会是什么时候？）"):
    # 显示用户消息
    st.chat_message("user").write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 调用后端 API
    try:
        with st.spinner("正在检索知识库并生成答案..."):
            resp = requests.post(API_URL, json={
                "message": prompt,
                "session_id": st.session_state.session_id
            })
            if resp.status_code == 200:
                reply = resp.json()["reply"]
            else:
                reply = f"错误 {resp.status_code}: {resp.text}"
    except Exception as e:
        reply = f"连接后端失败: {e}"

    # 显示助手回复
    st.chat_message("assistant").write(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})