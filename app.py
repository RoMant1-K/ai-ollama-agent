import streamlit as st
import json
import uuid
from langchain_ollama import ChatOllama
from agent import get_agent_executor

st.set_page_config(
    page_title="TaskBot Manager",
    page_icon="📋",
    layout="wide"
)

st.markdown("""
    <style>
    .stChatMessage { border-radius: 12px; margin-bottom: 12px; padding: 12px; }
    div[data-testid="stExpander"] { border-radius: 8px; }
    </style>
""", unsafe_allow_html=True)

if "tasks" not in st.session_state:
    st.session_state.tasks = [
        {"id": 1, "title": "Написати звіт до п'ятниці", "priority": "🔴 Високий", "status": "open"},
        {"id": 2, "title": "Підготувати презентацію для лабораторної", "priority": "🟡 Середній", "status": "in_progress"},
        {"id": 3, "title": "Встановити Ollama на ПК", "priority": "🟢 Низький", "status": "done"}
    ]
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Привіт! Я твій TaskBot помічник. Ти можеш керувати задачами кнопками або просто писати мені команди (наприклад: 'Створи задачу: купити кави')."}
    ]
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

with st.sidebar:
    st.header("➕ Нова задача")
    with st.form("new_task_form"):
        title = st.text_input("Назва задачі")
        priority = st.selectbox("Пріоритет", ["🔴 Високий", "🟡 Середній", "🟢 Низький"])
        if st.form_submit_button("Створити"):
            if title:
                new_id = max([t["id"] for t in st.session_state.tasks], default=0) + 1
                st.session_state.tasks.append({
                    "id": new_id, "title": title, "priority": priority, "status": "open"
                })
                st.toast(f"Задача '{title}' додана!", icon="🚀")
                st.rerun()
                
    st.write("---")
    st.header("⚙️ Конфігурація ШІ")
    app_mode = st.radio("Режим чату:", ["LangGraph Агент (Автоматичний)", "Звичайний Chat (Прямий)"])
    temperature = st.slider("Температура (Креативність)", 0.0, 1.0, 0.0, 0.1)
    
    st.write("---")
    st.header("📊 Статистика")
    total = len(st.session_state.tasks)
    done = len([t for t in st.session_state.tasks if t["status"] == "done"])
    st.metric("Виконано задач", f"{done}/{total}")
    if total > 0:
        st.progress(done / total)
        
    st.write("---")
    if st.button("🧹 Очистити історію чату", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": "Чат очищено."}]
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    chat_json = json.dumps(st.session_state.messages, ensure_ascii=False, indent=2)
    st.download_button(
        label="📥 Експортувати чат (JSON)",
        data=chat_json,
        file_name=f"taskbot_history_{st.session_state.thread_id[:8]}.json",
        mime="application/json",
        use_container_width=True
    )

col_chat, col_kanban = st.columns([1, 1.2])

with col_kanban:
    st.subheader("📋 Дошка задач (Kanban)")
    col_todo, col_progress, col_done = st.columns(3)
    
    with col_todo:
        st.markdown("### 📝 До виконання")
        for task in [t for t in st.session_state.tasks if t["status"] == "open"]:
            with st.container(border=True):
                st.write(f"**{task['title']}**")
                st.caption(f"ID: {task['id']} | Пріоритет: {task['priority']}")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("▶️", key=f"start_{task['id']}", use_container_width=True):
                        task["status"] = "in_progress"
                        st.rerun()
                with c2:
                    if st.button("✅", key=f"done_b_{task['id']}", use_container_width=True):
                        task["status"] = "done"
                        st.rerun()

    with col_progress:
        st.markdown("### 🔄 В процесі")
        for task in [t for t in st.session_state.tasks if t["status"] == "in_progress"]:
            with st.container(border=True):
                st.write(f"**{task['title']}**")
                st.caption(f"ID: {task['id']} | Пріоритет: {task['priority']}")
                if st.button("✅ Готово", key=f"complete_{task['id']}", use_container_width=True):
                    task["status"] = "done"
                    st.rerun()

    with col_done:
        st.markdown("### ✅ Виконано")
        for task in [t for t in st.session_state.tasks if t["status"] == "done"]:
            with st.container(border=True):
                st.write(f"~~{task['title']}~~")
                st.caption(f"ID: {task['id']} | Виконано")

with col_chat:
    st.subheader("💬 Діалог з TaskBot")
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Напишіть команду для TaskBot..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            with st.spinner("TaskBot опрацьовує дані..."):
                if app_mode == "Звичайний Chat (Прямий)":
                    try:
                        llm = ChatOllama(model="llama3.2", temperature=temperature)
                        inputs = [
                            ("system", "Ти помічник-секретар. Відповідай українською мовою."),
                            ("user", prompt)
                        ]
                        for chunk in llm.stream(inputs):
                            full_response += chunk.content
                            response_placeholder.markdown(full_response + "▌")
                        response_placeholder.markdown(full_response)
                        st.session_state.messages.append({"role": "assistant", "content": full_response})
                    except Exception as e:
                        st.error(f"Помилка Ollama: {e}")
                else:
                    try:
                        agent_executor = get_agent_executor(temperature=temperature)
                        config = {"configurable": {"thread_id": st.session_state.thread_id}}
                        
                        result = agent_executor.invoke(
                            {"messages": [("user", prompt)]}, 
                            config
                        )
                        
                        if "messages" in result and len(result["messages"]) > 0:
                            full_response = result["messages"][-1].content
                        else:
                            full_response = "Не вдалося отримати відповідь від агента."
                            
                        response_placeholder.markdown(full_response)
                        st.session_state.messages.append({"role": "assistant", "content": full_response})
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Помилка роботи Агента: {e}")