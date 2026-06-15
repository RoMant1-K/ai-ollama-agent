import streamlit as st
import json
import uuid
import pandas as pd
from langchain_ollama import ChatOllama
from agent import get_agent_executor

st.set_page_config(
    page_title="Ollama AI Agent Panel",
    page_icon="🦙",
    layout="wide"
)

st.markdown("""
    <style>
    .stChatMessage { border-radius: 12px; margin-bottom: 12px; padding: 15px; }
    stMetric { background-color: #f0f2f6; padding: 10px; border-radius: 8px; }
    </style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Привіт! Я твій локальний ШІ-асистент. Готовий аналізувати метрики чи просто поспілкуватися!"}
    ]
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "msg_count" not in st.session_state:
    st.session_state.msg_count = 0

with st.sidebar:
    st.header("⚙️ Панель керування")
    
    app_mode = st.radio(
        "Режим роботи ШІ:",
        ["Звичайний Chat (Без інструментів)", "LangGraph Агент (З інструментами)"]
    )
    
    st.write("---")
    temperature = st.slider("Температура (Креативність)", 0.0, 1.0, 0.3, 0.1)
    
    default_prompt = "Ти — корисний AI-асистент. Обов'язково відповідай українською мовою."
    system_prompt = st.text_area("Системні інструкції:", value=default_prompt)
    
    st.write("---")
    
    if st.button("🧹 Очистити чат", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": "Історію скинуто. Чим можу допомогти?"}]
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.msg_count = 0
        st.rerun()

    chat_json = json.dumps(st.session_state.messages, ensure_ascii=False, indent=2)
    st.download_button(
        label="📥 Завантажити історію (JSON)",
        data=chat_json,
        file_name=f"chat_{st.session_state.thread_id[:8]}.json",
        mime="application/json",
        use_container_width=True
    )

st.title("🦙 Локальний AI Центр Керування")

col1, col2 = st.columns(2)
with col1:
    st.metric(label="Ідентифікатор сесії (Thread ID)", value=f"...{st.session_state.thread_id[-8:]}")
with col2:
    st.metric(label="Всього запитів у сесії", value=st.session_state.msg_count)

tab_chat, tab_data = st.tabs(["💬 Діалог з ШІ", "📊 Статичні Дані підприємства"])

with tab_data:
    st.subheader("База даних для перевірки")
    df = pd.DataFrame({
        "Параметр": ["Користувачі", "Конверсія", "Сервери"],
        "Поточний статус": ["12,500 активних", "94.5% успішних дій", "Працюють стабільно"]
    })
    st.dataframe(df, use_container_width=True)
    
    with st.expander("🔍 Як тестувати виклик інструментів?"):
        st.write("Перемкніться в режим **LangGraph Агент** і запитайте: *'Які метрики у нашої компанії?'*.")

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Напишіть ваше питання..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        st.session_state.msg_count += 1

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            with st.spinner("Локальний ШІ міркує..."):
                if app_mode == "Звичайний Chat (Без інструментів)":
                    try:
                        llm = ChatOllama(model="llama3.2", temperature=temperature)
                        inputs = [("system", system_prompt), ("user", prompt)]
                        
                        for chunk in llm.stream(inputs):
                            full_response += chunk.content
                            response_placeholder.markdown(full_response + "▌")
                        response_placeholder.markdown(full_response)
                        
                    except Exception as e:
                        st.error(f"Помилка з'єднання з Ollama: {e}")
                
                else:
                    try:
                        agent_executor = get_agent_executor(
                            temperature=temperature, 
                            system_prompt=system_prompt
                        )
                        config = {"configurable": {"thread_id": st.session_state.thread_id}}
                        
                        events = agent_executor.stream(
                            {"messages": [("user", prompt)]}, 
                            config, 
                            stream_mode="values"
                        )
                        
                        for event in events:
                            if "messages" in event:
                                full_response = event["messages"][-1].content
                                response_placeholder.markdown(full_response + "▌")
                        response_placeholder.markdown(full_response)
                        
                    except Exception as e:
                        st.error(f"Помилка виконання агента: {e}")

            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.rerun()