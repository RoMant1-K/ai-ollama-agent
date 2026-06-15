import datetime
import streamlit as st
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

def create_task_func(title: str) -> str:
    if "tasks" not in st.session_state:
        st.session_state.tasks = []
    tasks = st.session_state.tasks
    new_id = max([t["id"] for t in tasks], default=0) + 1
    new_task = {
        "id": new_id,
        "title": title,
        "priority": "🟡 Середній",
        "status": "open"
    }
    tasks.append(new_task)
    return f"Задачу №{new_id} '{title}' успішно створено із статусом 'open'."

def set_task_done_func(task_id: int) -> str:
    if "tasks" not in st.session_state:
        return "Помилка: список задач порожній."
    tasks = st.session_state.tasks
    for task in tasks:
        if task["id"] == int(task_id):
            task["status"] = "done"
            return f"Задачу №{task_id} '{task['title']}' позначено як 'done'."
    return f"Задачу з ID {task_id} не знайдено."

def list_open_tasks_func() -> str:
    if "tasks" not in st.session_state or not st.session_state.tasks:
        return "У вас немає жодної задачі."
    tasks = st.session_state.tasks
    open_tasks = [t for t in tasks if t["status"] in ["open", "in_progress"]]
    if not open_tasks:
        return "У вас немає відкритих або активних задач! Все виконано."
    result = "Список ваших відкритих задач:\n"
    for t in open_tasks:
        status_text = "В процесі" if t["status"] == "in_progress" else "До виконання"
        result += f"- [{status_text}] ID {t['id']}: {t['title']} (Пріоритет: {t['priority']})\n"
    return result

def daily_summary_func() -> str:
    if "tasks" not in st.session_state or not st.session_state.tasks:
        return "Сьогодні задач немає."
    tasks = st.session_state.tasks
    total = len(tasks)
    open_tasks = len([t for t in tasks if t["status"] == "open"])
    prog_tasks = len([t for t in tasks if t["status"] == "in_progress"])
    done_tasks = len([t for t in tasks if t["status"] == "done"])
    return (
        f"Підсумок дня на {datetime.date.today().strftime('%d.%m.%Y')}:\n"
        f"Всього задач у системі: {total}\n"
        f"📝 До виконання: {open_tasks}\n"
        f"🔄 В процесі: {prog_tasks}\n"
        f"✅ Виконано: {done_tasks}\n"
    )

def get_agent_executor(temperature: float = 0.0):
    llm = ChatOllama(
        model="llama3.2",
        temperature=temperature,
        base_url="http://localhost:11434"
    )
    create_task = StructuredTool.from_function(
        func=create_task_func,
        name="create_task",
        description="Викликай ТІЛЬКИ цей інструмент, коли користувач просить створити, додати або записати нову задачу. Приймає параметр title (рядок з текстом задачі)."
    )
    set_task_done = StructuredTool.from_function(
        func=set_task_done_func,
        name="set_task_done",
        description="Викликай цей інструмент, коли користувач каже виконано, зроблено або закрити задачу. Приймає числовий параметр task_id."
    )
    list_open_tasks = StructuredTool.from_function(
        func=list_open_tasks_func,
        name="list_open_tasks",
        description="Повертає список усіх незавершених задач користувача."
    )
    daily_summary = StructuredTool.from_function(
        func=daily_summary_func,
        name="daily_summary",
        description="Генерує короткий підсумок, статистику та статус усіх задач на сьогодні."
    )
    tools = [create_task, set_task_done, list_open_tasks, daily_summary]
    memory = MemorySaver()
    system_prompt = (
        "Ти TaskBot — розумний менеджер задач. Допомагай користувачу керувати його справами.\n"
        "У тебе є ТІЛЬКИ ЧОТИРИ інструменти: [create_task, set_task_done, list_open_tasks, daily_summary].\n"
        "НІКОЛИ не вигадуй інші назви інструментів, такі як update_task чи зміна статусів вручну.\n"
        "Якщо користувач просить створити або купити щось — використовуй виключно `create_task`.\n"
        "Спілкуйся виключно українською мовою. Пиши коротко і чітко."
    )
    agent = create_react_agent(
        llm, 
        tools=tools, 
        checkpointer=memory,
        prompt=system_prompt
    )
    return agent