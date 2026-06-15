from langchain_core.tools import tool, StructuredTool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

def get_business_metrics_func() -> str:
    return (
        "Успішні транзакції: 94.5%. "
        "Активні користувачі (MAU): 12,500 (+4% за тиждень). "
        "Середній час відповіді підтримки: 1.2 хв."
    )

def calculate_roi_func(investment: float, revenue: float) -> str:
    if investment <= 0:
        return "Помилка: Інвестиції мають бути більшими за 0."
    roi = ((revenue - investment) / investment) * 100
    return f"Розрахований ROI становить: {roi:.2f}%"

def get_agent_executor(temperature: float = 0.3, system_prompt: str = None):
    llm = ChatOllama(
        model="llama3.2",
        temperature=temperature,
        base_url="http://localhost:11434"
    )
    
    get_business_metrics = StructuredTool.from_function(
        func=get_business_metrics_func,
        name="get_business_metrics",
        description="Повертає поточні бізнес-метрики компанії (Аналітика)."
    )
    
    calculate_roi = StructuredTool.from_function(
        func=calculate_roi_func,
        name="calculate_roi",
        description="Обчислює коефіцієнт окупності інвестицій (ROI) у відсотках. Приймає investment (float) та revenue (float)."
    )
    
    tools = [get_business_metrics, calculate_roi]
    memory = MemorySaver()
    
    if not system_prompt:
        system_prompt = "Ти — професійний бізнес-асистент. Відповідай чітко, структуровано та українською мовою."
        
    agent = create_react_agent(
        llm, 
        tools=tools, 
        checkpointer=memory,
        state_modifier=system_prompt
    )
    return agent