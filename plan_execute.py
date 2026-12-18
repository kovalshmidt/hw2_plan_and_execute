import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from models import Plan, PlanExecuteState, ReplanDecision
from tools import ALL_TOOLS

load_dotenv()

# Інструменти агента
TOOLS = list(ALL_TOOLS)
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    thinking_level="low",
    timeout=60,
    max_retries=2,
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)


def describe_tools(tools) -> str:
    """Короткий список інструментів для промпту: назва + перший рядок docstring."""
    lines = []
    for t in tools:
        first_line = t.description.strip().splitlines()[0]
        lines.append(f"- {t.name}: {first_line}")
    return "\n".join(lines)


def get_user_request(state: PlanExecuteState) -> str:
    """Текст першого повідомлення користувача (запит, з якого все почалося)."""
    return state["messages"][0].content


def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі через structured output."""
    request = get_user_request(state)
    prompt = (
        "Ти фінансовий помічник. Склади план виконання запиту користувача.\n\n"
        f"Запит: {request}\n\n"
        f"Доступні інструменти:\n{describe_tools(TOOLS)}\n\n"
        "Правила:\n"
        "- 1-5 кроків; простий запит може мати 1 крок.\n"
        "- Кожен крок — одна дія одним інструментом. На початку кроку вкажи "
        "інструмент у квадратних дужках, напр.: [get_balances] Отримати залишки в USD.\n"
        "- Не додавай крок «сформувати відповідь» — підсумок буде зроблено окремо.\n"
        "- Якщо крок залежить від результату попереднього, так і напиши "
        "(напр.: «перевести суму з кроку 1 у USD»)."
    )
    plan = planner_llm.invoke(prompt)
    plan_text = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(plan.steps))
    return {
        "plan": plan.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{plan_text}")],
    }


# Тимчасова перевірка
if __name__ == "__main__":
    test_state = {"messages": [HumanMessage(content=(
        "Скільки я в середньому відкладаю на місяць? Переведи цю суму в долари "
        "і спрогнозуй, скільки накопичу за рік на доларовому депозиті."
    ))]}
    result = planner_node(test_state)
    print(result["messages"][0].content)