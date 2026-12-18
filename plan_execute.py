import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from utils import extract_text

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

def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок: LLM обирає інструмент, ми його запускаємо."""
    step_idx = state["current_step"]
    plan = state["plan"]

    if step_idx >= len(plan):
        return {"completed": True}

    step = plan[step_idx]
    previous = "\n".join(state["results"]) or "немає"
    prompt = (
        "Ти виконавець одного кроку плану фінансового помічника.\n\n"
        f"Початковий запит користувача: {get_user_request(state)}\n"
        f"Результати попередніх кроків:\n{previous}\n\n"
        f"Поточний крок: {step}\n\n"
        "Виклич потрібний інструмент. Конкретні числа для параметрів бери "
        "з результатів попередніх кроків."
    )
    response = llm.bind_tools(TOOLS).invoke(prompt)

    # LLM може викликати кілька інструментів, збираємо результати всіх
    outputs = []
    for tc in response.tool_calls:
        outputs.append(f"{tc['name']}({tc['args']}) -> {run_tool(tc)}")

    # Якщо інструмент не викликано, беремо текстову відповідь LLM
    result = "\n".join(outputs) if outputs else extract_text(response.content)

    record = f"Крок {step_idx + 1} ({step}):\n{result}"
    return {
        "current_step": step_idx + 1,
        "results": [*state["results"], record],
        "messages": [AIMessage(content=record)],
    }


def run_tool(tool_call: dict) -> str:
    """Запускає інструмент; помилку повертає текстом, щоб replanner міг її врахувати."""
    tool_fn = TOOLS_BY_NAME.get(tool_call["name"])
    if tool_fn is None:
        return f"Помилка: невідомий інструмент {tool_call['name']}"
    try:
        return str(tool_fn.invoke(tool_call["args"]))
    except Exception as e:
        return f"Помилка виконання: {e}"

# Тимчасова перевірка
if __name__ == "__main__":
    state = {"messages": [HumanMessage(content=(
        "Скільки я в середньому відкладаю на місяць? Переведи цю суму в долари "
        "і спрогнозуй, скільки накопичу за рік на доларовому депозиті."
    ))]}
    state.update(planner_node(state))
    print(state["messages"][-1].content, "\n")

    # Виконуємо всі кроки по черзі (replanner додамо наступним кроком)
    while state["current_step"] < len(state["plan"]):
        update = executor_node(state)
        state.update(update)
        print(update["messages"][0].content, "\n")