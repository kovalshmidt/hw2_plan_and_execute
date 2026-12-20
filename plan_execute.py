import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from utils import extract_text
from typing import Literal
from langgraph.graph import END, START, StateGraph

from models import Plan, PlanExecuteState, ReplanDecision
from tools import ALL_TOOLS
from knowledge import search_knowledge
from hitl import RISKY_TOOLS, approval_node, transfer_funds, validate_risky_call


load_dotenv()

TOOLS = [*ALL_TOOLS, search_knowledge, transfer_funds]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    thinking_level="low",
    timeout=60,
    max_retries=5,
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)


def describe_tools(tools) -> str:
    """Опис інструментів для промпту planner: назва + повний docstring."""
    return "\n\n".join(f"- {t.name}: {t.description.strip()}" for t in tools)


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
        "- Не вигадуй фінансових правил і фактів: якщо вони потрібні, заплануй крок пошуку.\n"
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

    # Ризикова дія не виконується тут, а передається на підтвердження людині
    risky = [tc for tc in response.tool_calls if tc["name"] in RISKY_TOOLS]
    if risky:
        tc = risky[0]  # один крок — одна дія
        error = validate_risky_call(tc)
        if error is None:
            return {"pending_action": {"name": tc["name"], "args": tc["args"]}}
        # Неможливу дію людині не показуємо — помилка стає результатом кроку
        outputs = [f"{tc['name']}({tc['args']}) -> {error}"]
    else:
        outputs = [f"{tc['name']}({tc['args']}) -> {run_tool(tc)}" for tc in response.tool_calls]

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
    if tool_call["name"] in RISKY_TOOLS:
        return "Помилка: ризикову дію можна виконати лише після підтвердження"
    tool_fn = TOOLS_BY_NAME.get(tool_call["name"])
    if tool_fn is None:
        return f"Помилка: невідомий інструмент {tool_call['name']}"
    try:
        return str(tool_fn.invoke(tool_call["args"]))
    except Exception as e:
        return f"Помилка виконання: {e}"

MAX_EXECUTED_STEPS = 8  # запобіжник від нескінченного перепланування


def replanner_node(state: PlanExecuteState) -> dict:
    """Аналізує результати і вирішує: continue, replan або finish."""
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state["results"]
    remaining = plan[step_idx:]

    # Запобіжник: забагато кроків — примусово завершуємо
    if step_idx >= MAX_EXECUTED_STEPS:
        return finish("Досягнуто ліміт кроків. Зібрані результати:\n" + "\n\n".join(results))

        # Останній крок окремо: рішення ґрунтується саме на ньому
    earlier = "\n\n".join(results[:-1]) or "немає"
    last = results[-1]

    remaining_text = "\n".join(f"- {s}" for s in remaining) or "немає (усі кроки виконано)"
    prompt = (
        "Ти контролер виконання плану фінансового помічника.\n\n"
        f"Запит користувача: {get_user_request(state)}\n\n"
        f"Попередні кроки (вже враховані; їхні помилки вже оброблено):\n{earlier}\n\n"
        f"ОСТАННІЙ виконаний крок:\n{last}\n\n"
        f"Кроки, що залишилися:\n{remaining_text}\n\n"
        "Оціни ОСТАННІЙ крок і обери дію:\n"
        "- continue: останній крок успішний, наступний крок плану ще потрібен.\n"
        "- replan: ОСТАННІЙ крок завершився помилкою або показав, що кроки, "
        "що залишилися, неправильні. У updated_steps дай НОВИЙ список невиконаних "
        "кроків з [інструментом] на початку. Не додавай дій, про які користувач не просив.\n"
        "- finish: даних уже достатньо, щоб повністю відповісти на запит "
        "(навіть якщо в плані ще є кроки). У final_answer напиши відповідь "
        "користувачу українською з конкретними числами, використовуючи ЛИШЕ "
        "факти з результатів кроків. Якщо частину запиту "
        "виконати неможливо, чесно поясни чому.\n"
        "Якщо кроків не залишилось — обирай finish або replan, не continue."
        "Якщо користувач ВІДХИЛИВ дію — не намагайся виконати її знову чи обійти; "
        "обирай finish і поясни, що дію не виконано.\n"
    )
    decision = replanner_llm.invoke(prompt)

    if decision.action == "replan" and decision.updated_steps:
        # Зберігаємо виконані кроки, замінюємо лише невиконані
        new_plan = plan[:step_idx] + decision.updated_steps
        steps_text = "\n".join(f"- {s}" for s in decision.updated_steps)
        return {
            "plan": new_plan,
            "messages": [AIMessage(content=f"Перепланування: {decision.reasoning}\nНові кроки:\n{steps_text}")],
        }

    if decision.action == "finish" or not remaining:
        return finish(decision.final_answer or "\n\n".join(results))

    return {"messages": [AIMessage(content=f"Продовжуємо: {decision.reasoning}")]}


def finish(answer: str) -> dict:
    """Оновлення стану для завершення роботи."""
    return {"completed": True, "final_answer": answer, "messages": [AIMessage(content=answer)]}


def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return END if state.get("completed") else "executor"


def after_executor(state: PlanExecuteState) -> Literal["approval", "replanner"]:
    return "approval" if state.get("pending_action") else "replanner"


def build_graph() -> StateGraph:
    """Будує граф planner -> executor -> [approval] -> replanner -> (executor | END)."""
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("approval", approval_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", after_executor)
    graph.add_edge("approval", "replanner")
    graph.add_conditional_edges("replanner", should_end)
    return graph

def run(app, request: str) -> None:
    """Запускає агента на запиті й друкує, що повернув кожен вузол."""
    print("=" * 70, f"\nЗАПИТ: {request}\n")
    for update in app.stream({"messages": [HumanMessage(content=request)]}, stream_mode="updates"):
        for node, values in update.items():
            for msg in values.get("messages", []):
                print(f"[{node}] {msg.content}\n")

RAG_DEMOS = [
    # Тільки tools: дані користувача, база знань не потрібна
    "Скільки я витратив на розваги за останні 3 місяці?",
    # Тільки база знань: загальне правило, дані користувача не потрібні
    "Чим ОВДП вигідніші за депозит з погляду податків?",
    # Обидва: дані користувача + правило з бази
    "Чи вся сума на моїх накопичувальних рахунках захищена фондом гарантування вкладів?",
]

DEMO_REQUESTS = [
    # Простий: очікуємо план з 1 кроку
    "Скільки грошей у мене на всіх рахунках у доларах?",
    # Складний: 3 послідовні кроки (вже перевірений)
    "Скільки я в середньому відкладаю на місяць? Переведи цю суму в долари "
    "і спрогнозуй, скільки накопичу за рік на доларовому депозиті.",
    # Провокує replanning: польського злотого немає в підтримуваних валютах
    "Переведи мої середні щомісячні заощадження в польські злоті "
    "і порівняй прогноз на рік для депозиту в гривні та ОВДП.",
]

if __name__ == "__main__":
    import sys

    app = build_graph().compile()
    requests = RAG_DEMOS if "rag" in sys.argv else DEMO_REQUESTS
    for req in requests:
        run(app, req)