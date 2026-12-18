import sqlite3
import sys

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError

from plan_execute import build_graph

DB_PATH = "agent_state.db"  # файл, а не :memory: — інакше стан зникне з процесом

# Кожна сесія (thread_id) має свій запит
REQUESTS = {
    "session-001": (
        "Скільки я в середньому відкладаю на місяць? Переведи цю суму в долари "
        "і спрогнозуй, скільки накопичу за рік на доларовому депозиті."
    ),
    "session-002": (
        "Порівняй прогноз на рік для депозиту в гривні та ОВДП, "
        "якщо відкладати 10000 грн на місяць."
    ),
}


def make_app():
    """Компілює граф з checkpointer, що пише стан у SQLite-файл."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return build_graph().compile(checkpointer=SqliteSaver(conn))


def show_state(app, config) -> None:
    """Друкує збережений стан сесії з бази."""
    snapshot = app.get_state(config)
    values = snapshot.values
    if not values:
        print("Стан порожній: ця сесія ще не запускалась.\n")
        return

    plan = values.get("plan", [])
    print(f"Наступний вузол: {snapshot.next or 'немає (роботу завершено)'}")
    print(f"Виконано кроків: {values.get('current_step')}/{len(plan)}")
    print("План:")
    for i, step in enumerate(plan, 1):
        print(f"  {i}. {step}")
    print("Результати:")
    for r in values.get("results", []):
        lines = r.splitlines()
        title = lines[0].split(" (")[0]                    # "Крок 1"
        detail = lines[1][:110] if len(lines) > 1 else ""  # виклик tool і початок результату
        print(f"  - {title}: {detail}")
    if values.get("completed"):
        print(f"\nФінальна відповідь:\n{values.get('final_answer')}")
    print()


def start(app, thread_id: str, config) -> None:
    """Запускає сесію і навмисно обриває її посередині."""
    # recursion_limit=4 — граф встигне виконати лише ~4 вузли
    # (planner -> executor -> replanner -> executor), потім виняток. Імітація збою.
    try:
        app.invoke(
            {"messages": [HumanMessage(content=REQUESTS[thread_id])]},
            {**config, "recursion_limit": 4},
        )
    except GraphRecursionError:
        print(">>> Виконання перервано посередині плану (імітація збою)\n")
    show_state(app, config)


def resume(app, config) -> None:
    """Продовжує сесію з останнього збереженого checkpoint."""
    print(">>> Стан, відновлений з бази після перезапуску:")
    show_state(app, config)
    # input=None означає «не починай заново, продовж з checkpoint»
    app.invoke(None, config)
    print(">>> Після продовження:")
    show_state(app, config)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    thread_id = sys.argv[2] if len(sys.argv) > 2 else "session-001"
    config = {"configurable": {"thread_id": thread_id}}
    app = make_app()

    print(f"=== {command} | thread_id={thread_id} ===\n")
    if command == "start":
        start(app, thread_id, config)
    elif command == "resume":
        resume(app, config)
    else:
        show_state(app, config)