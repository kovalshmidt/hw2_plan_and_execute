import sys

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from persistence_demo import make_app

REQUEST = "Переведи 5000 грн з накопичувального гривневого рахунку на картку Monobank"


def print_result(app, result: dict, config) -> None:
    """Друкує або запит на підтвердження, або підсумок роботи."""
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(">>> ГРАФ ЗУПИНЕНО: потрібне рішення людини")
        print(payload["message"])
        print(f"Наступний вузол: {app.get_state(config).next}\n")
        return
    print(">>> Результат кроку з переказом:")
    print(result["results"][-1].splitlines()[-1])
    print("\n>>> Фінальна відповідь:")
    print(result.get("final_answer"))


def build_resume(command: str) -> dict:
    """Формує відповідь людини для Command(resume=...)."""
    if command == "approve":
        return {"decision": "approve"}
    if command == "reject":
        reason = sys.argv[3] if len(sys.argv) > 3 else "Передумав"
        return {"decision": "reject", "reason": reason}
    if command == "edit":
        # edit змінює лише суму; решта параметрів лишається від агента
        return {"decision": "edit", "args": {"amount": float(sys.argv[3])}}
    raise SystemExit(f"Невідома команда: {command}")


if __name__ == "__main__":
    command, thread_id = sys.argv[1], sys.argv[2]
    config = {"configurable": {"thread_id": thread_id}}
    app = make_app()
    print(f"=== {command} | thread_id={thread_id} ===\n")

    if command == "start":
        result = app.invoke({"messages": [HumanMessage(content=REQUEST)]}, config)
    else:
        if app.get_state(config).next != ("approval",):
            raise SystemExit("У цьому потоці немає дії, що чекає підтвердження.")
        result = app.invoke(Command(resume=build_resume(command)), config)

    print_result(app, result, config)