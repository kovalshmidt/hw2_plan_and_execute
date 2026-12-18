import functools
import json
import time
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from utils import extract_text

MAX_TEXT_LEN = 500


def _truncate(text: str) -> str:
    return text if len(text) <= MAX_TEXT_LEN else text[:MAX_TEXT_LEN] + "…"


def describe_message(msg) -> str:
    """Перетворити повідомлення на короткий читабельний рядок для логу."""
    if isinstance(msg, AIMessage) and msg.tool_calls:
        calls = ", ".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
        return f"[AI -> tool calls] {calls}"
    if isinstance(msg, AIMessage):
        return f"[AI] {extract_text(msg.content)}"
    if isinstance(msg, ToolMessage):
        return f"[Tool {msg.name}] {extract_text(msg.content)}"
    if isinstance(msg, HumanMessage):
        return f"[User] {extract_text(msg.content)}"
    return str(msg)


class TrajectoryLogger:
    """Траєкторія одного запуску агента: список кроків з таймінгами."""

    def __init__(self, query: str = ""):
        self.query = query
        self.steps: list[dict] = []
        self.start_time = time.monotonic()

    def log_step(self, node: str, input_data: str, output_data: str,
                 tool_calls: list | None = None, duration_ms: int = 0) -> None:
        self.steps.append({
            "step": len(self.steps) + 1,
            "node": node,
            "input": _truncate(input_data),
            "output": _truncate(output_data),
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": duration_ms,
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        })

    def to_dict(self, stop_reason: str | None = None) -> dict:
        """Підсумок запуску для запису у JSON."""
        return {
            "query": self.query,
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "stop_reason": stop_reason,
            "trajectory": self.steps,
        }

    @staticmethod
    def save(runs: list[dict], filepath: str = "trajectory.json") -> None:
        """Зберегти траєкторії кількох запусків в один JSON-файл."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"runs": runs}, f, ensure_ascii=False, indent=2)
        print(f"Trajectory saved: {filepath} ({len(runs)} runs)")


def describe_latest_input(messages: list) -> str:
    """Описати нові вхідні дані для вузла.

    Беремо останнє повідомлення і всі попередні того самого типу поспіль:
    після паралельних tool calls це кілька ToolMessage, і потрібні всі.
    """
    last_type = type(messages[-1])
    batch = []
    for msg in reversed(messages):
        if type(msg) is not last_type:
            break
        batch.append(msg)
    # batch зібрано з кінця — повертаємо в хронологічному порядку
    return "\n".join(describe_message(m) for m in reversed(batch))


def logged(node_name: str):
    """Декоратор: автоматично записує кожен виклик вузла графа в логер.

    Логер береться з config["configurable"]["logger"]. Якщо його немає,
    вузол просто працює без логування.
    """
    def decorator(node_fn):
        @functools.wraps(node_fn)
        def wrapper(state, config):
            start = time.monotonic()
            update = node_fn(state, config)  # виконуємо сам вузол

            logger = config["configurable"].get("logger")
            if logger is not None:
                new_messages = update.get("messages", [])

                if new_messages:
                    output_data = "\n".join(describe_message(m) for m in new_messages)
                elif update.get("final_answer") is not None:
                    output_data = update["final_answer"].model_dump_json()
                else:
                    output_data = ""

                tool_calls = []
                for m in new_messages:
                    if isinstance(m, AIMessage):
                        tool_calls += [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
                    elif isinstance(m, ToolMessage):
                        tool_calls.append({"name": m.name, "status": m.status})

                logger.log_step(
                    node=node_name,
                    input_data=describe_latest_input(state["messages"]),
                    output_data=output_data,
                    tool_calls=tool_calls,
                    duration_ms=int((time.monotonic() - start) * 1000),
                )
            return update
        return wrapper
    return decorator
