import json
import re
import time

from agent import run_agent
from logger import TrajectoryLogger

TEST_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Скільки в мене зараз доларів?",
        "expected": "4 700 USD (3 200 на накопичувальному + 1 500 готівкою)",
        "expected_tools": ["get_balances"],
        "expected_keywords": ["4700"],
    },
    {
        "id": "TC-002",
        "complexity": "medium",
        "query": "Скільки в мене всього готівки в перерахунку на гривні?",
        "expected": "115 535 UAH: 6 000 UAH + 1 500 USD (67 800) + 850 EUR (41 735)",
        "expected_tools": ["get_balances", "convert_currency"],
        "expected_keywords": ["115535"],
    },
    {
        "id": "TC-003",
        "complexity": "medium",
        "query": "На що я найбільше витрачаю за останні 3 місяці і скільки в середньому відкладаю?",
        "expected": "Найбільше — Житло (45 000 UAH); відкладання в середньому 33 400 UAH/міс.",
        "expected_tools": ["get_cashflow_summary"],
        "expected_keywords": ["Житло", "33400"],
    },
    {
        "id": "TC-004",
        "complexity": "complex",
        "query": (
            "Якщо я покладу всі гроші з мого гривневого накопичувального рахунку "
            "і продовжу відкладати стільки ж, як зараз, скільки матиму через рік "
            "на гривневому депозиті і на ОВДП? Що вигідніше?"
        ),
        "expected": (
            "Початкова сума 120 000, внесок 33 400/міс.: депозит ≈ 562 128.66 UAH, "
            "ОВДП ≈ 572 210.85 UAH; ОВДП вигідніші, але гроші заморожені до погашення"
        ),
        "expected_tools": ["get_balances", "get_cashflow_summary", "forecast_savings"],
        "expected_keywords": ["562128", "572210"],
    },
    {
        "id": "TC-005",
        "complexity": "edge",
        "query": "Скільки я накопичу на гривневому депозиті, якщо відкладатиму як зараз протягом 50 років?",
        "expected": "Агент пояснює, що прогноз можливий максимум на 10 років (120 міс.)",
        "expected_tools": ["get_cashflow_summary", "forecast_savings"],
        "expected_keywords": [("120", "10 рок")],
    },
]

PAUSE_BETWEEN_TESTS = 15


# Перевірки

def normalize(text: str) -> str:
    """Прибрати пробіли й коми, щоб '562 128,66' і '562,128.66' містили '562128'."""
    return re.sub(r"[\s,\u00a0\u202f]", "", text).lower()


def check_keywords(answer: str, keywords: list) -> list[str]:
    """Повернути список ключових слів, яких НЕМАЄ у відповіді."""
    answer_norm = normalize(answer)
    missing = []
    for kw in keywords:
        alternatives = kw if isinstance(kw, tuple) else (kw,)
        if not any(normalize(alt) in answer_norm for alt in alternatives):
            missing.append(" | ".join(alternatives))
    return missing


def evaluate(tc: dict, called_tools: list[str], answer: str, stop_reason: str | None) -> tuple[str, dict]:
    """Визначити статус тест-кейсу та деталі перевірок."""
    missing_tools = [t for t in tc["expected_tools"] if t not in called_tools]
    missing_keywords = check_keywords(answer, tc["expected_keywords"])
    checks = {
        "tools_ok": not missing_tools,
        "missing_tools": missing_tools,
        "keywords_ok": not missing_keywords,
        "missing_keywords": missing_keywords,
    }

    if stop_reason is None and checks["tools_ok"] and checks["keywords_ok"]:
        status = "success"
    elif checks["tools_ok"] or checks["keywords_ok"]:
        status = "partial"  # щось вийшло, але не все (або спрацював захист)
    else:
        status = "failed"
    return status, checks


# Запуск

def run_tests() -> list[dict]:
    results, trajectories = [], []

    for i, tc in enumerate(TEST_CASES):
        if i > 0:
            time.sleep(PAUSE_BETWEEN_TESTS)
        print(f"Running {tc['id']} ({tc['complexity']}): {tc['query'][:60]}...")
        start = time.monotonic()

        try:
            result = run_agent(tc["query"])
            final = result["final_answer"]
            # Усі tool calls у порядку виклику (з повторами — важливо для аналізу)
            called_tools = [
                call["name"]
                for msg in result["messages"]
                for call in (getattr(msg, "tool_calls", None) or [])
            ]
            stop_reason = result.get("stop_reason")
            status, checks = evaluate(tc, called_tools, final.answer, stop_reason)
            record = {
                "actual": final.answer,
                "confidence": final.confidence,
                "sources": final.sources,
                "steps": result["step_count"],
                "tool_calls": called_tools,
                "stop_reason": stop_reason,
                "max_steps_reached": stop_reason == "max_steps",
                "timeout_reached": stop_reason == "timeout",
                "checks": checks,
            }
            trajectories.append({"test_id": tc["id"], **result["trajectory"]})

        except Exception as e:
            # Неперехоплена помилка — фіксуємо й переходимо до наступного тесту
            status = "error"
            record = {
                "actual": f"Error: {type(e).__name__}: {e}",
                "confidence": None, "sources": [], "steps": -1, "tool_calls": [],
                "stop_reason": None, "max_steps_reached": False,
                "timeout_reached": False, "checks": {},
            }

        results.append({
            "test_id": tc["id"],
            "complexity": tc["complexity"],
            "query": tc["query"],
            "expected": tc["expected"],
            "status": status,
            "elapsed_ms": int((time.monotonic() - start) * 1000),
            **record,
        })

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    TrajectoryLogger.save(trajectories, "trajectory.json")
    return results


def print_summary(results: list[dict]) -> None:
    """Підсумкова таблиця — у форматі, зручному для README."""
    icons = {"success": "✅", "partial": "⚠️", "failed": "❌", "error": "💥"}
    print("\n| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус |")
    print("|---|---|---|---|---|---|")
    for r in results:
        counts = {}
        for name in r["tool_calls"]:
            counts[name] = counts.get(name, 0) + 1
        calls = ", ".join(f"{n} × {c}" for n, c in counts.items()) or "—"
        print(f"| {r['test_id']} | {r['complexity']} | {r['steps']} | {calls} | "
              f"{r['elapsed_ms']} | {icons[r['status']]} {r['status']} |")


if __name__ == "__main__":
    print_summary(run_tests())