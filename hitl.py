from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from data import ACCOUNTS
from models import PlanExecuteState

ACCOUNTS_BY_NAME = {acc["name"]: acc for acc in ACCOUNTS}
_ACCOUNT_NAMES = ", ".join(f"'{name}'" for name in ACCOUNTS_BY_NAME)


class TransferInput(BaseModel):
    """Параметри переказу між власними рахунками."""

    from_account: str = Field(description=f"Рахунок-джерело, точна назва: {_ACCOUNT_NAMES}")
    to_account: str = Field(description=f"Рахунок-отримувач, точна назва: {_ACCOUNT_NAMES}")
    amount: float = Field(description="Сума переказу у валюті рахунків, більше 0")

    @field_validator("from_account", "to_account")
    @classmethod
    def account_exists(cls, v: str) -> str:
        v = v.strip()
        if v not in ACCOUNTS_BY_NAME:
            raise ValueError(f"Невідомий рахунок '{v}'. Доступні: {_ACCOUNT_NAMES}")
        return v

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума переказу має бути більшою за 0, отримано: {v}")
        return v

    @model_validator(mode="after")
    def transfer_is_possible(self):
        src = ACCOUNTS_BY_NAME[self.from_account]
        dst = ACCOUNTS_BY_NAME[self.to_account]
        if self.from_account == self.to_account:
            raise ValueError("Рахунок-джерело і рахунок-отримувач збігаються")
        if src["currency"] != dst["currency"]:
            raise ValueError(
                f"Переказ можливий лише між рахунками в одній валюті: "
                f"{src['currency']} ≠ {dst['currency']}"
            )
        if self.amount > src["balance"]:
            raise ValueError(
                f"Недостатньо коштів: на '{self.from_account}' "
                f"{src['balance']:,} {src['currency']}, потрібно {self.amount:,}"
            )
        return self


@tool(args_schema=TransferInput)
def transfer_funds(from_account: str, to_account: str, amount: float) -> str:
    """Переказати кошти між власними рахунками користувача.

    РИЗИКОВА ДІЯ: змінює залишки на рахунках, тому перед виконанням
    агент зупиняється і запитує підтвердження людини.

    Використовуйте ЛИШЕ коли користувач прямо просить переказати кошти
    з одного свого рахунку на інший. НЕ використовуйте для перерахунку
    суми в іншу валюту — для цього є convert_currency. Переказ можливий
    лише між рахунками в одній валюті.

    Args:
        from_account: Точна назва рахунку-джерела.
        to_account: Точна назва рахунку-отримувача.
        amount: Сума у валюті рахунків (> 0).

    Returns:
        Підтвердження переказу з новими залишками обох рахунків.
    """
    src = ACCOUNTS_BY_NAME[from_account]
    dst = ACCOUNTS_BY_NAME[to_account]
    src["balance"] -= amount
    dst["balance"] += amount
    cur = src["currency"]
    return (
        f"Переказ виконано: {amount:,.2f} {cur} з '{from_account}' на '{to_account}'. "
        f"Нові залишки: '{from_account}' — {src['balance']:,.2f} {cur}, "
        f"'{to_account}' — {dst['balance']:,.2f} {cur}."
    )


RISKY_TOOLS = {t.name: t for t in [transfer_funds]}


def validate_risky_call(tool_call: dict) -> str | None:
    """Перевіряє параметри ризикової дії ДО запиту людині. Повертає текст помилки або None."""
    schema = RISKY_TOOLS[tool_call["name"]].args_schema
    try:
        schema(**tool_call["args"])
        return None
    except ValidationError as e:
        return f"Помилка валідації: {e.errors()[0]['msg']}"


def describe_action(action: dict) -> str:
    """Зрозумілий людині опис переказу: що, звідки, куди і що лишиться."""
    args = action["args"]
    src = ACCOUNTS_BY_NAME[args["from_account"]]
    cur = src["currency"]
    return (
        f"Підтвердіть переказ:\n"
        f"  {args['amount']:,} {cur}: '{args['from_account']}' -> '{args['to_account']}'\n"
        f"  Залишок на джерелі після переказу: {src['balance'] - args['amount']:,} {cur}"
    )


def apply_decision(action: dict, decision) -> str:
    """Виконує, змінює або відхиляє дію залежно від рішення людини."""
    tool_fn = RISKY_TOOLS[action["name"]]
    kind = decision.get("decision") if isinstance(decision, dict) else None

    if kind == "approve":
        args, note = action["args"], "підтверджено користувачем"
    elif kind == "edit":
        args, note = {**action["args"], **decision.get("args", {})}, "параметри змінено користувачем"
    else:
        reason = decision.get("reason", "без пояснення") if isinstance(decision, dict) else "без пояснення"
        return f"{action['name']} ВІДХИЛЕНО користувачем ({reason}). Дію НЕ виконано."

    try:
        return f"{action['name']}({args}) [{note}] -> {tool_fn.invoke(args)}"
    except Exception as e:
        return f"{action['name']}({args}) [{note}] -> Помилка виконання: {e}"


# Вузол approval: зупиняє граф і чекає рішення людини
def approval_node(state: PlanExecuteState) -> dict:
    """Human-in-the-Loop: показує ризикову дію і виконує її лише за згодою людини."""
    action = state["pending_action"]
    step_idx = state["current_step"]

    # Важливо: при resume вузол виконується з початку, тому до interrupt() лише читаємо стан, жодних викликів LLM чи інших змін
    decision = interrupt({
        "tool": action["name"],
        "args": action["args"],
        "message": describe_action(action),
    })

    result = apply_decision(action, decision)
    record = f"Крок {step_idx + 1} ({state['plan'][step_idx]}):\n{result}"
    return {
        "pending_action": None,
        "current_step": step_idx + 1,
        "results": [*state["results"], record],
        "messages": [AIMessage(content=record)],
    }


if __name__ == "__main__":
    cases = [
        {"from_account": "Накопичувальний UAH", "to_account": "Monobank (картка)", "amount": 10000},
        {"from_account": "Накопичувальний UAH", "to_account": "Monobank (картка)", "amount": 999999},
        {"from_account": "Накопичувальний USD", "to_account": "Monobank (картка)", "amount": 100},
        {"from_account": "Мій сейф", "to_account": "Monobank (картка)", "amount": 100},
    ]
    for args in cases:
        try:
            print("OK  |", transfer_funds.invoke(args))
        except Exception as e:
            print("ERR |", str(e).splitlines()[1:3])
        print()