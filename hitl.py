from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from data import ACCOUNTS

# Інструменти що потребують підтвердження людини
RISKY_TOOLS = {"transfer_funds"}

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