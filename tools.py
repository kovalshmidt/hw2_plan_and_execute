"""Інструменти (tools) фінансового помічника з Pydantic-схемами."""
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError

from data import (ACCOUNT_TYPES, ACCOUNTS, SUPPORTED_CURRENCIES,
                  EXCHANGE_RATES, EXPENSE_CATEGORIES, MONTHLY_CASHFLOW, 
                  SAVINGS_OPTIONS)


# ══ Tool 1: get_balances
class BalancesInput(BaseModel):
    """Параметри для отримання залишків на рахунках."""

    currency: str | None = Field(
        default=None,
        description=(
            "Код валюти для фільтрації: UAH, USD або EUR. "
            "Не вказуйте, щоб отримати рахунки в усіх валютах."
        ),
    )
    account_type: str | None = Field(
        default=None,
        description=(
            "Тип рахунку: 'card' (банківська картка), "
            "'savings' (накопичувальний рахунок) або 'cash' (готівка). "
            "Не вказуйте, щоб отримати рахунки всіх типів."
        ),
    )

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str | None) -> str | None:
        # None означає «без фільтра» — це допустимо
        if v is None:
            return None
        v = _normalize_currency(v)

        return v

    @field_validator("account_type")
    @classmethod
    def validate_account_type(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if v not in ACCOUNT_TYPES:
            raise ValueError(
                f"Невідомий тип рахунку '{v}'. "
                f"Доступні: {', '.join(sorted(ACCOUNT_TYPES))}"
            )
        return v


@tool(args_schema=BalancesInput)
def get_balances(currency: str | None = None,
                 account_type: str | None = None) -> str:
    """Отримати залишки на рахунках користувача.

    Використовуйте, коли користувач питає, скільки в нього грошей:
    загалом, у певній валюті, на картках, на накопичувальних рахунках
    або готівкою. Можна поєднувати обидва фільтри.

    Інструмент НЕ перераховує валюти: суми повертаються у валюті
    рахунку. Щоб отримати загальну суму в одній валюті, використайте
    результат разом з інструментом convert_currency.

    Args:
        currency: Код валюти (UAH, USD, EUR) або None — усі валюти.
        account_type: Тип рахунку (card, savings, cash) або None — усі типи.

    Returns:
        Список рахунків із залишками та підсумки за кожною валютою.
    """
    # Відбираємо рахунки, що відповідають обом фільтрам
    accounts = [
        acc for acc in ACCOUNTS
        if (currency is None or acc["currency"] == currency)
        and (account_type is None or acc["type"] == account_type)
    ]

    if not accounts:
        return "За вказаними фільтрами рахунків не знайдено."

    lines = ["Рахунки:"]
    totals: dict[str, float] = {}  # сума за кожною валютою окремо
    for acc in accounts:
        lines.append(
            f"- {acc['name']} ({acc['type']}): {acc['balance']:,} {acc['currency']}"
        )
        totals[acc["currency"]] = totals.get(acc["currency"], 0) + acc["balance"]

    lines.append(
        "Разом за валютами: "
        + ", ".join(f"{amount:,} {cur}" for cur, amount in totals.items())
    )
    return "\n".join(lines)


# ══ Tool 2: convert_currency
class ConvertInput(BaseModel):
    """Параметри для конвертації валюти."""

    amount: float = Field(
        description="Сума для конвертації у валюті from_currency. Має бути більше 0.",
    )
    from_currency: str = Field(
        description="Код валюти, З якої конвертуємо: UAH, USD або EUR.",
    )
    to_currency: str = Field(
        description="Код валюти, В яку конвертуємо: UAH, USD або EUR.",
    )

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума має бути більше 0, отримано: {v}")
        return v

    @field_validator("from_currency", "to_currency")
    @classmethod
    def validate_currencies(cls, v: str) -> str:
        return _normalize_currency(v)

    @model_validator(mode="after")
    def currencies_differ(self):
        # Порівнюємо вже нормалізовані значення ("usd" і "USD" вважаються однаковими)
        if self.from_currency == self.to_currency:
            raise ValueError(
                f"Валюти однакові ({self.from_currency} → {self.to_currency}): "
                "конвертація не потрібна, сума вже в потрібній валюті."
            )
        return self


def _normalize_currency(v: str) -> str:
    """Привести код валюти до стандартного вигляду та перевірити його."""
    v = v.strip().upper()
    if v not in SUPPORTED_CURRENCIES:
        raise ValueError(
            f"Непідтримувана валюта '{v}'. "
            f"Доступні: {', '.join(SUPPORTED_CURRENCIES)}"
        )
    return v


@tool(args_schema=ConvertInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати суму з однієї валюти в іншу за поточним курсом.

    Використовуйте, коли потрібно перерахувати суму в іншу валюту,
    наприклад, щоб отримати загальну суму коштів в одній валюті
    після виклику get_balances. Валюти мають відрізнятися.

    Args:
        amount: Сума (> 0) у валюті from_currency.
        from_currency: Код валюти, З якої конвертуємо (UAH, USD, EUR).
        to_currency: Код валюти, В яку конвертуємо (UAH, USD, EUR).

    Returns:
        Рядок з результатом конвертації та використаним курсом.
    """
    # Курси задані відносно гривні, тому конвертуємо через UAH
    amount_in_uah = amount * EXCHANGE_RATES[from_currency]
    result = amount_in_uah / EXCHANGE_RATES[to_currency]

    rate = EXCHANGE_RATES[from_currency] / EXCHANGE_RATES[to_currency]

    return (
        f"{amount:,.2f} {from_currency} = {result:,.2f} {to_currency} "
        f"(курс: 1 {from_currency} = {rate:.4f} {to_currency})"
    )


# ══ Tool 3: get_cashflow_summary
# Скільки місяців є в даних — обмеження для параметра months
MAX_MONTHS = len(MONTHLY_CASHFLOW)


class CashflowInput(BaseModel):
    """Параметри для аналізу доходів і витрат."""

    months: int = Field(
        default=3,
        description=(
            f"Кількість останніх місяців для аналізу, від 1 до {MAX_MONTHS}. "
            "За замовчуванням 3."
        ),
    )
    category: str | None = Field(
        default=None,
        description=(
            "Категорія витрат для детального аналізу: "
            f"{', '.join(sorted(EXPENSE_CATEGORIES))}. "
            "Не вказуйте, щоб отримати загальний огляд усіх доходів і витрат."
        ),
    )

    @field_validator("months")
    @classmethod
    def validate_months(cls, v: int) -> int:
        if not 1 <= v <= MAX_MONTHS:
            raise ValueError(
                f"Кількість місяців має бути від 1 до {MAX_MONTHS}, отримано: {v}. "
                f"Доступні дані лише за останні {MAX_MONTHS} міс."
            )
        return v

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str | None) -> str | None:
        if v is None:
            return None
        # Типографський апостроф ’ → звичайний ', щоб "Здоров’я" теж спрацювало
        normalized = v.strip().replace("’", "'").lower()
        for original in EXPENSE_CATEGORIES:
            if original.lower() == normalized:
                return original
        raise ValueError(
            f"Невідома категорія '{v}'. "
            f"Доступні: {', '.join(sorted(EXPENSE_CATEGORIES))}"
        )


@tool(args_schema=CashflowInput)
def get_cashflow_summary(months: int = 3, category: str | None = None) -> str:
    """Проаналізувати доходи, витрати та заощадження за останні місяці.

    Використовуйте, коли користувач питає:
    - скільки він заробляє, витрачає або відкладає;
    - на що витрачає найбільше;
    - скільки витрачає на конкретну категорію (наприклад, продукти).

    Повертає СЕРЕДНЄ ВІДКЛАДАННЯ ЗА МІСЯЦЬ — саме це число слід
    передавати як monthly_contribution в інструмент forecast_savings.
    Усі суми — у гривнях (UAH).

    Args:
        months: Кількість останніх місяців (1–6), за замовчуванням 3.
        category: Категорія витрат для деталізації або None — загальний огляд.

    Returns:
        Підсумки доходів, витрат і заощаджень або деталі однієї категорії.
    """
    # Останні N місяців (дані відсортовані від старих до нових)
    period = MONTHLY_CASHFLOW[-months:]
    period_label = f"Період: {period[0]['month']} — {period[-1]['month']} ({months} міс.)"

    # Підсумовуємо витрати за кожною категорією
    expenses_by_category: dict[str, float] = {}
    for month in period:
        for cat, amount in month["expenses"].items():
            expenses_by_category[cat] = expenses_by_category.get(cat, 0) + amount
    total_expenses = sum(expenses_by_category.values())

    # ── Режим 1: деталі однієї категорії
    if category is not None:
        cat_total = expenses_by_category.get(category, 0)
        share = cat_total / total_expenses * 100 if total_expenses else 0
        by_month = ", ".join(
            f"{m['month']}: {m['expenses'].get(category, 0):,} UAH" for m in period
        )
        return (
            f"Категорія: {category}\n"
            f"{period_label}\n"
            f"Всього: {cat_total:,} UAH (у середньому {cat_total / months:,.0f} UAH/міс.)\n"
            f"Частка від усіх витрат: {share:.1f}%\n"
            f"По місяцях: {by_month}"
        )

    # ── Режим 2: загальний огляд
    total_income = sum(sum(m["income"].values()) for m in period)
    total_saved = total_income - total_expenses

    lines = [
        period_label,
        f"Доходи: {total_income:,} UAH (у середньому {total_income / months:,.0f} UAH/міс.)",
        f"Витрати: {total_expenses:,} UAH (у середньому {total_expenses / months:,.0f} UAH/міс.)",
        f"Відкладено: {total_saved:,} UAH (у середньому {total_saved / months:,.0f} UAH/міс.)",
        "Витрати за категоріями (від найбільших):",
    ]
    for cat, amount in sorted(expenses_by_category.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"- {cat}: {amount:,} UAH ({amount / total_expenses * 100:.1f}%)")

    return "\n".join(lines)


# ══ Tool 4: forecast_savings ═════════════════════════════════════

MAX_FORECAST_MONTHS = 120  # 10 років — далі прогноз з фіксованою ставкою втрачає сенс

# Опис варіантів для LLM: "'deposit_uah'. Депозит у гривні (13% річних), ..."
_OPTIONS_DESCRIPTION = "; ".join(
    f"'{key}' — {opt['name']} ({opt['annual_rate']:.1%} річних, {opt['currency']})"
    for key, opt in SAVINGS_OPTIONS.items()
)


class ForecastInput(BaseModel):
    """Параметри для прогнозу накопичень."""

    initial_amount: float = Field(
        default=0,
        description="Початкова сума в гривнях (UAH), ≥ 0. Наприклад, поточні заощадження.",
    )
    monthly_contribution: float = Field(
        description=(
            "Сума, що додається щомісяця, у гривнях (UAH), ≥ 0. "
            "Зазвичай це середнє відкладання з get_cashflow_summary."
        ),
    )
    months: int = Field(
        default=12,
        description=f"Строк прогнозу в місяцях, від 1 до {MAX_FORECAST_MONTHS}.",
    )
    option: str = Field(
        description=f"Варіант збереження коштів: {_OPTIONS_DESCRIPTION}.",
    )

    @field_validator("initial_amount", "monthly_contribution")
    @classmethod
    def validate_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Сума не може бути від'ємною, отримано: {v}")
        return v

    @field_validator("months")
    @classmethod
    def validate_months(cls, v: int) -> int:
        if not 1 <= v <= MAX_FORECAST_MONTHS:
            raise ValueError(
                f"Строк прогнозу має бути від 1 до {MAX_FORECAST_MONTHS} міс. "
                f"(максимум {MAX_FORECAST_MONTHS // 12} років), отримано: {v}"
            )
        return v

    @field_validator("option")
    @classmethod
    def validate_option(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in SAVINGS_OPTIONS:
            raise ValueError(
                f"Невідомий варіант '{v}'. Доступні: {', '.join(SAVINGS_OPTIONS)}"
            )
        return v

    @model_validator(mode="after")
    def something_to_forecast(self):
        # Якщо немає ні початкової суми, ні внесків, тоді прогнозувати нічого
        if self.initial_amount == 0 and self.monthly_contribution == 0:
            raise ValueError(
                "Початкова сума і щомісячний внесок дорівнюють 0 — прогнозувати нічого. "
                "Вкажіть хоча б одне з них."
            )
        return self


@tool(args_schema=ForecastInput)
def forecast_savings(monthly_contribution: float, option: str,
                     initial_amount: float = 0, months: int = 12) -> str:
    """Спрогнозувати накопичення зі складним відсотком для одного варіанту збереження.

    Використовуйте, коли користувач питає, скільки грошей він матиме
    через певний час, або де вигідніше зберігати кошти. Щоб порівняти
    кілька варіантів, викличте інструмент окремо для кожного з них.

    Усі суми на вході — у гривнях (UAH). Для валютних варіантів
    інструмент сам переведе їх у валюту за поточним курсом.
    Щомісячний внесок зазвичай береться з get_cashflow_summary.

    Args:
        monthly_contribution: Щомісячний внесок у UAH (≥ 0).
        option: Варіант: cash, deposit_uah, deposit_usd, bonds_uah.
        initial_amount: Початкова сума в UAH (≥ 0), за замовчуванням 0.
        months: Строк у місяцях (1–120), за замовчуванням 12.

    Returns:
        Підсумкова сума, загальні внески, нараховані відсотки та ризики варіанту.
    """
    opt = SAVINGS_OPTIONS[option]
    currency = opt["currency"]
    rate_to_uah = EXCHANGE_RATES[currency]

    # Переводимо гривневі суми у валюту варіанту (для UAH курс = 1, нічого не зміниться)
    initial = initial_amount / rate_to_uah
    contribution = monthly_contribution / rate_to_uah

    # Складний відсоток з щомісячною капіталізацією:
    # щомісяця нараховуємо відсотки на баланс, потім додаємо внесок
    monthly_rate = opt["annual_rate"] / 12
    balance = initial
    for _ in range(months):
        balance = balance * (1 + monthly_rate) + contribution

    total_contributed = initial + contribution * months
    interest = balance - total_contributed

    lines = [
        f"Варіант: {opt['name']} ({opt['annual_rate']:.1%} річних, валюта {currency})",
        f"Строк: {months} міс.",
        f"Внесено всього: {total_contributed:,.2f} {currency}",
        f"Підсумкова сума: {balance:,.2f} {currency}",
        f"Нараховані відсотки: {interest:,.2f} {currency}",
    ]
    # Для валютних варіантів показуємо еквівалент у гривні щоб агент міг порівняти
    if currency != "UAH":
        lines.append(
            f"Еквівалент у гривні за поточним курсом: {balance * rate_to_uah:,.2f} UAH "
            f"(курс 1 {currency} = {rate_to_uah} UAH; майбутній курс може відрізнятися)"
        )
    lines.append(f"Ризики: {opt['risk']}")
    return "\n".join(lines)


ALL_TOOLS = [get_balances, convert_currency, get_cashflow_summary, forecast_savings]

# ── Швидка ручна перевірка ───────────────────────────────────────
if __name__ == "__main__":

    def try_invoke(tool_fn, args: dict) -> None:
        """Викликати tool і надрукувати результат або помилку валідації."""
        try:
            print(tool_fn.invoke(args))
        except ValidationError as e:
            # .errors() — список помилок у вигляді словників; беремо текст першої
            msg = e.errors()[0]["msg"].removeprefix("Value error, ")
            print(f"!!! Помилка валідації: {msg}")
        print()

    print("═══ get_balances ═══")
    try_invoke(get_balances, {})                                # усе
    try_invoke(get_balances, {"currency": "usd"})               # мала літера → USD
    try_invoke(get_balances, {"account_type": "cash"})          # лише готівка
    try_invoke(get_balances, {"currency": "GBP"})               # ! непідтримувана валюта

    print("═══ convert_currency ═══")
    try_invoke(convert_currency, {"amount": 100, "from_currency": "USD", "to_currency": "UAH"})
    try_invoke(convert_currency, {"amount": 100, "from_currency": "usd", "to_currency": "eur"})  # нормалізація
    try_invoke(convert_currency, {"amount": -50, "from_currency": "USD", "to_currency": "UAH"})  # ! від'ємна сума
    try_invoke(convert_currency, {"amount": 100, "from_currency": "USD", "to_currency": "usd"})  # ! однакові валюти
    try_invoke(convert_currency, {"amount": 100, "from_currency": "GBP", "to_currency": "UAH"})  # ! GBP

    print("═══ get_cashflow_summary ═══")
    try_invoke(get_cashflow_summary, {})
    try_invoke(get_cashflow_summary, {"months": 6})
    try_invoke(get_cashflow_summary, {"category": "здоров’я"})
    try_invoke(get_cashflow_summary, {"months": 7})            # !
    try_invoke(get_cashflow_summary, {"category": "Подорожі"}) # !

    print("═══ forecast_savings ═══")
    try_invoke(forecast_savings, {"initial_amount": 120000, "monthly_contribution": 33400, "option": "deposit_uah"})
    try_invoke(forecast_savings, {"initial_amount": 120000, "monthly_contribution": 33400, "option": "deposit_usd"})
    try_invoke(forecast_savings, {"monthly_contribution": 33400, "option": "crypto"})     # ❌
    try_invoke(forecast_savings, {"monthly_contribution": 0, "option": "cash"})           # ❌
    try_invoke(forecast_savings, {"monthly_contribution": 1000, "months": 600, "option": "cash"})  # ❌
