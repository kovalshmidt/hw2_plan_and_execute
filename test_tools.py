"""Unit-тести для інструментів фінансового помічника."""
import pytest
from pydantic import ValidationError
from data import SAVINGS_OPTIONS
from tools import (
    BalancesInput, CashflowInput, ConvertInput, ForecastInput,
    convert_currency, get_balances, get_cashflow_summary, forecast_savings
)


# get_balances: успішні виклики

def test_balances_all_accounts():
    """Без фільтрів — підсумки за всіма валютами."""
    result = get_balances.invoke({})
    assert "196,800 UAH" in result
    assert "4,700 USD" in result
    assert "2,250 EUR" in result


def test_balances_currency_is_normalized():
    """' usd ' з пробілами й малими літерами має сприйматися як USD."""
    result = get_balances.invoke({"currency": " usd "})
    assert "4,700 USD" in result
    assert "UAH" not in result  # інші валюти не потрапили у результат


def test_balances_combined_filters():
    """Обидва фільтри разом: лише готівка в євро."""
    result = get_balances.invoke({"currency": "EUR", "account_type": "cash"})
    assert "Готівка EUR" in result
    assert "Накопичувальний EUR" not in result


def test_balances_no_matches():
    """Валідні фільтри, але таких рахунків немає (карток у доларах немає)."""
    result = get_balances.invoke({"currency": "USD", "account_type": "card"})
    assert "не знайдено" in result


# get_balances: валідація (неуспішні виклики)

def test_balances_invalid_currency():
    """Непідтримувана валюта — помилка з підказкою."""
    with pytest.raises(ValidationError, match="Непідтримувана валюта"):
        BalancesInput(currency="GBP")


def test_balances_invalid_account_type():
    """Невідомий тип рахунку — помилка."""
    with pytest.raises(ValidationError, match="Невідомий тип рахунку"):
        BalancesInput(account_type="deposit")


# ══ convert_currency: успішні виклики

def test_convert_usd_to_eur():
    """150 USD → EUR з нормалізацією (пробіли й малі літери)."""
    result = convert_currency.invoke(
        {"amount": 150, "from_currency": " usd ", "to_currency": " eur "}
    )
    assert "138.09 EUR" in result


def test_convert_usd_to_uah():
    """100 USD → UAH: множення на курс."""
    result = convert_currency.invoke(
        {"amount": 100, "from_currency": "USD", "to_currency": "UAH"}
    )
    assert "4,520.00 UAH" in result


def test_convert_uah_to_usd():
    """Зворотний напрямок: 4520 UAH → USD має дати рівно 100."""
    result = convert_currency.invoke(
        {"amount": 4520, "from_currency": "UAH", "to_currency": "USD"}
    )
    assert "100.00 USD" in result


def test_convert_result_contains_rate():
    """У результаті має бути курс — агент використовує його як джерело."""
    result = convert_currency.invoke(
        {"amount": 1, "from_currency": "EUR", "to_currency": "UAH"}
    )
    assert "курс" in result


# ══ convert_currency: валідація (неуспішні виклики)

@pytest.mark.parametrize("bad_amount", [0, -50, -0.01])
def test_convert_invalid_amount(bad_amount):
    """Нуль і від'ємні суми — помилка."""
    with pytest.raises(ValidationError, match="Сума має бути більше 0"):
        ConvertInput(amount=bad_amount, from_currency="USD", to_currency="UAH")


def test_convert_same_currencies():
    """Однакові валюти після нормалізації ('USD' і ' usd ') — помилка."""
    with pytest.raises(ValidationError, match="Валюти однакові"):
        ConvertInput(amount=100, from_currency="USD", to_currency=" usd ")


def test_convert_unsupported_currency():
    """Непідтримувана валюта — помилка."""
    with pytest.raises(ValidationError, match="Непідтримувана валюта"):
        ConvertInput(amount=100, from_currency="GBP", to_currency="UAH")


def test_convert_missing_field():
    """LLM «забула» передати обов'язкове поле — помилка."""
    with pytest.raises(ValidationError):
        ConvertInput(amount=100, from_currency="USD")  # немає to_currency


# ══ get_cashflow_summary: успішні виклики

def test_cashflow_default_three_months():
    """За замовчуванням — 3 останні місяці (вересень–листопад)."""
    result = get_cashflow_summary.invoke({})
    assert "2026-09 — 2026-11 (3 міс.)" in result
    assert "Відкладено: 100,200 UAH (у середньому 33,400 UAH/міс.)" in result


def test_cashflow_six_months():
    """Усі 6 місяців — інше середнє відкладання."""
    result = get_cashflow_summary.invoke({"months": 6})
    assert "Відкладено: 188,200 UAH (у середньому 31,367 UAH/міс.)" in result


def test_cashflow_categories_sorted_desc():
    """Категорії відсортовані від найбільших: Житло вище за Продукти."""
    result = get_cashflow_summary.invoke({})
    assert result.index("- Житло") < result.index("- Продукти")


def test_cashflow_category_case_insensitive():
    """'продукти' малими літерами — знаходить категорію 'Продукти'."""
    result = get_cashflow_summary.invoke({"category": "продукти"})
    assert "Категорія: Продукти" in result
    assert "Всього: 30,800 UAH" in result


def test_cashflow_category_typographic_apostrophe():
    """'Здоров’я' з типографським апострофом ’ — теж працює."""
    result = get_cashflow_summary.invoke({"category": "Здоров’я"})
    assert "Категорія: Здоров'я" in result
    assert "Всього: 5,600 UAH" in result


def test_cashflow_category_returns_original_name():
    """Валідатор повертає назву саме так, як вона записана в даних."""
    schema = CashflowInput(category="  ПРОДУКТИ  ")
    assert schema.category == "Продукти"


# ══ get_cashflow_summary: валідація (неуспішні виклики)

@pytest.mark.parametrize("bad_months", [0, -1, 7])
def test_cashflow_invalid_months(bad_months):
    """Місяців менше 1 або більше, ніж є в даних, — помилка."""
    with pytest.raises(ValidationError, match="Кількість місяців має бути від 1 до 6"):
        CashflowInput(months=bad_months)


def test_cashflow_unknown_category():
    """Категорії немає в даних — помилка зі списком доступних."""
    with pytest.raises(ValidationError, match="Невідома категорія"):
        CashflowInput(category="Подорожі")


def expected_future_value(initial: float, monthly: float,
                          annual_rate: float, months: int) -> float:
    """Майбутня вартість за математичною формулою складного відсотка.

    Незалежна перевірка циклу в forecast_savings:
    FV = P·(1+r)^n + C·((1+r)^n − 1) / r,  де r — місячна ставка.
    """
    r = annual_rate / 12
    if r == 0:  # без відсотків формула ділить на 0, тому окремий випадок
        return initial + monthly * months
    growth = (1 + r) ** months
    return initial * growth + monthly * (growth - 1) / r


# ══ forecast_savings: успішні виклики

def test_forecast_uah_deposit_matches_formula():
    """Цикл в інструменті збігається з математичною формулою."""
    result = forecast_savings.invoke({
        "initial_amount": 120_000, "monthly_contribution": 33_400,
        "months": 12, "option": "deposit_uah",
    })
    rate = SAVINGS_OPTIONS["deposit_uah"]["annual_rate"]
    expected = expected_future_value(120_000, 33_400, rate, 12)
    assert f"Підсумкова сума: {expected:,.2f} UAH" in result


def test_forecast_cash_has_no_interest():
    """Готівка: підсумок = внески, відсотки = 0."""
    result = forecast_savings.invoke({
        "initial_amount": 10_000, "monthly_contribution": 1_000,
        "months": 12, "option": "cash",
    })
    assert "Підсумкова сума: 22,000.00 UAH" in result
    assert "Нараховані відсотки: 0.00 UAH" in result


def test_forecast_usd_deposit_shows_uah_equivalent():
    """Валютний варіант рахується в USD і показує еквівалент у гривні."""
    result = forecast_savings.invoke({"monthly_contribution": 45_200, "option": "deposit_usd"})
    assert "валюта USD" in result
    assert "Еквівалент у гривні" in result


def test_forecast_only_initial_amount():
    """Без щомісячних внесків — лише відсотки на початкову суму."""
    result = forecast_savings.invoke({
        "initial_amount": 100_000, "monthly_contribution": 0, "option": "deposit_uah",
    })
    assert "Внесено всього: 100,000.00 UAH" in result


def test_forecast_option_is_normalized():
    """' Deposit_UAH ' — нормалізується до 'deposit_uah'."""
    schema = ForecastInput(monthly_contribution=1000, option=" Deposit_UAH ")
    assert schema.option == "deposit_uah"


# ══ forecast_savings: валідація (неуспішні виклики)

@pytest.mark.parametrize("field", ["initial_amount", "monthly_contribution"])
def test_forecast_negative_amounts(field):
    """Від'ємна початкова сума або внесок — помилка."""
    args = {"initial_amount": 1000, "monthly_contribution": 1000, "option": "cash"}
    args[field] = -1
    with pytest.raises(ValidationError, match="не може бути від'ємною"):
        ForecastInput(**args)


@pytest.mark.parametrize("bad_months", [0, 121])
def test_forecast_invalid_months(bad_months):
    """Строк поза межами 1–120 — помилка."""
    with pytest.raises(ValidationError, match="Строк прогнозу має бути від 1 до 120"):
        ForecastInput(monthly_contribution=1000, months=bad_months, option="cash")


def test_forecast_unknown_option():
    """Вигаданий варіант (наприклад, 'crypto') — помилка."""
    with pytest.raises(ValidationError, match="Невідомий варіант"):
        ForecastInput(monthly_contribution=1000, option="crypto")


def test_forecast_nothing_to_forecast():
    """Обидві суми нульові — помилка з model_validator."""
    with pytest.raises(ValidationError, match="прогнозувати нічого"):
        ForecastInput(initial_amount=0, monthly_contribution=0, option="cash")