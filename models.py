from typing import Annotated, Literal, TypedDict
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# Відповідь planner
class Plan(BaseModel):
    """План виконання задачі користувача."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[str] = Field(
        description=(
            "Послідовні кроки для досягнення цілі (2-5 штук). "
            "Кожен крок це одна конкретна дія, яку можна виконати одним інструментом"
        ),
        min_length=1,
    )


# Відповідь replanner
class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    reasoning: str = Field(description="Коротке пояснення, чому прийнято таке рішення")
    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue — виконати наступний крок плану як є; "
            "replan — змінити кроки, що залишилися; "
            "finish — ціль досягнута, можна дати відповідь"
        )
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Нові кроки, що залишилися (тільки якщо action=replan)",
    )
    final_answer: str | None = Field(
        default=None,
        description="Підсумкова відповідь користувачу (тільки якщо action=finish)",
    )


# Стан графа
class PlanExecuteState(TypedDict):
    messages: Annotated[list, add_messages]  # історія: додає нові, оновлює за ID
    plan: list[str]        # поточний список кроків
    current_step: int      # індекс наступного кроку (з 0)
    results: list[str]     # результати виконаних кроків
    completed: bool        # чи завершено роботу
    final_answer: str      # підсумкова відповідь користувачу
    pending_action: dict | None # ризикова дія, що чекає підтвердження людини