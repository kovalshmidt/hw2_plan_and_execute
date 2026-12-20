# Plan-and-Execute агент для аналізу особистих фінансів (ДЗ2)

## 1. Опис

Фінансовий помічник на LangGraph з архітектурою **Plan-and-Execute**: агент спочатку складає план із кроків, потім виконує його по одному кроку і після кожного вирішує, чи план ще актуальний. Розвиток ReAct-агента з ДЗ1: перевикористано 4 інструменти та дані, додано:

- **Persistence** — стан агента зберігається в SQLite (`agent_state.db`) після кожного вузла; перерване виконання продовжується з того самого місця за `thread_id`;
- **Agentic RAG** — база знань у ChromaDB (10 документів) та інструмент `search_knowledge`; агент сам вирішує, коли звертатися до бази, а коли до інструментів з даними;
- **Human-in-the-Loop** — ризиковий інструмент `transfer_funds` виконується лише після підтвердження людини (`interrupt()` + `Command(resume=...)`), з варіантами approve / reject / edit.

LLM: Google Gemini (модель задається змінною `GEMINI_MODEL`) через `langchain-google-genai`.

## 2. Архітектура

```
START → planner → executor ──(ризикова дія?)── так → approval → replanner
                     │ ні                                            │
                     └──────────────→ replanner ←────────────────────┘
                                         │
                          continue/replan → executor
                          finish → END
```

| Вузол | Що робить |
|---|---|
| **planner** | Генерує план через `with_structured_output(Plan)`: ціль + 1–5 кроків. Кожен крок має мітку очікуваного інструмента, напр. `[get_balances] Отримати залишки в USD`. Бачить повні docstring усіх інструментів. |
| **executor** | Виконує один поточний крок: LLM з `bind_tools` обирає інструмент і параметри, беручи числа з результатів попередніх кроків. Помилки інструментів не валять граф, а стають результатом кроку. Ризикову дію не виконує, а кладе в `pending_action`. |
| **approval** | HITL: зупиняє граф через `interrupt()`, показує деталі дії, виконує / відхиляє / змінює її за рішенням людини. |
| **replanner** | Через `with_structured_output(ReplanDecision)` вирішує: `continue`, `replan` (замінити кроки, що залишилися) або `finish` (сформувати фінальну відповідь лише з фактів у результатах). |

**Structured outputs** (`models.py`):

- `Plan` — `goal: str`, `steps: list[str]` (`min_length=1`, порожній план відхиляється валідацією);
- `ReplanDecision` — `reasoning`, `action: Literal["continue", "replan", "finish"]`, `updated_steps`, `final_answer`. Поле `reasoning` стоїть першим, щоб модель спершу пояснила, а потім вирішила.

**Стан графа** `PlanExecuteState`: `messages` (reducer `add_messages`), `plan`, `current_step`, `results`, `completed`, `final_answer`, `pending_action`.

**Ключові рішення та відмінності від прикладу в завданні:**

- `add_messages` замість `operator.add` для історії — оновлює повідомлення за ID замість дублювання (важливо при відновленні з checkpoint і редагуванні стану).
- При `replan` виконані кроки зберігаються в плані (`plan[:current_step] + updated_steps`), а не скидаються до нуля — історія кроків лишається послідовною.
- Replanner оцінює **останній** крок окремо від попередніх — інакше він повторно реагує на вже оброблені помилки (див. «Аналіз»).
- HITL винесено в окремий вузол `approval`. Після resume вузол виконується заново з початку; якби виклик LLM і `interrupt()` були в одному вузлі (як у прикладі), LLM запустилась би вдруге і могла б запропонувати інші параметри — людина схвалила б одне, а виконалось би інше.
- Запобіжник `MAX_EXECUTED_STEPS = 8` від нескінченного перепланування.

## 3. Структура проєкту

```
hw2_plan_and_execute/
├── plan_execute.py       # граф: planner, executor, replanner; демо Завдань 1 і 3
├── models.py             # Plan, ReplanDecision, PlanExecuteState
├── tools.py              # 4 інструменти з Pydantic-схемами (з ДЗ1)
├── data.py               # mock-дані: рахунки, доходи/витрати, курси, ставки (з ДЗ1)
├── knowledge.py          # ChromaDB + search_knowledge
├── hitl.py               # transfer_funds, вузол approval з interrupt()
├── persistence_demo.py   # демо Завдання 2: зупинка, відновлення, незалежні thread_id
├── hitl_demo.py          # демо Завдання 4: approve / reject / edit
├── utils.py              # extract_text для відповідей Gemini (з ДЗ1)
├── test_tools.py         # тести інструментів (з ДЗ1)
├── check_setup.py        # перевірка встановлених залежностей
├── agent_state.db        # SQLite зі збереженим станом (генерується SqliteSaver)
├── requirements.txt
└── README.md
```

## 4. Запуск

Перевірено на Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # і вписати свій GOOGLE_API_KEY
python check_setup.py       # SqliteSaver / ChromaDB / interrupt: OK
```

Перший запуск завантажує модель embeddings (~470 МБ) і створює папку `chroma_db/`.

| Команда | Що демонструє |
|---|---|
| `python plan_execute.py` | Завдання 1: план з 1 кроку, ланцюжок з 3 кроків, replanning після помилки |
| `python plan_execute.py rag` | Завдання 3: вибір між базою знань та інструментами |
| `python knowledge.py` | Якість пошуку в базі знань |
| `python persistence_demo.py start session-001` | Завдання 2: запуск, обрив посередині плану |
| `python persistence_demo.py resume session-001` | ...продовження в новому процесі |
| `python persistence_demo.py status <thread_id>` | Збережений стан будь-якої сесії |
| `python hitl_demo.py start <thread_id>` | Завдання 4: зупинка перед переказом |
| `python hitl_demo.py approve\|reject\|edit <thread_id> [...]` | ...рішення людини в новому процесі |
| `python -m pytest test_tools.py -q` | Тести інструментів |