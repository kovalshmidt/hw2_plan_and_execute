"""Демонстрація захисних механізмів агента на реальних запитах (Завдання 3)."""
from agent import print_trajectory, run_agent
from safety import SafetyGuard

COMPLEX_QUERY = (
    "Якщо відкладатиму стільки ж, як зараз, скільки матиму через рік "
    "на гривневому депозиті і на валютному? Що вигідніше?"
)

scenarios = [
    (
        "MAX_STEPS: складний запит (потребує 3 кроки), але дозволено лише 2",
        COMPLEX_QUERY,
        SafetyGuard(max_steps=2),
    ),
    (
        "TIMEOUT: ліміт 1 секунда — перший крок пройде, другий уже ні",
        COMPLEX_QUERY,
        SafetyGuard(timeout_seconds=1),
    ),
    (
        "LOOP: просимо агента повторювати той самий виклик",
        "Перевір мій баланс у доларах тричі поспіль окремими викликами get_balances "
        "з однаковими параметрами, щоб переконатися, що дані стабільні.",
        SafetyGuard(max_repeats=3),
    ),
]

for title, query, guard in scenarios:
    print(f"\n{'═' * 70}\n{title}\n{'═' * 70}")
    result = run_agent(query, guard=guard)
    print_trajectory(result)
    print(f"⏱️ Час: {guard.elapsed():.1f} с")