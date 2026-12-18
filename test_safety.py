import time

from safety import LoopDetector, SafetyGuard


# LoopDetector

def test_loop_detected_after_three_identical_calls():
    detector = LoopDetector(max_repeats=3)
    args = {"currency": "USD"}
    assert detector.check("get_balances", args) is False  # 1-й
    assert detector.check("get_balances", args) is False  # 2-й
    assert detector.check("get_balances", args) is True   # 3-й → зациклення


def test_loop_same_args_different_order():
    """Ті самі аргументи в іншому порядку — це той самий виклик."""
    detector = LoopDetector(max_repeats=2)
    detector.check("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "UAH"})
    assert detector.check(
        "convert_currency", {"to_currency": "UAH", "amount": 100, "from_currency": "USD"}
    ) is True


def test_no_loop_when_args_differ():
    """Різні аргументи (USD і EUR) — нормальна робота, не зациклення."""
    detector = LoopDetector(max_repeats=3)
    for cur in ["USD", "EUR", "USD"]:
        assert detector.check("get_balances", {"currency": cur}) is False


def test_no_loop_when_interrupted():
    """Повтори не поспіль (A, A, B, A) — не зациклення."""
    detector = LoopDetector(max_repeats=3)
    a, b = {"currency": "USD"}, {"currency": "EUR"}
    results = [detector.check("get_balances", x) for x in [a, a, b, a]]
    assert results == [False, False, False, False]


# SafetyGuard

def test_guard_max_steps():
    guard = SafetyGuard(max_steps=3)
    assert guard.check_before_step(2) is None          # ще можна
    assert guard.check_before_step(3) == "max_steps"   # ліміт


def test_guard_timeout():
    guard = SafetyGuard(timeout_seconds=0.05)
    assert guard.check_before_step(0) is None
    time.sleep(0.1)  # «імітуємо» довгу роботу агента
    assert guard.check_before_step(0) == "timeout"


def test_guard_detects_loop_in_tool_calls():
    """Три однакові виклики в одній відповіді LLM (паралельні) — теж зациклення."""
    guard = SafetyGuard(max_repeats=3)
    call = {"name": "get_balances", "args": {"currency": "USD"}}
    assert guard.check_tool_calls([call, call, call]) == "loop"