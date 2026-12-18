import hashlib
import json
import time

MAX_STEPS = 10          # максимум викликів LLM (вузла agent) за один запит
TIMEOUT_SECONDS = 90    # загальний час виконання одного запиту
MAX_REPEATS = 3         # скільки однакових tool calls поспіль вважати зацикленням


class LoopDetector:
    """Детекція зациклення однакових tool calls поспіль."""

    def __init__(self, max_repeats: int = MAX_REPEATS):
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats

    def check(self, tool_name: str, args: dict) -> bool:
        """Зареєструвати виклик і перевірити зациклення.

        Returns:
            True, якщо останні max_repeats викликів однакові.
        """
        signature = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        call_hash = hashlib.md5(signature.encode()).hexdigest()
        self.recent_calls.append(call_hash)

        last_n = self.recent_calls[-self.max_repeats:]
        return len(last_n) == self.max_repeats and len(set(last_n)) == 1


class SafetyGuard:
    """Усі захисні механізми одного запуску агента."""

    STOP_MESSAGES = {
        "max_steps": "Досягнуто ліміт кроків ({max_steps}).",
        "timeout": "Перевищено ліміт часу ({timeout} с).",
        "loop": "Виявлено зациклення: однаковий виклик інструменту {max_repeats} рази поспіль.",
        "llm_error": "Сервіс LLM тимчасово недоступний.",
    }

    def __init__(self, max_steps: int = MAX_STEPS,
                 timeout_seconds: float = TIMEOUT_SECONDS,
                 max_repeats: int = MAX_REPEATS):
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.max_repeats = max_repeats
        self.start_time = time.monotonic()
        self.loop_detector = LoopDetector(max_repeats)

    def start(self) -> None:
        """Скинути лічильники на початку запуску агента."""
        self.start_time = time.monotonic()
        self.loop_detector = LoopDetector(self.max_repeats)

    def elapsed(self) -> float:
        """Скільки секунд минуло від старту."""
        return time.monotonic() - self.start_time

    def check_before_step(self, step: int) -> str | None:
        """Перевірка ПЕРЕД викликом LLM. Повертає причину зупинки або None."""
        if step >= self.max_steps:
            return "max_steps"
        if self.elapsed() >= self.timeout_seconds:
            return "timeout"
        return None

    def check_tool_calls(self, tool_calls: list[dict]) -> str | None:
        """Перевірка tool calls ПЕРЕД їх виконанням. Повертає 'loop' або None."""
        for call in tool_calls:
            if self.loop_detector.check(call["name"], call["args"]):
                return "loop"
        return None

    def stop_message(self, reason: str) -> str:
        """Текст повідомлення про зупинку для історії повідомлень."""
        text = self.STOP_MESSAGES[reason].format(
            max_steps=self.max_steps,
            timeout=self.timeout_seconds,
            max_repeats=self.max_repeats,
        )
        return f"{text} Зупиняюся й відповідаю на основі вже зібраних даних."
